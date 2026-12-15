"""손목 카메라로 큐브를 보면서 집게 위치를 고쳐 가며 내려가기 (객체 추종).

원리
- 12/08 텔레옵 25회에서, 사람이 그리퍼를 닫는 순간 손목 화면의 큐브는 항상 비슷한 자리·크기였다
  (중심 (448, 293) px, 크기 sqrt(면적) 270 px, 640x480 기준). 이 값을 목표로 삼는다.
- 화면에서 큐브가 목표보다 어긋난 만큼 집게를 툴 좌표계 x, y 로 옮기고, 크기가 목표에 이를 때까지 내려간다.
- "화면 몇 px = 집게 몇 mm" 관계(J)는 실제 로봇을 조금씩 움직여 잰다: python wrist_servo.py --calib

검출: YOLO 가중치(models/wrist_yolo.pt)가 있으면 YOLO, 없거나 못 찾으면 채도 마스크(cube_blobs).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

import site_paths
import wrist_color

HERE = Path(__file__).resolve().parent
SERVO_PATH = site_paths.P("data/wrist_servo.json")
STEP_LOG = site_paths.P("data/servo_steps.jsonl")     # 추종 한 걸음마다 (실제 이동량, 화면 오차 변화) -> --refit 로 M 다시 맞춤
OFFSET_LOG = site_paths.P("data/servo_offsets.jsonl") # 큐브마다 (위 카메라 예측 위치, 추종이 끝난 위치) -> 출발 위치 미리 보정
_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def cube_blobs(img, min_area=1500):
    """채도 높은 덩어리(보라색 집게·나무 책상 제외) -> [dict(u, v, area, box=[x, y, w, h], s)] 큰 순.
    나무 책상은 채도가 낮고(평균 S < 140) 모양이 길쭉하거나 박스를 덜 채워서 걸러진다."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    cool = (hsv[..., 0] > 30) & (hsv[..., 0] <= 112)       # 초록·파랑: 나무 책상(주황빛)과 헷갈릴 일이 없어 옅어도 받음 (12/09 연두 누락)
    m = ((hsv[..., 1] > np.where(cool, 70, 120)) & (hsv[..., 2] > 70) & ~((hsv[..., 0] > 112) & (hsv[..., 0] < 172))).astype(np.uint8) * 255
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, _K), cv2.MORPH_CLOSE, _K)
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        x, y, w, hh = cv2.boundingRect(c)
        if not 0.4 < w / hh < 2.5 or a / (w * hh) < 0.55:
            continue
        one = np.zeros(m.shape, np.uint8)
        cv2.drawContours(one, [c], -1, 255, -1)
        if cv2.mean(hsv[..., 1], one)[0] < (95 if 30 < cv2.mean(hsv[..., 0], one)[0] <= 112 else 150):
            continue
        M = cv2.moments(c)
        out.append(dict(u=M["m10"] / M["m00"], v=M["m01"] / M["m00"], area=float(a), box=[x, y, w, hh],
                        s=float(np.sqrt(a)), src="mask"))
    return sorted(out, key=lambda d: -d["area"])


HUE_CENTER = {"red": 0, "orange": 14, "yellow": 26, "green": 40, "blue": 105}     # OpenCV H (0~180), 손목 카메라 기준
_HUE_NAMES = list(HUE_CENTER)
_HUE_EDGES = [-30, 7, 20, 33, 72, 150]                   # 색 사이 경계 (빨강은 150 이상을 -30~0 으로 접음)


def set_hues(center=None, edges=None):
    """장소마다 다른 손목 카메라 색 기준 (servo.hue_center / servo.hue_edges). 주지 않으면 그대로."""
    if center:
        HUE_CENTER.update({k: float(v) for k, v in center.items()})
    if edges:
        _HUE_EDGES[:] = [float(v) for v in edges]


def hue_class(hsv):
    """HSV 그림 -> 화소별 색 번호 (0 빨강 ~ 4 파랑, 채도·밝기가 낮으면 -1)."""
    h = hsv[..., 0].astype(np.int16)
    h[h > 150] -= 180
    cls = np.digitize(h, _HUE_EDGES[1:-1]).astype(np.int8)
    smin = np.where((hsv[..., 0] > 30) & (hsv[..., 0] <= 118), 70, 120)      # 따뜻한 색은 나무 책상(채도 100~140)과 구분되게 높게
    cls[(hsv[..., 1] < smin) | (hsv[..., 2] < 60) | ((hsv[..., 0] > 118) & (hsv[..., 0] < 150))] = -1      # 보라색 집게 제외
    return cls


def color_blob(img, color, min_area=500, near=None):
    """목표 색 큐브 한 개: 그 색 화소 덩어리 중 가장 큰 것(near=(u, v) 를 주면 가장 가까운 것).
    옆에 다른 색 큐브가 붙어 있어도 갈라서 본다. -> dict(u, v, s, box, area) 또는 None"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = (hue_class(hsv) == _HUE_NAMES.index(color)).astype(np.uint8) * 255
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, _K), cv2.MORPH_CLOSE, _K)
    best = None
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        M = cv2.moments(c)
        x, y, w, hh = cv2.boundingRect(c)
        d = dict(u=M["m10"] / M["m00"], v=M["m01"] / M["m00"], area=float(a), box=[x, y, w, hh], s=float(np.sqrt(w * hh)), src="color")
        key = -a if near is None else np.hypot(d["u"] - near[0], d["v"] - near[1])
        if best is None or key < best[0]:
            best = (key, d)
    return best[1] if best else None


SHADE_FILL = False        # servo.shade_fill: 초록·노랑 큐브의 그늘진 옆면까지 상자에 넣음 (WristServo 가 정함)
# 색: (그늘 면 H 최소, H 최대, S 최소, V 최소). 12/10 손목 화면 측정: 그늘에서는 색상이 5쯤 내려가 옆 색 구간으로 넘어간다
#   노랑 밝은 면 H 20~28 / 그늘 15~22 (주황 구간 7~20 과 겹침),  초록 밝은 면 30~37 / 그늘 22~36 (노랑 구간 20~33 과 겹침)
_SHADE = {"green": (22, 36, 35, 40), "yellow": (15, 24, 60, 50)}
_SHADE_VMAX = 140         # 그늘 면만 (밝은 면은 옆에 붙은 주황·노랑 큐브일 수 있음)


def fill_shade(hsv, cls, core, box, color):
    """밝은 색(초록·노랑) 큐브는 그늘진 옆면이 채도가 낮아 색 범위에서 빠진다 (12/10: 초록 옆면 S 62, 노랑 옆면 H 18·S 88).
    그러면 상자가 실제보다 작고 위로 치우쳐서 추종이 큐브에 너무 다가가 건드렸다. 빨강·주황·파랑은 옆면까지 잡힌다.
    core(목표 색 덩어리) 에 붙어 있고 상자 근처(아래로 0.6h, 옆·위로 0.15)에 있는 그늘 색 화소를 더한다.
    -> 새 상자 [x, y, w, h] (늘어난 게 없거나 이상하면 원래 상자)"""
    if color not in _SHADE:
        return box
    h0, h1, s0, v0 = _SHADE[color]
    x, y, w, h = [int(v) for v in box]
    H, W = cls.shape
    xa, xb = max(0, x - int(0.15 * w)), min(W, x + w + int(0.15 * w))
    ya, yb = max(0, y - int(0.15 * h)), min(H, y + h + int(0.6 * h))
    sub = hsv[ya:yb, xa:xb]
    loose = (sub[..., 0] >= h0) & (sub[..., 0] <= h1) & (sub[..., 1] >= s0) & (sub[..., 2] >= v0) & (sub[..., 2] < _SHADE_VMAX)
    if color == "green":                               # 밝은 면도 5% 쯤은 색상 30~33 이라 노랑으로 분류됨
        loose |= (sub[..., 0] >= 29) & (sub[..., 0] <= 33) & (sub[..., 1] >= 70)
    m = ((core[ya:yb, xa:xb] > 0) | loose).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _K)
    n, lab = cv2.connectedComponents(m)
    if n < 2:
        return box
    inside = lab[max(0, y - ya):y + h - ya, max(0, x - xa):x + w - xa]
    ids = np.bincount(inside[inside > 0].ravel(), minlength=n)
    k = int(ids.argmax())
    if ids[k] == 0:
        return box
    bx, by, bw, bh = cv2.boundingRect((lab == k).astype(np.uint8))
    nb = [float(bx + xa), float(by + ya), float(bw), float(bh)]
    if bw * bh < w * h or not 0.45 < bw / bh < 2.2:
        return box
    return nb


SIZE_FROM_AREA = 0.0      # 0: 크기 = sqrt(상자 넓이) (원래). >0: 크기 = 이 값 x sqrt(덩어리 면적). WristServo 가 servo.size_mode 로 정함


def target_blob(img, color, t=None, last=None, min_area=2500):
    """추종 대상: 목표 색 화소 덩어리 (상자 중심·크기는 YOLO 상자와 같은 뜻). 옆에 다른 색 큐브가 붙어 있어도 갈라서 본다.
    여러 개면 직전 자리(last)에, 없으면 목표 자리(t)에 가까운 것. 길쭉하거나 듬성듬성한 덩어리(책상·벽 구멍)는 뺀다."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    cls = hue_class(hsv)
    m = (cls == _HUE_NAMES.index(color)).astype(np.uint8) * 255
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, _K), cv2.MORPH_CLOSE, _K)
    best = None
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if a < min_area or not 0.45 < w / h < 2.2 or a / (w * h) < 0.5:
            continue
        if SHADE_FILL:
            x, y, w, h = fill_shade(hsv, cls, m, [x, y, w, h], color)
        u, v, sz = _feat([x, y, w, h])
        if SIZE_FROM_AREA:                                   # 돌아간 큐브는 상자가 부풀려 보임(30도: +20%) -> 면적으로 크기를 잼 (servo.size_mode: area)
            sz = SIZE_FROM_AREA * float(np.sqrt(a))
        d = dict(u=u, v=v, s=sz, box=[float(x), float(y), float(w), float(h)], score=1.0, src="color", area=float(a))
        ref = (last["u"], last["v"]) if last is not None else (t[0], t[1]) if t is not None else None
        key = -a if ref is None else np.hypot(u - ref[0], v - ref[1]) - 0.3 * np.sqrt(a)      # 가깝고 큰 것
        if best is None or key < best[0]:
            best = (key, d)
    return best[1] if best else None


def cube_angle(img, color, min_area=2500):
    """손목 화면에서 큐브가 집게(화면 가로축)에 대해 돌아간 각도(도, -45~45). 못 구하면 None.
    목표 색 덩어리의 볼록 윤곽에서 '가로에 가까운 변'들의 기울기를 길이로 가중 평균한다 (화면 가장자리에 잘린 변은 뺌).
    12/09 연구실 집기 32회: |각도| 15도 초과 10회 중 5회 놓침, 이하 22회 중 1회 놓침."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = (hue_class(hsv) == _HUE_NAMES.index(color)).astype(np.uint8) * 255
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, _K), cv2.MORPH_CLOSE, _K)
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        return None
    hull = cv2.convexHull(c)
    ap = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
    H, W = img.shape[:2]
    num = den = 0.0
    for i in range(len(ap)):
        p, q = ap[i], ap[(i + 1) % len(ap)]
        if max(p[0], q[0]) <= 3 or max(p[1], q[1]) <= 3 or min(p[0], q[0]) >= W - 4 or min(p[1], q[1]) >= H - 4:
            continue
        d = q - p
        L = float(np.hypot(d[0], d[1]))
        if L < 25:
            continue
        ang = (math.degrees(math.atan2(d[1], d[0])) + 90.0) % 180.0 - 90.0
        if abs(ang) <= 45:
            num += ang * L
            den += L
    return num / den if den > 0 else None


def split_by_color(img, blobs, min_part=900, min_frac=0.25):
    """cube_blobs 결과에서, 서로 다른 색 큐브가 붙어 한 덩어리가 된 것을 색별 상자로 나눈다 (YOLO 라벨용)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    cls = hue_class(hsv)
    out = []
    for b in blobs:
        x, y, w, h = b["box"]
        sub = cls[y:y + h, x:x + w]
        parts = []
        for k in range(5):
            m = cv2.morphologyEx((sub == k).astype(np.uint8) * 255, cv2.MORPH_OPEN, _K)
            cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if cs:
                c = max(cs, key=cv2.contourArea)
                if cv2.contourArea(c) > max(min_part, min_frac * b["area"]):
                    bx, by, bw, bh = cv2.boundingRect(c)
                    one = np.zeros(sub.shape, np.uint8)
                    cv2.drawContours(one, [c], -1, 255, -1)
                    hh = hsv[y:y + h, x:x + w, 0][one > 0].astype(float)
                    hh[hh > 150] -= 180
                    parts.append(dict(b, box=[x + bx, y + by, bw, bh], area=float(cv2.contourArea(c)), hue=float(np.median(hh))))
        hues = sorted(q["hue"] for q in parts)
        # 같은 큐브의 밝은 면·어두운 면은 색상 차이가 작다(4~6). 서로 다른 큐브일 때만(차이 9 이상) 나눔
        out += parts if len(parts) >= 2 and min(np.diff(hues)) >= 9 else [b]
    return out


def _feat(box):
    x, y, w, h = box
    return float(x + w / 2), float(y + h / 2), float(np.sqrt(w * h))


class WristDetector:
    """손목 화면의 큐브 -> [dict(u, v, s, box, score, src)]. u, v = 박스 중심, s = sqrt(박스 넓이)."""

    def __init__(self, weights=HERE / "models" / "wrist_yolo.pt", backend="auto", conf=0.4, verbose=True):
        self.model, self.name, self.conf = None, "mask", conf
        if backend in ("auto", "yolo") and Path(weights).exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(weights))
                self.model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False, conf=conf)     # 첫 추론 지연 미리 치르기
                self.name = "yolo"
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(f"[wrist] YOLO 준비 실패 -> 채도 마스크 사용: {e}")
        if verbose:
            print(f"[wrist] 손목 검출기: {self.name}")

    def detect(self, img):
        if self.model is not None:
            try:
                r = self.model.predict(img, verbose=False, conf=self.conf)[0]
                out = []
                for (x1, y1, x2, y2), sc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    box = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                    u, v, s = _feat(box)
                    out.append(dict(u=u, v=v, s=s, box=box, score=float(sc), src="yolo"))
                if out:
                    return out
            except Exception as e:  # noqa: BLE001
                print(f"[wrist] YOLO 추론 실패 -> 이번 프레임 마스크: {e}")
        out = []
        for b in cube_blobs(img):
            u, v, s = _feat(b["box"])
            out.append(dict(u=u, v=v, s=s, box=b["box"], score=1.0, src="mask"))
        return out


def load_servo():
    return json.load(open(SERVO_PATH)) if SERVO_PATH.exists() else {}


def save_servo(d):
    SERVO_PATH.parent.mkdir(exist_ok=True)
    json.dump(d, open(SERVO_PATH, "w"), indent=1, ensure_ascii=False)


def fit_target(repo_id=None, cam_key="observation.images.wrist"):
    """텔레옵 에피소드에서 '그리퍼를 닫는 순간' 손목 화면의 큐브 위치·크기 -> 추종 목표 (검출기별로 저장).
    data/calib_points_episodes.json (calib_from_episodes.py --write) 의 집기 순간을 쓴다. 집게 기울기에 따른 변화도 함께 맞춘다."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    cp = json.load(open(site_paths.P("data/calib_points_episodes.json")))
    ev = [e for e in cp["events"] if e.get("color") and "index" in e and (repo_id is None or e.get("repo") == repo_id)]
    dss = {}
    d = load_servo()
    d.setdefault("target", {})
    for backend in ("mask", "yolo"):
        det = WristDetector(backend=backend, verbose=False)
        if det.name != backend:
            continue
        F, tilt = [], []
        for e in ev:
            ds = dss.setdefault(e["repo"], LeRobotDataset(e["repo"]))
            img = np.ascontiguousarray((ds[e["index"]][cam_key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[:, :, ::-1])
            b = [k for k in det.detect(img) if box_color(img, k["box"]) == e["color"]]
            if b:
                b = max(b, key=lambda k: k["s"])
                F.append([b["u"], b["v"], b["s"]])
                tilt.append(e["tilt"])
        F, tilt = np.array(F), np.array(tilt)
        tilt0 = float(np.median(tilt))
        A = np.c_[tilt - tilt0, np.ones(len(tilt))]
        keep = np.ones(len(F), bool)
        for _ in range(2):                                   # 크게 벗어난 집기(큐브가 가려짐 등) 빼고 다시
            co = np.linalg.lstsq(A[keep], F[keep], rcond=None)[0]
            r = F - A @ co
            keep = (np.abs(r) < 2.5 * r[keep].std(0)).all(1)
        t = dict(u=float(co[1][0]), v=float(co[1][1]), s=float(co[1][2]), tilt0=tilt0, tilt_slope=[float(x) for x in co[0]],
                 std=[float(x) for x in r[keep].std(0)], n=int(keep.sum()))
        d["target"][backend] = t
        print(f"목표({backend}): 기울기 {tilt0:.0f}도에서 중심 ({t['u']:.0f}, {t['v']:.0f}) 크기 {t['s']:.0f} px, 기울기 1도당 ({co[0][0]:+.2f}, {co[0][1]:+.2f}, {co[0][2]:+.2f}), "
              f"흩어짐 ±({t['std'][0]:.0f}, {t['std'][1]:.0f}, {t['std'][2]:.0f}), 집기 {t['n']}/{len(ev)}회")
    save_servo(d)


def fit_target_images(color=None, min_n=6):
    """텔레옵 녹화 없이 추종 목표 맞추기: calib_auto.py / calib_homography.py 가 '집게를 벌린 채 큐브를 집는 자세'에서
    저장한 손목 사진(data/calib_wrist, data/calib_points.json 의 wrist_img)을 쓴다. 저장 형식은 fit_target 과 같다."""
    pts = [p for p in json.load(open(site_paths.P("data/calib_points.json"))) if p.get("wrist_img")]
    wdir = site_paths.D("data/calib_wrist")
    d = load_servo()
    d.setdefault("target", {})
    for backend in ("mask", "yolo"):
        det = WristDetector(backend=backend, verbose=False)
        if det.name != backend:
            continue
        F, tilt = [], []
        for p in pts:
            img = cv2.imread(str(wdir / p["wrist_img"]))
            if img is None:
                continue
            b = det.detect(img)
            if color:
                b = [k for k in b if box_color(img, k["box"]) == color]
            if b:
                b = max(b, key=lambda k: k["s"])
                F.append([b["u"], b["v"], b["s"]])
                tilt.append(float(np.degrees(np.arccos(np.clip(-p["tilt_z"], -1, 1)))))
        if len(F) < min_n:
            print(f"목표({backend}): 큐브가 보인 사진이 {len(F)}/{len(pts)}장뿐 -> 저장 안 함")
            continue
        F, tilt = np.array(F), np.array(tilt)
        tilt0 = float(np.median(tilt))
        A = np.c_[tilt - tilt0, np.ones(len(tilt))]
        keep = np.ones(len(F), bool)
        for _ in range(2):
            co = np.linalg.lstsq(A[keep], F[keep], rcond=None)[0]
            r = F - A @ co
            keep = (np.abs(r) < 2.5 * r[keep].std(0) + 1e-6).all(1)
        t = dict(u=float(co[1][0]), v=float(co[1][1]), s=float(co[1][2]), tilt0=tilt0, tilt_slope=[float(x) for x in co[0]],
                 std=[float(x) for x in r[keep].std(0)], n=int(keep.sum()), src="calib_wrist")
        d["target"][backend] = t
        print(f"목표({backend}): 기울기 {tilt0:.0f}도에서 중심 ({t['u']:.0f}, {t['v']:.0f}) 크기 {t['s']:.0f} px, 기울기 1도당 ({co[0][0]:+.2f}, {co[0][1]:+.2f}, {co[0][2]:+.2f}), "
              f"흩어짐 ±({t['std'][0]:.0f}, {t['std'][1]:.0f}, {t['std'][2]:.0f}), 사진 {t['n']}/{len(pts)}장")
    save_servo(d)


def box_color(img, box):
    """박스 가운데 부분의 색 이름 (채도 높은 픽셀의 H 중앙값을 가장 가까운 색으로)."""
    x, y, w, h = [int(round(v)) for v in box]
    roi = img[max(y + h // 4, 0):y + 3 * h // 4, max(x + w // 4, 0):x + 3 * w // 4]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hsv = hsv[hsv[:, 1] > 80]
    if len(hsv) < 20:
        return None
    hh = hsv[:, 0].astype(float)
    hh[hh > 150] -= 180                                  # 빨강은 0 근처로 모음
    med = float(np.median(hh))
    return min(HUE_CENTER, key=lambda c: abs(med - HUE_CENTER[c]))


def err3(b, t):
    """목표 대비 오차 3개: 화면 좌우 px, 화면 상하 px (둘 다 목표 크기로 환산), 크기 차이(100 x ln)."""
    k = t[2] / b["s"]
    return np.array([(b["u"] - t[0]) * k, (b["v"] - t[1]) * k, 100.0 * np.log(t[2] / b["s"])])


def inside_frac(b, t):
    """큐브 상자 중 목표 상자(중심 t[0], t[1], 한 변 t[2]) 안에 들어온 넓이의 비율 (0~1)."""
    x, y, w, h = b["box"]
    half = t[2] / 2.0
    iw = min(x + w, t[0] + half) - max(x, t[0] - half)
    ih = min(y + h, t[1] + half) - max(y, t[1] - half)
    return float(max(iw, 0.0) * max(ih, 0.0) / max(w * h, 1.0))


YOLO_GATE = "off"         # servo.yolo_gate: off | soft | hard (WristServo sets it)


YOLO_BOX = False          # servo.yolo_box: 색 덩어리와 같은 큐브인 YOLO 상자가 있으면 그 상자로 잼 (WristServo sets it)


def snap_to_yolo(b, dets):
    """색 덩어리(b)와 같은 큐브를 가리키는 YOLO 상자가 있으면 중심·크기를 그 상자로 바꾼다.
    12/15: 빨강의 어두운 옆면이 색 범위에서 빠져 덩어리가 (482,258) 크기 281 로 재졌고(목표보다 위·작음) 추종이 14걸음 맴돌았다.
    같은 화면의 YOLO(v3 그늘 강화판) 상자는 (480,298) 크기 328 로 목표 안이었다.
    같은 큐브로 보는 조건: 덩어리 상자의 85% 이상이 YOLO 상자 안이고, YOLO 상자 넓이가 덩어리 상자의 0.9~1.6배 (붙은 큐브 두 개를 묶은 상자는 제외)."""
    x, y, w, h = b["box"]
    best = None
    for d in dets:
        if d.get("src") != "yolo":
            continue
        X, Y, W_, H_ = d["box"]
        iw = min(x + w, X + W_) - max(x, X)
        ih = min(y + h, Y + H_) - max(y, Y)
        if iw <= 0 or ih <= 0 or iw * ih < 0.85 * w * h or not 0.9 <= (W_ * H_) / max(w * h, 1.0) <= 1.6:
            continue
        if best is None or W_ * H_ < best["box"][2] * best["box"][3]:
            best = d
    if best is None:
        return b
    u, v, sz = _feat(best["box"])
    return dict(b, u=u, v=v, s=sz, box=[float(k) for k in best["box"]], src="color+yolo", blob_box=b["box"])


def pick_det(dets, img, t, color=None, last=None, gate=None):
    """추종할 검출 고르기: 색이 맞는 것 > 직전 위치에 가까운 것 > 목표 자리에 가까운 것.
    img 는 색 판별용 화면 (servo.white_balance 면 흰 바닥 기준으로 맞춘 화면). gate 기본값 = servo.yolo_gate"""
    gate = YOLO_GATE if gate is None else gate
    if color:                                            # 목표 색이 정해져 있으면 그 색 덩어리를 직접 찾음 (YOLO 는 붙은 큐브를 한 상자로 묶거나 놓침, 12/09)
        b = target_blob(img, color, t, last)
        if b is not None and wrist_color.blob_outside_cubes(b, img, dets, color, gate, box_color):
            b = None
        if b is not None and (last is None or np.hypot(b["u"] - last["u"], b["v"] - last["v"]) < 1.2 * last["s"]):
            return snap_to_yolo(b, dets) if YOLO_BOX else b
    if not dets:
        return None
    if color:
        same = [d for d in dets if box_color(img, d["box"]) == color]
        if same:
            dets = same
        elif last is None:
            return None                                  # 처음부터 목표 색이 안 보이면 다른 큐브를 따라가지 않음
        else:                                            # 색 판별이 잠깐 흔들린 경우만 허용: 직전 자리 바로 그 상자
            dets = [d for d in dets if np.hypot(d["u"] - last["u"], d["v"] - last["v"]) < 0.35 * last["s"]]
            if not dets:
                return None                              # 옆 큐브로 갈아타지 않음 (12/09: 파랑 대신 빨강을 집음)
    if last is not None:
        return min(dets, key=lambda d: np.hypot(d["u"] - last["u"], d["v"] - last["v"]))
    return min(dets, key=lambda d: np.linalg.norm(err3(d, t)[:2]))


class WristServo:
    """run.Mover 와 함께 쓴다. descend(): 손목 화면의 큐브가 '사람이 잡던 순간'의 자리·크기가 될 때까지 고쳐 가며 접근.

    카메라가 비스듬히 달려 있어 툴 x, y, z 이동이 화면 좌우·상하·크기에 섞여 나타난다 -> 3x3 관계 M 을 --calib 로 잰다.
    """

    def __init__(self, cfg, cam, det: WristDetector | None = None):
        self.c = (cfg.get("servo") or {})
        self.cam = cam
        global SIZE_FROM_AREA, SHADE_FILL, YOLO_GATE, YOLO_BOX
        YOLO_BOX = bool(self.c.get("yolo_box", False))
        SHADE_FILL = bool(self.c.get("shade_fill", False))
        YOLO_GATE = str(self.c.get("yolo_gate", "off"))
        SIZE_FROM_AREA = float(self.c.get("size_area_k", 1.075)) if self.c.get("size_mode") == "area" else 0.0
        set_hues(self.c.get("hue_center"), self.c.get("hue_edges"))
        self.det = det or WristDetector(weights=HERE / self.c.get("weights", "models/wrist_yolo.pt"), backend=self.c.get("detector", "auto"))
        d = load_servo()
        t = (d.get("target") or {}).get(self.det.name)
        if not t:
            raise RuntimeError(f"추종 목표 없음({self.det.name}): python wrist_servo.py --fit-target <repo_id>")
        self.t0 = np.array([t["u"], t["v"], t["s"]])
        self.t = self.t0.copy()
        self.t_slope = np.array(t.get("tilt_slope", [0, 0, 0]), float)      # 기울기 1도당 목표 변화 (텔레옵에서 맞춤)
        self.t_tilt0 = float(t.get("tilt0", 25.0))
        cal = (d.get("calib") or {}).get(self.det.name) or {}
        if "M" not in cal:
            raise RuntimeError(f"추종 보정값(3x3) 없음({self.det.name}): python wrist_servo.py --calib")
        wb_ref = (d.get("wb_ref") or {}).get("bgr") if self.c.get("white_balance") else None
        if self.c.get("white_balance") and wb_ref is None:
            print("[wrist] servo.white_balance 가 켜져 있지만 기준(wb_ref)이 없음 -> 보정 안 함: python wrist_servo.py --fit-wb all")
        self.balance = wrist_color.WhiteBalancer(wb_ref)     # 이번 실행 동안의 흰 바닥 보정 (꺼져 있으면 화면 그대로)
        self.M = np.array(cal["M"], float)                   # 오차 변화 / 툴 이동(mm), 열 = 툴 x, y, z
        self.Minv = np.linalg.inv(self.M)
        self.log = []

    def see(self, color=None, last=None, settle=None):
        import time
        time.sleep(self.c.get("settle_s", 0.08) if settle is None else settle)
        img = self.cam.read(flush=self.c.get("flush", 2))
        if getattr(self.cam, "stale", False):                # 카메라가 멈춰 옛 화면이 온 경우: 그 화면으로 움직이지 않음 (12/09 연구실: 같은 값이 5걸음 반복)
            print("    [추종] 손목 카메라 화면이 멈춤 -> 이번 화면은 쓰지 않음")
            return None, img
        dets = self.det.detect(img)                          # YOLO 는 원래 화면
        cimg = self.balance(img)                             # 색 판별만 흰 바닥 기준으로 맞춘 화면 (평소 조명이면 그대로)
        b = pick_det(dets, cimg, self.t, color, last)
        if b is None:                                        # 왜 못 봤는지 나중에 확인할 수 있게 저장
            d = HERE / "logs" / "img"
            d.mkdir(parents=True, exist_ok=True)
            vis = cimg.copy()
            for k in dets:
                x, y, w, h = [int(v) for v in k["box"]]
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(vis, str(box_color(img, k["box"])), (x + 4, y + 22), 0, 0.7, (0, 255, 0), 2)
            cv2.imwrite(str(d / f"wrist_miss_{time.strftime('%H%M%S')}_{color}.jpg"), vis)
        return b, img

    def descend(self, mv, z_min, color=None, max_iter=14, verbose=True):
        """mv.q 에서 시작. 맞으면 True. 큐브를 못 보거나 너무 멀리 고쳐야 하면 False."""
        gain = self.c.get("gain", 0.6)
        tol_px, tol_s = self.c.get("tol_px", 25), self.c.get("tol_size", 7.0)
        max_step, max_total = self.c.get("max_step_mm", 12.0), self.c.get("max_total_xy_mm", 80.0)
        p_start = mv.tool(mv.q)
        Tq = mv.kin.fk(mv.q)
        tilt = float(np.degrees(np.arccos(np.clip(-Tq[2, 2], -1, 1))))
        self.t = self.t0 + self.t_slope * (tilt - self.t_tilt0)             # 기울여 잡을수록 큐브가 화면 아래쪽에 옴
        try:
            import live
            live.get().status(target=self.t.tolist())
        except Exception:  # noqa: BLE001
            pass
        last = None
        prev_e = None
        boost = 1.0
        seen_prev = None                                     # 직전 걸음에서 본 (u, v, s)
        prev = None                                          # (오차, 실제 툴 자세) 직전 값
        import time as _time
        self.tm = dict(see=0.0, plan=0.0, move=0.0, n=0)     # 걸음 시간 내역 (보기·계산·이동). run.py 가 '맞추기' 뒤에 출력
        for it in range(max_iter):
            _t = _time.perf_counter()
            b, img = self.see(color, last)
            self.tm["see"] += _time.perf_counter() - _t
            self.tm["n"] += 1
            for _ in range(2 if it == 0 else 0):             # 첫 화면은 팔이 아직 덜 멈췄을 수 있음 (12/09: 흔들린 화면으로 3번 실패) -> 잠깐 기다려 다시 봄
                if b is not None:
                    break
                b, img = self.see(color, last, settle=0.3)
            if b is None:
                if verbose:
                    print(f"    [추종 {it}] 손목 화면에 {color or '큐브'} 없음")
                return False
            last = b
            e = err3(b, self.t)
            T_now = mv.kin.fk_motor(mv.robot.read())         # 명령이 아니라 실제로 와 있는 자세
            if prev is not None:
                moved = prev[1][:3, :3].T @ (T_now[:3, 3] - prev[1][:3, 3]) * 1000.0
                with open(STEP_LOG, "a") as f:
                    f.write(json.dumps(dict(d=moved.tolist(), de=(e - prev[0]).tolist(), color=color)) + "\n")
            prev = (e, T_now)
            lateral = self.c.get("center_mode", "pixel") == "lateral"
            if lateral:
                # 남은 이동을 통째로 구한 뒤, 옆으로 많이 가야 하면 옆 이동만 먼저 하고 내려가지 않는다.
                # (기존 방식은 '크기는 그대로 두고 화면 가운데로' 를 풀어서, 비스듬한 카메라 때문에 옆으로 4~6cm 돌아갔다 옴
                #  -> 12/09 연구실: 그 사이 벌린 집게가 바구니 벽을 침)
                step = -(self.Minv @ e)
                center = float(np.hypot(step[0], step[1])) > self.c.get("center_first_mm", 10.0)
                if center:
                    step[2] = 0.0
            else:
                e_use = e.copy()
                center = np.linalg.norm(e[:2]) > self.c.get("center_first_px", 90)
                if center:                                   # 많이 어긋났으면 다가가기보다 가운데 맞추기 먼저 (12/09 초록)
                    e_use[2] = 0.0
                step = -(self.Minv @ e_use)                  # 목표까지 남은 이동 (툴 x, y, z mm)
            phase = "center" if center else "approach"
            self.log.append(dict(it=it, u=b["u"], v=b["v"], s=b["s"], e=e.tolist(), step=step.tolist()))
            import live
            live.get().status(status=f"servo step {it} ({phase})", line=f"servo {it}: cube ({b['u']:.0f},{b['v']:.0f}) size {b['s']:.0f} | err u {e[0]:+.0f}px v {e[1]:+.0f}px size {e[2]:+.0f}% | move x{step[0]:+.0f} y{step[1]:+.0f} z{step[2]:+.0f} mm")
            if verbose:
                print(f"    [추종 {it}] 큐브 ({b['u']:.0f},{b['v']:.0f}) 크기 {b['s']:.0f} | 오차 좌우 {e[0]:+.0f}px 상하 {e[1]:+.0f}px 크기 {e[2]:+.0f}% "
                      f"-> 남은 이동 x{step[0]:+.0f} y{step[1]:+.0f} z{step[2]:+.0f} mm [{phase}]")
            fr = inside_frac(b, self.t)
            lo, hi = self.c.get("accept_size_range", [0.8, 1.2])
            mostly_in = "accept_inside" in self.c and fr >= self.c["accept_inside"] and lo <= b["s"] / self.t[2] <= hi
            if mostly_in and verbose and not (np.linalg.norm(e[:2]) < tol_px and abs(e[2]) < tol_s):
                print(f"    [추종] 큐브 상자의 {fr * 100:.0f}% 가 목표 안 (크기 {b['s'] / self.t[2] * 100:.0f}%) -> 집음")
            if mostly_in or (np.linalg.norm(e[:2]) < tol_px and abs(e[2]) < tol_s):
                mv.follow([mv.q], tol=mv.m["tol_fine"], timeout=0.5)     # 닫기 전에만 정밀 정지
                return True
            # 정체: 움직이라고 했는데 화면이 그대로이고(작은 걸음이 마찰·바닥 한계에 묻힘) 이미 끝 판정 범위(1.5 x tol_px) 안 -> 지금 집음.
            #   12/15 빨강: (-3,-32px, +1%) 에서 4걸음 그대로 있다가 흔들려 14걸음을 다 쓰고, 결국 같은 범위 판정으로 집었다 (6.4초)
            if self.c.get("stuck_accept") and seen_prev is not None and it >= 2 \
                    and abs(b["u"] - seen_prev[0]) < 4 and abs(b["v"] - seen_prev[1]) < 4 and abs(b["s"] / seen_prev[2] - 1) < 0.02 \
                    and np.linalg.norm(e[:2]) < 1.5 * tol_px and abs(e[2]) < tol_s:
                if verbose:
                    print("    [추종] 화면이 그대로 (걸음이 안 먹힘), 오차는 끝 판정 범위 안 -> 집음")
                mv.follow([mv.q], tol=mv.m["tol_fine"], timeout=0.5)
                return True
            seen_prev = (b["u"], b["v"], b["s"])
            # 진동·정체 판정에 쓰는 벡터: 기존 방식은 화면 오차(px), lateral 방식은 남은 이동(mm. 옆 이동 단계에서는 옆 성분만)
            cmp = (step[:2].copy() if center else step.copy()) if lateral else e[:2]
            if lateral and prev_e is not None and len(prev_e) != len(cmp):
                prev_e = None                                # 단계가 바뀌면 비교하지 않음
            if prev_e is not None and float(prev_e @ cmp) < 0 and np.linalg.norm(cmp) > 0.5 * np.linalg.norm(prev_e):
                gain *= 0.5                                  # 목표를 지나쳐 반대편으로 넘어감(진동) -> 걸음을 줄임 (12/09 빨강)
                boost = 1.0
            elif prev_e is not None and float(prev_e @ cmp) > 0 and np.linalg.norm(cmp) > 0.75 * np.linalg.norm(prev_e):
                boost = min(boost * 1.7, 4.0)                # 움직이라고 했는데 그대로 -> 작은 명령이 마찰에 묻힘. 걸음을 키움 (12/09 초록: 3~4mm 앞에서 4초 정지)
            else:
                boost = 1.0
            prev_e = cmp
            first = it == 0 and self.c.get("first_step_max_mm")   # 첫 걸음만 크게 (첫 화면의 남은 이동 40~46mm 가 20+20 으로 잘려 늘 3걸음, Fable 검토)
            step = (self.c.get("first_step_gain", gain) if first else gain) * boost * step
            n = np.linalg.norm(step)
            lim = float(self.c.get("first_step_max_mm")) if first else max_step
            if n > lim:
                step *= lim / n
            _t = _time.perf_counter()
            T = mv.kin.fk(mv.q)
            p = T[:3, 3] + T[:3, :3] @ (step / 1000.0)
            p[2] = max(p[2], z_min)
            if np.linalg.norm((p - p_start)[:2]) * 1000 > max_total:
                if verbose:
                    print(f"    [추종] 처음 위치에서 {max_total:.0f}mm 넘게 벗어남 -> 중단")
                return False
            path = None
            for frac in (1.0, 0.5):                          # 벽에 걸리면 절반만 움직여 봄
                try:
                    p_try = T[:3, 3] + (p - T[:3, 3]) * frac
                    path = mv.line(mv.q, p_try, step=0.01)
                    mv.check(mv.q, path, False, "추종 이동", clear_xy=(mv.cfg.get("geometry") or {}).get("servo_clear_xy"))
                    break
                except Exception as ex:  # noqa: BLE001  (run.ReachError: 벽·작업 범위)
                    path, why = None, str(ex)
            if path is None:
                ok = np.linalg.norm(e[:2]) < 2.0 * tol_px and abs(e[2]) < 2.0 * tol_s
                if verbose:
                    print(f"    [추종] 더 못 움직임 ({why}) -> " + ("지금 자리에서 집음" if ok else "포기"))
                return ok
            self.tm["plan"] += _time.perf_counter() - _t
            _t = _time.perf_counter()
            mv.follow(path, tol=self.c.get("step_tol_deg", 1.5), timeout=self.c.get("step_timeout_s", 0.8))
            self.tm["move"] += _time.perf_counter() - _t
        b, _ = self.see(color, last)
        return b is not None and np.linalg.norm(err3(b, self.t)[:2]) < 1.5 * tol_px


# ---------------------------------------------------------------- 보정 (실제 로봇을 조금씩 움직여 J, D 측정)
def calibrate(color=None, slow=True, a_n=16):
    import time

    import yaml

    import run
    from camera import Camera
    from detect import load_colors
    from kinematics import SO101Kinematics
    from robot_io import Robot
    from walls import Walls
    cfg = yaml.safe_load(open(site_paths.P("config.yaml")))
    sc = cfg.get("servo") or {}
    kin, walls, m = SO101Kinematics.from_config(cfg), Walls.from_config(cfg), cfg["motion"]
    H, ccfg = np.load(site_paths.P("H.npy")), load_colors()
    det = WristDetector(backend=sc.get("detector", "auto"))
    tgt = (load_servo().get("target") or {}).get(det.name)
    if not tgt:
        raise SystemExit(f"먼저: python wrist_servo.py --fit-target <repo_id>  (목표 없음: {det.name})")
    T3 = np.array([tgt["u"], tgt["v"], tgt["s"]])
    cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"])
    wcam = Camera(cfg["camera"].get("wrist_index", "/dev/cam_wrist"), 640, 480)
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
    robot.set_motion_params(acceleration=m.get("acceleration"), velocity=m.get("velocity"))
    robot.torque(True)
    mv = run.Mover(robot, kin, cfg, walls, slow=slow)
    ok = False

    state = {"color": None, "last": None}

    def measure(n=3):
        time.sleep(0.4)
        F = []
        for _ in range(n):
            img = wcam.read(flush=4)
            b = pick_det(det.detect(img), img, T3, state["color"], state["last"])
            if b is not None:
                state["last"] = b
                F.append([b["u"], b["v"], b["s"]])
        return np.median(np.array(F), axis=0) if F else None

    def move_tool(d_mm):
        T = kin.fk(mv.q)
        p = T[:3, 3] + T[:3, :3] @ (np.asarray(d_mm, float) / 1000.0)
        path = mv.line(mv.q, p, step=0.005)
        mv.check(mv.q, path, False, "보정 이동")
        mv.follow(path, tol=m["tol_fine"], timeout=1.0)

    try:
        mv.goto_motor(cfg["home_pose"], check=False)
        dets = run.shoot(cam, H, ccfg, cfg, "servo_calib")
        order = [color] if color else run.order_nearest(dets, (0.2, 0.0))
        for c in order:
            if c not in dets:
                continue
            x, y, yaw = dets[c]
            try:
                run.plan_pick(mv, mv.q, x, y, yaw)                      # 벽 검사 통과하는 큐브만
                break
            except run.ReachError as e:
                print(f"  {c}: 건너뜀 - {e}")
        else:
            raise SystemExit("보정에 쓸 수 있는 큐브가 없음")
        print(f"보정 대상: {c} ({x:.3f},{y:.3f})")
        over = mv.line(mv.q, (x, y, m["z_carry"]), yaw_end=yaw, step=0.02)
        down = mv.line(over[-1], (x, y, m["z_grasp"] + sc.get("pre_height", 0.05)), step=0.01)
        mv.follow(over, grip=m["gripper_open"])
        mv.follow(down, tol=m["tol_fine"])
        state["color"] = c
        f0 = measure()
        if f0 is None:
            raise SystemExit(f"손목 화면에서 {c} 큐브를 못 찾음 (위 카메라 좌표가 너무 어긋났거나 검출 실패)")
        print(f"  시작: 큐브 ({f0[0]:.0f},{f0[1]:.0f}) 크기 {f0[2]:.0f}  (목표 ({tgt['u']:.0f},{tgt['v']:.0f}) 크기 {tgt['s']:.0f})")
        E = lambda f: err3(dict(u=f[0], v=f[1], s=f[2]), T3)
        rng = np.random.default_rng(0)
        T0 = kin.fk(mv.q)
        D, DE, pos = [], [], np.zeros(3)
        down_mm = float(np.clip((sc.get("pre_height", 0.05) - 0.022) * 1000.0, 2.0, 14.0))
        ABS = []                                             # 걸음별 절대값 (나중에 잘린 걸음·밀린 걸음을 가려내려고 남김)
        f_prev, T_prev = f0, kin.fk_motor(robot.read())
        for i in range(a_n):
            # 시작점 기준 툴 좌표 (mm). 아래로는 집게 끝이 큐브 윗면보다 위에 있을 만큼만 (12/09 연구실: 14mm 내려갔다가 집게가 큐브를 밀어 측정이 틀어짐)
            tgt_p = np.clip(rng.uniform(-14, 14, 3), [-14, -14, -6], [14, 14, down_mm])
            move_tool((tgt_p - pos).tolist())
            pos = tgt_p
            f = measure(2)
            T_now = kin.fk_motor(robot.read())
            if f is None:
                print(f"  {i}: 큐브를 놓침 -> 이 걸음은 버림")
                f_prev = None
                continue
            if f_prev is not None:
                D.append(T_prev[:3, :3].T @ (T_now[:3, 3] - T_prev[:3, 3]) * 1000.0)       # 실제로 움직인 양 (툴 좌표)
                DE.append(E(f) - E(f_prev))
            f_prev, T_prev = f, T_now
            b_ = state["last"]["box"]
            ABS.append(dict(i=i, pos=(T0[:3, :3].T @ (T_now[:3, 3] - T0[:3, 3]) * 1000.0).tolist(), f=[float(v) for v in f], box=[float(v) for v in b_],
                            clip=bool(b_[0] <= 2 or b_[1] <= 2 or b_[0] + b_[2] >= 638 or b_[1] + b_[3] >= 478)))
        D, DE = np.array(D), np.array(DE)
        with open(STEP_LOG.with_name("servo_calib_abs.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M"), color=c, f0=[float(v) for v in f0], steps=ABS)) + "\n")
        M = np.linalg.lstsq(D, DE, rcond=None)[0].T
        res = DE - D @ M.T
        cond = np.linalg.cond(M)
        print(f"걸음 {len(D)}개로 맞춤. 남은 오차(표준편차): 좌우 {res[:, 0].std():.0f}px 상하 {res[:, 1].std():.0f}px 크기 {res[:, 2].std():.1f}%")
        print(f"M (오차/mm, 열 = 툴 x y z) =\n{np.round(M, 2)}\n조건수 {cond:.1f}")
        with open(STEP_LOG, "a") as fh:
            for dd, de in zip(D, DE):
                fh.write(json.dumps(dict(d=dd.tolist(), de=de.tolist(), color=c, src="calib")) + "\n")
        raw = dict(n=len(D))
        if len(D) < 8 or cond > 40 or res[:, 0].std() > 45 or res[:, 1].std() > 45:
            raise SystemExit("측정값이 부족하거나 맞춘 뒤 오차가 큼(추적 대상이 바뀌었을 수 있음) -> 저장 안 함")
        d = load_servo()
        d.setdefault("calib", {})[det.name] = dict(M=M.tolist(), raw=raw, time=time.strftime("%Y-%m-%d %H:%M"))
        save_servo(d)
        print(f"저장: {SERVO_PATH.relative_to(HERE)}")
        mv.follow(mv.line(mv.q, (x, y, m["z_carry"]), step=0.01))
        mv.goto_motor(cfg["home_pose"])
        if cfg.get("rest_pose"):
            mv.goto_motor(cfg["rest_pose"], check=False)
        ok = True
    except (run.Abort, KeyboardInterrupt, SystemExit, run.ReachError) as e:
        print("[정지]", e)
        mv.halt()
    finally:
        if not ok:
            robot.hold_on_exit()
            print("토크를 켠 채 종료 -> python run.py --rest")
        robot.disconnect()
        cam.release()
        wcam.release()


def refit(min_move=2.0):
    """지금까지 쌓인 추종 걸음(실제 이동량, 화면 오차 변화)으로 M 을 다시 맞춘다."""
    rows = [json.loads(x) for x in open(STEP_LOG)] if STEP_LOG.exists() else []
    D = np.array([r["d"] for r in rows]); DE = np.array([r["de"] for r in rows])
    if len(D):
        keep = (np.linalg.norm(D, axis=1) > min_move) & (np.linalg.norm(D, axis=1) < 40) & (np.abs(DE[:, 2]) < 80)
        D, DE = D[keep], DE[keep]
    if len(D) < 12:
        print(f"걸음 {len(D)}개 - 12개 이상 쌓인 뒤 다시")
        return
    M = np.linalg.lstsq(D, DE, rcond=None)[0].T
    for _ in range(2):                                       # 크게 벗어난 걸음(큐브가 바뀜 등) 빼고 다시
        r = np.linalg.norm((DE - D @ M.T) / np.array([40, 40, 8]), axis=1)
        k = r < 2.5
        if k.sum() >= 12:
            M = np.linalg.lstsq(D[k], DE[k], rcond=None)[0].T
    res = DE[k] - D[k] @ M.T
    print(f"걸음 {int(k.sum())}/{len(D)}개로 맞춤. 남은 오차: 좌우 {res[:, 0].std():.0f}px 상하 {res[:, 1].std():.0f}px 크기 {res[:, 2].std():.1f}% | 조건수 {np.linalg.cond(M):.1f}")
    print(np.round(M, 2))
    d = load_servo()
    name = "yolo" if "yolo" in (d.get("calib") or {}) else "mask"
    d["calib"][name]["M_prev"] = d["calib"][name].get("M")
    d["calib"][name]["M"] = M.tolist()
    save_servo(d)
    print("저장:", SERVO_PATH.name)


def learned_offset(x, y, min_n=4):
    """지난 추종들이 위 카메라 예측에서 평균적으로 얼마나 고쳤는지 (dx, dy, dz) m. 가까운 큐브의 기록에 더 큰 무게."""
    if not OFFSET_LOG.exists():
        return np.zeros(3)
    R = np.array([[r["x"], r["y"], r["dx"], r["dy"], r["dz"]] for r in map(json.loads, open(OFFSET_LOG))][-60:])
    if len(R) < min_n:
        return np.zeros(3)
    w = np.exp(-((R[:, 0] - x) ** 2 + (R[:, 1] - y) ** 2) / (2 * 0.08 ** 2)) + 0.05
    return (R[:, 2:] * w[:, None]).sum(0) / w.sum()


def log_offset(x, y, p_pred, p_final, color=None):
    d = np.asarray(p_final) - np.asarray(p_pred)
    with open(OFFSET_LOG, "a") as f:
        f.write(json.dumps(dict(x=float(x), y=float(y), dx=float(d[0]), dy=float(d[1]), dz=float(d[2]), color=color)) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-target", metavar="REPO_ID", help="텔레옵 에피소드에서 추종 목표(잡는 순간 화면 위치) 추정")
    ap.add_argument("--fit-target-images", action="store_true", help="보정 때 저장한 손목 사진(data/calib_wrist)으로 추종 목표 추정 (텔레옵 녹화가 없을 때)")
    ap.add_argument("--calib", action="store_true", help="실제 로봇을 조금씩 움직여 화면-집게 관계 측정")
    ap.add_argument("--color", help="--calib 에 쓸 큐브 색 (기본: 가장 가까운 안전한 큐브)")
    ap.add_argument("--fast", action="store_true", help="--calib 를 보통 속도로")
    ap.add_argument("--refit", action="store_true", help="쌓인 추종 걸음 기록으로 화면-집게 관계(M) 다시 맞춤")
    ap.add_argument("--fit-wb", metavar="SRC", help="servo.white_balance 기준: all(텔레옵 녹화) | REPO_ID | images(data/calib_wrist)")
    a = ap.parse_args()
    if a.fit_wb:
        wrist_color.fit_wb(a.fit_wb)
    if a.fit_target:
        fit_target(None if a.fit_target == "all" else a.fit_target)
    if a.fit_target_images:
        fit_target_images(a.color)
    if a.calib:
        calibrate(a.color, slow=not a.fast)
    if a.refit:
        refit()
    if not a.fit_target and not a.fit_target_images and not a.calib and not a.refit and not a.fit_wb:
        print(__doc__)
        print(json.dumps(load_servo(), indent=1)[:1200])
