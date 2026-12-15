"""HSV 색 분할로 큐브 검출 -> 로봇 좌표 (x, y, yaw).

colors.json 형식
{
  "colors": {"red": {"lo": [170,120,70], "hi": [8,255,255]}, ...},   # lo[0] > hi[0] 이면 H 가 0/180 을 감싸는 범위(빨강)
  "roi": [[u,v],[u,v],[u,v],[u,v]],      # 바구니 안쪽 영역 (없으면 전체 화면). 색 마스크를 이 안으로 자름
  "floor_roi": [[u,v], ...],             # (선택) 바구니 '바닥' 다각형. 덩어리 중심이 이 안(+floor_margin_px)일 때만 큐브로 인정
  "floor_margin_px": 8,                  #        -> 벽 구멍으로 보이는 나무 책상, 손잡이 구멍 오검출 제거
  "cube_area_px": 600,                   # (선택) 큐브 1개 픽셀 면적. 붙어 있는 같은 색 큐브 분리에 사용
  "min_area": 150, "max_area": 20000     # 픽셀 면적 범위
}

함수
  detect(img, H, ccfg)            -> {color: (x, y, yaw)}       # 기존(색마다 1개, legacy 모드)
  detect_instances(img, H, ccfg)  -> [dict(color, x, y, yaw, u, v, ...)]   # 개체 단위(같은 색 여러 개, 9개 대응)

CLI:  python detect.py img.jpg [--show] [--instances]     # 이미지 하나 검출 결과 출력
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

import site_paths

HERE = Path(__file__).resolve().parent
COLOR_ORDER = ["red", "orange", "yellow", "green", "blue"]
DRAW_BGR = {"red": (0, 0, 255), "orange": (0, 140, 255), "yellow": (0, 230, 255),
            "green": (0, 200, 0), "blue": (255, 80, 0)}


def load_colors(path=None) -> dict:
    path = path or site_paths.P("colors.json")
    with open(path) as f:
        return json.load(f)


def save_colors(cfg: dict, path=None):
    path = path or site_paths.P("colors.json")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def color_mask(hsv, lo, hi):
    lo, hi = list(lo), list(hi)
    if lo[0] <= hi[0]:
        return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    # 빨강처럼 H 가 0/180 경계를 넘는 경우: [lo_h,179] U [0,hi_h]
    m1 = cv2.inRange(hsv, np.array([lo[0], lo[1], lo[2]], np.uint8), np.array([179, hi[1], hi[2]], np.uint8))
    m2 = cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), np.array([hi[0], hi[1], hi[2]], np.uint8))
    return m1 | m2


def roi_mask(shape, roi):
    m = np.zeros(shape[:2], np.uint8)
    if roi:
        cv2.fillPoly(m, [np.array(roi, np.int32)], 255)
    else:
        m[:] = 255
    return m


def in_floor(ccfg: dict, u: float, v: float) -> bool:
    """덩어리 중심 (u,v) 가 바구니 바닥 다각형(floor_roi) 안(+여유)에 있는지. floor_roi 가 없으면 항상 True."""
    poly = ccfg.get("floor_roi")
    if not poly:
        return True
    d = cv2.pointPolygonTest(np.array(poly, np.float32), (float(u), float(v)), True)
    return d >= -float(ccfg.get("floor_margin_px", 8))


_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def detect_pixels(img, ccfg: dict, colors=None) -> dict:
    """{color: dict(u, v, angle, area, box)}  (angle: 이미지 상 minAreaRect 각도 deg)"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    rm = roi_mask(img.shape, ccfg.get("roi"))
    amin, amax = ccfg.get("min_area", 150), ccfg.get("max_area", 20000)
    out = {}
    for name in colors or COLOR_ORDER:
        rng = ccfg["colors"].get(name)
        if not rng:
            continue
        m = color_mask(hsv, rng["lo"], rng["hi"]) & rm
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _KERNEL)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _KERNEL)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            a = cv2.contourArea(c)
            if amin <= a <= amax and (best is None or a > best[0]):
                (_, _), (rw, rh), _ = cv2.minAreaRect(c)      # 길쭉한 덩어리(벽 틈으로 보이는 책상 띠) 제외. 12/15: 20x150px 띠가 노랑으로 잡힘
                if max(rw, rh) > float(ccfg.get("max_aspect", 3.0)) * max(min(rw, rh), 1.0):
                    continue
                if ccfg.get("floor_roi"):          # 바닥 밖(벽 구멍 등) 덩어리 제외
                    M0 = cv2.moments(c)
                    if M0["m00"] <= 0 or not in_floor(ccfg, M0["m10"] / M0["m00"], M0["m01"] / M0["m00"]):
                        continue
                best = (a, c)
        if best is None:
            continue
        a, c = best
        (u, v), (w, h), ang = cv2.minAreaRect(c)
        M = cv2.moments(c)
        if M["m00"] > 0:
            u, v = M["m10"] / M["m00"], M["m01"] / M["m00"]
        box = cv2.boxPoints(((u, v), (w, h), ang))
        out[name] = dict(u=float(u), v=float(v), angle=float(ang), area=float(a),
                         box=box.tolist(), fill=float(a / max(w * h, 1)))
    # 같은 덩어리가 두 색으로 잡히면(예: 빨강/주황) 면적 큰 쪽만 유지
    names = list(out)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a in out and b in out:
                d = math.hypot(out[a]["u"] - out[b]["u"], out[a]["v"] - out[b]["v"])
                if d < 0.5 * math.sqrt(min(out[a]["area"], out[b]["area"])):
                    del out[a if out[a]["area"] < out[b]["area"] else b]
    return out


def pix_to_robot(H, u, v):
    p = H @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def box_yaw_robot(H, box):
    """minAreaRect 상자의 한 변을 로봇 좌표로 옮겨 큐브 면 방향(deg, [-45,45)) 계산."""
    p0 = pix_to_robot(H, *box[0])
    p1 = pix_to_robot(H, *box[1])
    yaw = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    return (yaw + 45) % 90 - 45


def detect(img, H, ccfg: dict, colors=None) -> dict:
    """{color: (x, y, yaw_deg)} 로봇 좌표(m)."""
    res = {}
    for name, d in detect_pixels(img, ccfg, colors).items():
        x, y = pix_to_robot(H, d["u"], d["v"])
        res[name] = (x, y, box_yaw_robot(H, d["box"]))
    return res


# ---------------------------------------------------------------- 개체 단위 검출 (같은 색 여러 개)
def _blob_info(c_or_pts, area=None) -> dict:
    (u, v), (w, h), ang = cv2.minAreaRect(c_or_pts)
    a = float(cv2.contourArea(c_or_pts)) if area is None else float(area)
    if area is None:
        M = cv2.moments(c_or_pts)
        if M["m00"] > 0:
            u, v = M["m10"] / M["m00"], M["m01"] / M["m00"]
    box = cv2.boxPoints(((u, v), (w, h), ang))
    return dict(u=float(u), v=float(v), angle=float(ang), area=a, box=box.tolist(),
                fill=float(a / max(w * h, 1)), aspect=float(max(w, h) / max(min(w, h), 1e-6)))


def _split_blob(mask, contour, n: int) -> list[dict]:
    """붙어 있는 같은 색 큐브 n 개를 k-means(픽셀 좌표)로 나눔."""
    sub = np.zeros_like(mask)
    cv2.drawContours(sub, [contour], 0, 255, -1)
    ys, xs = np.nonzero(sub & mask)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    if len(pts) < n * 10:
        return [_blob_info(contour)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lab, _ = cv2.kmeans(pts, n, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for k in range(n):
        p = pts[lab.ravel() == k]
        if len(p) < 10:
            continue
        d = _blob_info(p.reshape(-1, 1, 2), area=len(p))
        d["u"], d["v"] = float(p[:, 0].mean()), float(p[:, 1].mean())
        d["split"] = n
        out.append(d)
    return out


def dedupe_instances(insts: list[dict]) -> list[dict]:
    """같은 덩어리가 두 색(또는 두 검출기)으로 잡히면 면적(또는 점수) 큰 쪽만 유지."""
    keep = []
    for d in sorted(insts, key=lambda d: (d.get("score", 1.0), d["area"]), reverse=True):
        if all(math.hypot(d["u"] - k["u"], d["v"] - k["v"]) >= 0.5 * math.sqrt(min(d["area"], k["area"]))
               for k in keep):
            keep.append(d)
    return keep


def detect_instances_px(img, ccfg: dict, colors=None) -> list[dict]:
    """[dict(color, u, v, angle, area, box, fill, score, src)]  - 색마다 덩어리를 '모두' 반환."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    rm = roi_mask(img.shape, ccfg.get("roi"))
    amin, amax = ccfg.get("min_area", 150), ccfg.get("max_area", 20000)
    cube_a = ccfg.get("cube_area_px")
    out = []
    for name in colors or COLOR_ORDER:
        rng = ccfg["colors"].get(name)
        if not rng:
            continue
        m = color_mask(hsv, rng["lo"], rng["hi"]) & rm
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _KERNEL)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _KERNEL)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if not amin <= a <= amax:
                continue
            d = _blob_info(c)
            parts = [d]
            # 큐브 2개 이상이 붙은 덩어리: 면적이 크고 (길쭉하거나 덜 찼을 때) 분리
            if cube_a and a > 1.6 * cube_a and (d["aspect"] > 1.45 or d["fill"] < 0.7):
                parts = _split_blob(m, c, max(2, min(4, int(round(a / cube_a)))))
            for p in parts:
                if in_floor(ccfg, p["u"], p["v"]):
                    out.append(dict(color=name, score=1.0, src="hsv", **p))
    return dedupe_instances(out)


def instances_to_robot(H, insts: list[dict]) -> list[dict]:
    """픽셀 검출 -> 로봇 좌표 (x, y, yaw) 추가."""
    res = []
    for d in insts:
        x, y = pix_to_robot(H, d["u"], d["v"])
        res.append({**d, "x": x, "y": y, "yaw": box_yaw_robot(H, d["box"])})
    return res


def detect_instances(img, H, ccfg: dict, colors=None) -> list[dict]:
    return instances_to_robot(H, detect_instances_px(img, ccfg, colors))


def instances_to_legacy(insts: list[dict]) -> dict:
    """개체 목록 -> 기존 형식 {color: (x, y, yaw)} (색마다 점수·면적이 가장 큰 것 1개)."""
    out, best = {}, {}
    for d in insts:
        k = (d.get("score", 1.0), d["area"])
        if d["color"] not in best or k > best[d["color"]]:
            best[d["color"]] = k
            out[d["color"]] = (d["x"], d["y"], d["yaw"])
    return out


def draw_instances(img, insts: list[dict], ccfg: dict | None = None):
    vis = img.copy()
    if ccfg:
        if ccfg.get("roi"):
            cv2.polylines(vis, [np.array(ccfg["roi"], np.int32)], True, (255, 255, 255), 1)
        if ccfg.get("floor_roi"):
            cv2.polylines(vis, [np.array(ccfg["floor_roi"], np.int32)], True, (255, 0, 255), 1)
    for i, d in enumerate(insts):
        col = DRAW_BGR.get(d["color"], (255, 255, 255))
        cv2.drawContours(vis, [np.array(d["box"], np.int32)], 0, col, 2)
        cv2.circle(vis, (int(d["u"]), int(d["v"])), 3, col, -1)
        txt = f"{i}:{d['color']}"
        if "x" in d:
            txt += f" ({d['x'] * 100:.1f},{d['y'] * 100:.1f}) {d['yaw']:.0f}d"
        cv2.putText(vis, txt, (int(d["u"]) + 8, int(d["v"]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(vis, txt, (int(d["u"]) + 8, int(d["v"]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return vis


def draw(img, det_px: dict, roi=None, robot_xy: dict | None = None):
    vis = img.copy()
    if roi:
        cv2.polylines(vis, [np.array(roi, np.int32)], True, (255, 255, 255), 2)
    for name, d in det_px.items():
        col = DRAW_BGR.get(name, (255, 255, 255))
        cv2.drawContours(vis, [np.array(d["box"], np.int32)], 0, col, 2)
        cv2.circle(vis, (int(d["u"]), int(d["v"])), 3, col, -1)
        txt = name
        if robot_xy and name in robot_xy:
            x, y, yaw = robot_xy[name]
            txt += f" ({x * 100:.1f},{y * 100:.1f})cm {yaw:.0f}d"
        cv2.putText(vis, txt, (int(d["u"]) + 8, int(d["v"]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(vis, txt, (int(d["u"]) + 8, int(d["v"]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return vis


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    ccfg = load_colors()
    img = cv2.imread(sys.argv[1])
    Hp = site_paths.P("H.npy")
    if "--instances" in sys.argv:
        ins = detect_instances_px(img, ccfg)
        if Hp.exists():
            ins = instances_to_robot(np.load(Hp), ins)
        for i, d in enumerate(ins):
            print(f"{i:2d} {d['color']:7s} px=({d['u']:.0f},{d['v']:.0f}) area={d['area']:.0f}"
                  + (f"  robot=({d['x']:.3f},{d['y']:.3f}) yaw={d['yaw']:.1f}" if "x" in d else ""))
        print(f"총 {len(ins)}개")
        if "--show" in sys.argv:
            cv2.imshow("detect", draw_instances(img, ins, ccfg))
            cv2.waitKey(0)
        sys.exit(0)
    px = detect_pixels(img, ccfg)
    rob = detect(img, np.load(Hp), ccfg) if Hp.exists() else None
    for n in COLOR_ORDER:
        if n in px:
            s = f"{n:7s} px=({px[n]['u']:.0f},{px[n]['v']:.0f}) area={px[n]['area']:.0f}"
            if rob:
                s += f"  robot=({rob[n][0]:.3f},{rob[n][1]:.3f}) yaw={rob[n][2]:.1f}"
            print(s)
        else:
            print(f"{n:7s} 미검출")
    if "--show" in sys.argv:
        cv2.imshow("detect", draw(img, px, ccfg.get("roi"), rob))
        cv2.waitKey(0)
