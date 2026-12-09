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
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SERVO_PATH = HERE / "data" / "wrist_servo.json"
_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def cube_blobs(img, min_area=1500):
    """채도 높은 덩어리(보라색 집게·나무 책상 제외) -> [dict(u, v, area, box=[x, y, w, h], s)] 큰 순.
    나무 책상은 채도가 낮고(평균 S < 140) 모양이 길쭉하거나 박스를 덜 채워서 걸러진다."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 120) & (hsv[..., 2] > 70) & ~((hsv[..., 0] > 112) & (hsv[..., 0] < 172))).astype(np.uint8) * 255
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
        if cv2.mean(hsv[..., 1], one)[0] < 150:
            continue
        M = cv2.moments(c)
        out.append(dict(u=M["m10"] / M["m00"], v=M["m01"] / M["m00"], area=float(a), box=[x, y, w, hh],
                        s=float(np.sqrt(a)), src="mask"))
    return sorted(out, key=lambda d: -d["area"])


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
    json.dump(d, open(SERVO_PATH, "w"), indent=1)


def fit_target(repo_id, cam_key="observation.images.wrist"):
    """텔레옵 에피소드에서 '그리퍼를 닫는 순간' 손목 화면의 큐브 위치·크기 -> 추종 목표 (검출기별로 저장)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ev = json.load(open(HERE / "data" / "calib_points_episodes.json"))["events"]
    ds = LeRobotDataset(repo_id)
    ep_idx = np.array(ds.hf_dataset["episode_index"]).astype(int)
    start = {int(e): int(np.argmax(ep_idx == e)) for e in np.unique(ep_idx)}
    d = load_servo()
    d.setdefault("target", {})
    for backend in ("mask", "yolo"):
        det = WristDetector(backend=backend, verbose=False)
        if det.name != backend:
            continue
        F = []
        for e in ev:
            i = start[e["ep"]] + int(round(e["t"] * 30))
            img = np.ascontiguousarray((ds[i][cam_key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[:, :, ::-1])
            b = det.detect(img)
            if b:
                b = max(b, key=lambda k: k["s"])
                F.append([b["u"], b["v"], b["s"]])
        F = np.array(F)
        d["target"][backend] = dict(u=float(np.median(F[:, 0])), v=float(np.median(F[:, 1])), s=float(np.median(F[:, 2])),
                                    std=[float(x) for x in F.std(0)], n=len(F))
        t = d["target"][backend]
        print(f"목표({backend}): 중심 ({t['u']:.0f}, {t['v']:.0f}) 크기 {t['s']:.0f} px, 흩어짐 ±({t['std'][0]:.0f}, {t['std'][1]:.0f}, {t['std'][2]:.0f}), 집기 {len(F)}/{len(ev)}회")
    save_servo(d)


class WristServo:
    """run.Mover 와 함께 쓴다. descend(): 큐브가 목표 자리·크기가 될 때까지 고쳐 가며 내려감."""

    def __init__(self, cfg, cam, det: WristDetector | None = None):
        self.c = (cfg.get("servo") or {})
        self.cam = cam
        self.det = det or WristDetector(backend=self.c.get("detector", "auto"))
        d = load_servo()
        t = (d.get("target") or {}).get(self.det.name)
        if not t:
            raise RuntimeError(f"추종 목표 없음({self.det.name}): python wrist_servo.py --fit-target <repo_id>")
        self.t = np.array([t["u"], t["v"], t["s"]])
        cal = (d.get("calib") or {}).get(self.det.name)
        if not cal:
            raise RuntimeError(f"추종 보정값 없음({self.det.name}): python wrist_servo.py --calib")
        self.J0 = np.array(cal["J"], float)                  # px per mm (목표 크기 기준), 열 = 툴 x, y
        self.J = self.J0.copy()
        self.Jinv = np.linalg.inv(self.J)
        self.D = float(cal["D"])                             # 잡는 순간 카메라~큐브 거리에 해당하는 값 (mm)
        self.log = []

    def see(self, settle=0.15):
        import time
        time.sleep(settle)
        img = self.cam.read(flush=4)
        dets = self.det.detect(img)
        if not dets:
            return None, img
        # 집게 사이에 올 큐브 = 목표 자리에 가장 가까운 것 (크기가 너무 작은 먼 큐브는 제외)
        cand = [k for k in dets if k["s"] > 0.25 * self.t[2]] or dets
        b = min(cand, key=lambda k: np.hypot(k["u"] - self.t[0], k["v"] - self.t[1]) * self.t[2] / k["s"])
        return b, img

    def error(self, b):
        """(툴 좌표계 xy 보정 mm, 남은 하강 mm, 정규화 화면 오차 px)"""
        k = self.t[2] / b["s"]                               # 1 보다 크면 아직 멀다
        e = np.array([b["u"] - self.t[0], b["v"] - self.t[1]]) * k
        return -(self.Jinv @ e), self.D * (k - 1.0), float(np.linalg.norm(e)), e

    def learn(self, step_mm, de):
        """방금 step_mm(툴 xy) 만큼 움직였더니 화면 오차가 de 만큼 변했다 -> J 를 그쪽으로 조금 고침 (Broyden).
        보정 때 관절 유격으로 J 가 부정확해도 추종 중에 맞춰진다."""
        n2 = float(step_mm @ step_mm)
        if n2 < 2.0 ** 2:                                    # 2mm 미만 이동은 유격·잡음이 더 큼
            return
        J = self.J + 0.5 * np.outer(de - self.J @ step_mm, step_mm) / n2
        if abs(np.linalg.det(J)) > 0.15 * abs(np.linalg.det(self.J0)):
            self.J, self.Jinv = J, np.linalg.inv(J)

    def descend(self, mv, z_min, stop_above=0.0, max_iter=10, verbose=True):
        """mv.q 에서 시작. 성공하면 True (잡을 자리에 옴). 큐브를 못 보면 False (움직이지 않고 반환).
        stop_above(m): 그만큼 위에서 멈춤 (--hover 용)."""
        gain, tol_px = self.c.get("gain", 0.7), self.c.get("tol_px", 18)
        max_xy, max_step_z = self.c.get("max_step_xy_mm", 12.0), self.c.get("max_step_z_mm", 15.0)
        max_total = self.c.get("max_total_xy_mm", 45.0)
        p_start = mv.tool(mv.q)
        self.J, self.Jinv = self.J0.copy(), np.linalg.inv(self.J0)      # 큐브마다 보정값에서 다시 시작
        prev_e, prev_step = None, None
        for it in range(max_iter):
            b, img = self.see()
            if b is None:
                if verbose:
                    print(f"    [추종 {it}] 손목 화면에 큐브 없음")
                return False
            dxy, dz, epx, e = self.error(b)
            if prev_e is not None:
                self.learn(prev_step, e - prev_e)
                dxy = -(self.Jinv @ e)
            rem = dz - stop_above * 1000
            self.log.append(dict(it=it, u=b["u"], v=b["v"], s=b["s"], dxy=dxy.tolist(), dz=dz, epx=epx, src=b["src"]))
            if verbose:
                print(f"    [추종 {it}] 큐브 ({b['u']:.0f},{b['v']:.0f}) 크기 {b['s']:.0f} | 화면 오차 {epx:.0f}px -> 보정 x{dxy[0]:+.1f} y{dxy[1]:+.1f} mm, 남은 하강 {rem:.0f} mm ({b['src']})")
            if epx < tol_px and rem < 3.0:
                return True
            step = gain * dxy
            n = np.linalg.norm(step)
            if n > max_xy:
                step *= max_xy / n
            sz = 0.0 if epx > 3 * tol_px else float(np.clip(gain * rem, -5.0, max_step_z))    # 많이 어긋났으면 먼저 옆으로
            T = mv.kin.fk(mv.q)
            p = T[:3, 3] + T[:3, :3] @ (np.array([step[0], step[1], sz]) / 1000.0)
            p[2] = max(p[2], z_min)
            if np.linalg.norm((p - p_start)[:2]) * 1000 > max_total:
                if verbose:
                    print(f"    [추종] 처음 위치에서 {max_total:.0f}mm 넘게 벗어남 -> 중단")
                return False
            path = mv.line(mv.q, p, step=0.01)
            mv.check(mv.q, path, False, "추종 이동")
            mv.follow(path, tol=mv.m["tol_fine"], timeout=0.8)
            prev_e, prev_step = e, step[:2].copy()
        b, _ = self.see()
        return b is not None and self.error(b)[2] < 2 * tol_px


# ---------------------------------------------------------------- 보정 (실제 로봇을 조금씩 움직여 J, D 측정)
def calibrate(color=None, slow=True):
    import time

    import yaml

    import run
    from camera import Camera
    from detect import load_colors
    from kinematics import SO101Kinematics
    from robot_io import Robot
    from walls import Walls
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    sc = cfg.get("servo") or {}
    kin, walls, m = SO101Kinematics.from_config(cfg), Walls.from_config(cfg), cfg["motion"]
    H, ccfg = np.load(HERE / "H.npy"), load_colors()
    det = WristDetector(backend=sc.get("detector", "auto"))
    tgt = (load_servo().get("target") or {}).get(det.name)
    if not tgt:
        raise SystemExit(f"먼저: python wrist_servo.py --fit-target <repo_id>  (목표 없음: {det.name})")
    cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"])
    wcam = Camera(cfg["camera"].get("wrist_index", "/dev/cam_wrist"), 640, 480)
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
    robot.set_motion_params(acceleration=m.get("acceleration"), velocity=m.get("velocity"))
    robot.torque(True)
    mv = run.Mover(robot, kin, cfg, walls, slow=slow)
    ok = False

    def measure(n=3):
        time.sleep(0.35)
        F = []
        for _ in range(n):
            d = det.detect(wcam.read(flush=4))
            if d:
                b = min(d, key=lambda k: np.hypot(k["u"] - tgt["u"], k["v"] - tgt["v"]) * tgt["s"] / k["s"])
                F.append([b["u"], b["v"], b["s"]])
        return np.median(np.array(F), axis=0) if F else None

    def move_tool(d_mm):
        T = kin.fk(mv.q)
        p = T[:3, 3] + T[:3, :3] @ (np.asarray(d_mm, float) / 1000.0)
        path = mv.line(mv.q, p, step=0.005)
        mv.check(mv.q, path, False, "보정 이동")
        mv.follow(path, tol=m["tol_fine"], timeout=1.0)

    try:
        mv.goto_motor(cfg["home_pose"])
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
        f0 = measure()
        if f0 is None:
            raise SystemExit("손목 화면에서 큐브를 못 찾음 (위 카메라 좌표가 너무 어긋났거나 검출 실패)")
        print(f"  시작: 큐브 ({f0[0]:.0f},{f0[1]:.0f}) 크기 {f0[2]:.0f}  (목표 ({tgt['u']:.0f},{tgt['v']:.0f}) 크기 {tgt['s']:.0f})")
        cols, raw = [], {}
        for name, d in (("x", [8, 0, 0]), ("y", [0, 8, 0])):
            move_tool(d)
            f1 = measure()
            move_tool([-v for v in d])
            f2 = measure()
            if f1 is None or f2 is None:
                raise SystemExit(f"{name} 방향 이동 중 큐브를 놓침")
            base = (f0 + f2) / 2                                       # 갔다 온 뒤 값과 평균 (백래시 완화)
            k = tgt["s"] / ((f1[2] + base[2]) / 2)
            cols.append((f1[:2] - base[:2]) * k / 8.0)
            raw[name] = dict(f1=f1.tolist(), back=f2.tolist())
            print(f"  툴 {name} +8mm: 화면 ({f1[0] - base[0]:+.0f}, {f1[1] - base[1]:+.0f}) px, 돌아온 뒤 차이 ({f2[0] - f0[0]:+.0f}, {f2[1] - f0[1]:+.0f}) px")
            f0 = f2
        move_tool([0, 0, 12])
        f1 = measure()
        move_tool([0, 0, -12])
        if f1 is None:
            raise SystemExit("내려가는 중 큐브를 놓침")
        D = 12.0 / (tgt["s"] / f0[2] - tgt["s"] / f1[2])
        J = np.array(cols).T                                           # px per mm, 열 = 툴 x, y
        print(f"  접근 방향 +12mm: 크기 {f0[2]:.0f} -> {f1[2]:.0f}")
        print(f"J (px/mm) =\n{np.round(J, 2)}\nD = {D:.0f} mm, det(J) = {np.linalg.det(J):.1f}")
        if abs(np.linalg.det(J)) < 4 or not 20 < D < 400:
            raise SystemExit("측정값이 이상함 (J 가 거의 특이하거나 D 가 범위 밖) -> 저장 안 함")
        d = load_servo()
        d.setdefault("calib", {})[det.name] = dict(J=J.tolist(), D=float(D), raw=raw, time=time.strftime("%Y-%m-%d %H:%M"))
        save_servo(d)
        print(f"저장: {SERVO_PATH.relative_to(HERE)}")
        mv.follow(mv.line(mv.q, (x, y, m["z_carry"]), step=0.01))
        mv.goto_motor(cfg["home_pose"])
        if cfg.get("rest_pose"):
            mv.goto_motor(cfg["rest_pose"])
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


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-target", metavar="REPO_ID", help="텔레옵 에피소드에서 추종 목표(잡는 순간 화면 위치) 추정")
    ap.add_argument("--calib", action="store_true", help="실제 로봇을 조금씩 움직여 화면-집게 관계 측정")
    ap.add_argument("--color", help="--calib 에 쓸 큐브 색 (기본: 가장 가까운 안전한 큐브)")
    ap.add_argument("--fast", action="store_true", help="--calib 를 보통 속도로")
    a = ap.parse_args()
    if a.fit_target:
        fit_target(a.fit_target)
    if a.calib:
        calibrate(a.color, slow=not a.fast)
    if not a.fit_target and not a.calib:
        print(__doc__)
        print(json.dumps(load_servo(), indent=1)[:1200])
