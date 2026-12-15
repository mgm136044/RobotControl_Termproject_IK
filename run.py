"""큐브 5개 옮기기 메인.

  python run.py                     # 본 실행 (5개)
  python run.py --one red           # 큐브 1개만 (정확도 테스트)
  python run.py --hover             # 집지 않고 각 큐브 1cm 위에 멈춰서 위치 확인
  python run.py --plan-only [--image a.jpg]   # 로봇 없이 검출 + IK + 벽 충돌 검사만
  python run.py --rest              # 지금 자세에서 천천히 수직 상승 -> home -> 휴식 자세 -> 토크 OFF
  옵션: --slow (속도 1/3)  --stop-on-fail (집기 실패나 건너뛴 큐브가 생기면 바로 마무리)

안전 동작
- 모든 이동은 관절 경로를 50Hz 로 잘게 나눠 보낸다(사다리꼴 속도, 관절이 함께 움직임).
  명령과 실제 관절 차이가 track_abort_deg 를 0.25초 넘게 벗어나면 충돌로 보고 그 자리에 멈춘다.
- 충돌 정지·Ctrl+C·오류 때는 토크를 켠 채 종료한다(팔이 떨어지지 않음). 주변을 정리하고 --rest 로 내린다.
- 움직이기 전에 큐브 하나의 집기·놓기 경로 전체를 바구니 벽과 충돌 검사(walls.py)하고, 위험하면 건너뛴다.
- 집은 뒤에는 나르는 높이까지 수직으로 다 올라간 뒤에만 옆으로 이동한다.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from detect import (COLOR_ORDER, detect, detect_pixels, draw, draw_instances, instances_to_legacy,
                    instances_to_robot, load_colors)
from detector import Detector
import site_paths
from kinematics import ARM_JOINTS, SO101Kinematics
from walls import Walls

HERE = Path(__file__).resolve().parent
DT = 0.02                 # 스트리밍 주기 기본값 (50Hz). motion.rate_hz 가 있으면 Mover.dt 가 그 값을 씀
ABORT_HOLD_S = 0.25       # 추종 오차가 이 시간 넘게 크면 충돌로 판정
SETTLE_GRACE_S = 0.6      # 경로가 끝난 뒤 이 시간이 지나도 settle_abort_deg 넘게 벌어져 있으면 막힘


class ReachError(Exception):
    """닿지 않거나 벽 충돌 위험 -> 그 큐브를 건너뜀 (로봇은 안 움직였음)."""


class Abort(Exception):
    """움직이는 중 충돌·막힘 감지 -> 그 자리에 정지."""


# ---------------------------------------------------------------- 이동
class Mover:
    def __init__(self, robot, kin: SO101Kinematics, cfg, walls: Walls | None = None, slow=False):
        self.robot, self.kin, self.cfg, self.walls = robot, kin, cfg, walls
        self.m = m = cfg["motion"]
        self.max_tilt = cfg["kinematics"].get("max_tilt_deg", 45)            # 집기/놓기 근처
        self.max_tilt_air = cfg["kinematics"].get("max_tilt_transit_deg", 70)  # 공중 이동
        scale = 1 / 3 if slow else 1.0
        self.vmax = m.get("vmax_deg_s", 90) * scale
        self.amax = m.get("amax_deg_s2", 360) * scale
        # 움직이는 중 허용 차이 = 기본 + 계수 x 명령 속도 (12/08 텔레옵: 빠를 때 중앙값 13도, 멈췄을 때 99% 4도)
        self.track_abort = m.get("track_abort_deg", 8)
        self.track_gain = m.get("track_abort_gain", 0.2)
        self.dt = 1.0 / float(m.get("rate_hz", 1.0 / DT))    # [12/15 실험] 명령 보내는 주기
        self.ema_tau = float(m.get("ema_tau_s", 0.0))        # [12/15 실험] 보내는 명령을 지수이동평균으로 다듬는 시간 상수(초). 0 = 끔
        self.settle_abort = m.get("settle_abort_deg", 10)
        self.max_track = 0.0
        self.max_speed = 0.0                               # 실제로 잰 관절 최고 속도 (deg/s, 0.1초 평균). 속도 상한을 정할 근거
        self.max_ratio = 0.0                               # 추종 오차 / 정지 기준 의 최대 (1 에 가까우면 정지 직전)
        self.min_cross = None      # 벽 선 3cm 안을 지날 때 집게 끝의 최저 높이 (실제 관절값으로 계산, m)
        self.cross_lag = 0.0       # 그때의 명령-실제 관절 차이 최대 (도)
        # 처짐 보정: 모터 P 게인이 낮아 중력으로 2~4도 못 미친 채 멈춘다(12/09 실측). 정밀 정지 때 모자란 만큼 명령에 더한다
        self.bias = np.zeros(len(ARM_JOINTS))
        self.bias_gain = m.get("sag_gain", 0.35)
        self.bias_max = m.get("sag_max_deg", 6.0)
        self.sag_still = m.get("sag_still_deg", 0.3)   # 20ms 사이 이만큼도 안 움직이면 '멈췄는데 모자람'으로 보고 처짐 보정을 더함
        self.late_n, self.late_max = 0, 0.0            # 50Hz 경로 보내기가 10ms 넘게 늦은 횟수·최대 지연 (영상 저장 등 다른 일이 끼어드는지 확인용)
        self.q = kin.motor_to_q(robot.read()) if robot else kin.motor_to_q(cfg["home_pose"])

    # ---- 계획 (로봇 안 움직임)
    def wall_normal(self, x, y):
        """벽 가까운 큐브면 그 벽의 안쪽 법선 (집게 방향 선택용). 설정/바구니 구석이 없으면 None."""
        k = self.cfg.get("kinematics", {})
        g = self.cfg.get("geometry") or {}
        floor = g.get("basket_corners_xy") or []
        if k.get("wall_aware_roll") and len(floor) < 3 and self.walls is not None and g.get("wall_roll_from_rim"):
            rim = np.asarray(self.walls.rim, float)        # 바닥 구석을 안 잰 곳(연구실): 화면에서 찾은 테두리를 안쪽으로 들여서 씀
            ctr = rim.mean(0)
            floor = (rim + (ctr - rim) / np.linalg.norm(ctr - rim, axis=1, keepdims=True) * float(g.get("wall_roll_inset", 0.025)) * math.sqrt(2)).tolist()
        if not k.get("wall_aware_roll") or len(floor) < 3:
            return None
        return self.kin.nearest_wall_normal(x, y, floor, k.get("wall_near_m", 0.04))

    def ik(self, x, y, z, yaw=None, seed=None, wall_normal=None):
        fine = z <= self.m["z_approach"] + 1e-3
        r = self.kin.ik_down(x, y, z, yaw, q_seed=self.q if seed is None else seed,
                             max_tilt_deg=self.max_tilt if fine else self.max_tilt_air, wall_normal=wall_normal)
        if not r.ok:
            raise ReachError(r.msg)
        return r.q

    def tool(self, q):
        return self.kin.fk(q)[:3, 3]

    def line(self, q0, p1, yaw_end=None, step=0.01, wall_normal=None, roll_turn=0, roll_abs=None):
        """q0 의 툴 위치에서 p1 까지 직선 위 IK 점들. 손목 roll 은 시작값에서 yaw_end 로 고르게 바꾼다.
        yaw_end 가 없으면 roll 을 그대로 유지한다 (수직 하강·상승 중 손목이 뒤집히지 않음)."""
        p0, p1 = self.tool(q0), np.asarray(p1, float)
        n = max(int(math.ceil(np.linalg.norm(p1 - p0) / step)), 1)
        r0 = float(q0[4])
        r1 = float(self.ik(*p1, yaw=yaw_end, seed=q0, wall_normal=wall_normal)[4]) if yaw_end is not None else r0
        if roll_abs is not None:                       # 손목 각도를 직접 지정 (먼 큐브: 집게를 지면과 수평으로)
            r1 = float(roll_abs)
        if roll_turn:                                  # 큐브는 90도 대칭 -> 손목을 90도 단위로 더 돌린 자세 (카메라가 벽을 피하게)
            r1 += roll_turn * math.pi / 2
            if not self.kin.lower[4] <= r1 <= self.kin.upper[4]:
                raise ReachError(f"손목 회전 한계 (roll {math.degrees(r1):.0f}도)")
        qs, seed = [], np.array(q0, float)
        for i in range(1, n + 1):
            seed = seed.copy()
            seed[4] = r0 + (r1 - r0) * i / n
            seed = self.ik(*(p0 + (p1 - p0) * i / n), yaw=None, seed=seed)
            qs.append(seed)
        return qs

    def check(self, q0, qs, holding, what, transit=False, clear_xy=None):
        """transit=True (벽을 넘어 다니는 이동): 빠르게 움직이며 처지므로 벽 위 높이·수평 여유를 더 크게 본다.
        clear_xy: 수평 여유를 이 값으로 (추종의 작은 걸음용, geometry.servo_clear_xy)."""
        if self.walls is None:
            return
        w = self.walls
        keep = (w.clear_xy, w.clear_z)
        if clear_xy is not None:
            w.clear_xy = float(clear_xy)
        if transit:
            g = self.cfg.get("geometry") or {}
            w.clear_xy, w.clear_z = max(w.clear_xy, g.get("transit_clear_xy", 0.02)), max(w.clear_z, g.get("transit_clear_z", 0.025))
        try:
            hit = w.check_path(self.kin, q0, qs, holding)
        finally:
            w.clear_xy, w.clear_z = keep
        if hit:
            p, d = hit[1]["xyz"], hit[1]["dist"]
            raise ReachError(f"벽 충돌 위험({what}): 팔 점 ({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})이 벽에서 {d * 100:.1f}cm")

    # ---- 실행
    def _arm(self, motor):
        return np.array([motor[j] for j in ARM_JOINTS], float)

    def halt(self):
        """지금 위치를 목표로 써서 그 자리에 멈춤."""
        try:
            now = self.robot.read()
            self.robot.write({j: now[j] for j in ARM_JOINTS})
        except Exception as e:  # noqa: BLE001
            print("[halt]", e)

    @property
    def q_plan(self):
        """다음 계획을 시작할 자세: 아직 안 한 '놓은 뒤 올라가기'(pending)가 있으면 그 끝."""
        return np.asarray(self.pending[-1], float) if getattr(self, "pending", None) else self.q

    def follow(self, qs, grip=None, tol=None, timeout=None):
        """관절 경로(qs, rad)를 사다리꼴 속도로 스트리밍 (기본 50Hz, motion.rate_hz). 추종 오차가 크게 지속되면 정지 후 Abort.
        미뤄 둔 경로(pending: 놓은 뒤 올라가기)가 있으면 앞에 붙여 멈추지 않고 한 번에 간다."""
        if getattr(self, "pending", None):
            qs = list(self.pending) + list(qs)
            self.pending = None
        robot, kin = self.robot, self.kin
        P = [self._arm(robot.read())] + [np.array(list(kin.q_to_motor(q).values())) for q in qs]
        seg = np.array([np.abs(P[i + 1] - P[i]).max() for i in range(len(P) - 1)])
        S = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(S[-1])
        if grip is not None:
            robot.write({"gripper": grip})
        vmax, amax = self.vmax, self.amax
        ta = vmax / amax
        if L <= vmax * ta:                       # 최고 속도에 못 미치는 짧은 이동
            ta = math.sqrt(L / amax)
            vpk, T = amax * ta, 2 * ta
        else:
            vpk, T = vmax, L / vmax + ta

        def s_at(t):
            if t < ta:
                return 0.5 * amax * t * t
            if t > T - ta:
                return L - 0.5 * amax * (T - t) ** 2
            return 0.5 * amax * ta * ta + vpk * (t - ta)

        def v_at(t):
            return amax * t if t < ta else amax * max(T - t, 0.0) if t > T - ta else vpk

        def q_at(s):
            i = int(min(max(np.searchsorted(S, s, side="right") - 1, 0), len(seg) - 1))
            f = 0.0 if seg[i] == 0 else min(max((s - S[i]) / seg[i], 0.0), 1.0)
            return P[i] + (P[i + 1] - P[i]) * f

        t0 = time.perf_counter()
        k, bad_since = 0, None
        hist = []                                          # (시각, 실제 관절) 최근 0.1초
        DT = self.dt
        alpha = 1.0 - math.exp(-DT / self.ema_tau) if self.ema_tau > 0 else 1.0
        gs = P[0].copy()                                   # 다듬은 명령 (지수이동평균). 가속이 바뀌는 순간과 경로의 꺾인 점을 둥글게 만든다
        while True:
            t = time.perf_counter() - t0
            if t >= T:
                break
            gs = gs + alpha * (q_at(s_at(t)) - gs)         # 끝에서는 속도가 0 으로 줄어 명령이 목표에 거의 붙는다 (남는 차이 약 amax x tau^2)
            g = gs
            robot.write(dict(zip(ARM_JOINTS, map(float, g + self.bias))))
            now = self._arm(robot.read())
            err = float(np.abs(now - g).max())
            self.max_track = max(self.max_track, err)
            self.max_ratio = max(self.max_ratio, err / (self.track_abort + self.track_gain * self.vmax))   # 최고 속도일 때의 기준 대비
            hist.append((t, now))
            while hist[0][0] < t - 0.1:
                hist.pop(0)
            if t - hist[0][0] > 0.08:
                self.max_speed = max(self.max_speed, float(np.abs(now - hist[0][1]).max()) / (t - hist[0][0]))
            if self.walls is not None:                     # 벽을 넘는 순간의 실제 높이 기록 (충돌 원인 확인용)
                tip = kin.fk(kin.motor_to_q(dict(zip(ARM_JOINTS, now))))[:3, 3]
                if self.walls._dist_xy(tip[None, :])[0] < 0.03 and (self.min_cross is None or tip[2] < self.min_cross):
                    self.min_cross, self.cross_lag = float(tip[2]), err
            if err > self.track_abort + self.track_gain * v_at(t):
                bad_since = t if bad_since is None else bad_since
                if t - bad_since > ABORT_HOLD_S:
                    self.halt()
                    j = ARM_JOINTS[int(np.argmax(np.abs(now - g)))]
                    raise Abort(f"{j} 가 명령보다 {err:.0f}도 뒤처짐 -> 충돌/막힘으로 보고 정지")
            else:
                bad_since = None
            k += 1
            late = time.perf_counter() - (t0 + k * DT)
            if late > 0.010:
                self.late_n += 1
                self.late_max = max(self.late_max, late)
            time.sleep(max(0.0, -late))
        final = P[-1]
        robot.write(dict(zip(ARM_JOINTS, map(float, final + self.bias))))
        tol = tol or self.m["tol_transit"]
        precise = tol <= 2 * self.m["tol_fine"]            # 정밀 정지: 처짐 보정을 갱신
        t1 = time.perf_counter()
        prev = None
        ref = final if precise else final + self.bias     # 허공 이동은 '보낸 명령'에 도착했는지로 판정한다.
        while True:                                        #   (처짐 보정값이 상한 6도까지 차 있으면 명령이 목표와 6도 달라, 도착해 놓고도 3초를 다 기다렸음. 12/09 연구실)
            now = self._arm(robot.read())
            err = float(np.abs(now - ref).max())
            if err < tol:
                break
            if precise and prev is not None and float(np.abs(now - prev).max()) < self.sag_still:    # 멈췄는데 모자람 -> 더 민다
                self.bias = np.clip(self.bias + self.bias_gain * (final - now), -self.bias_max, self.bias_max)
                robot.write(dict(zip(ARM_JOINTS, map(float, final + self.bias))))
            prev = now
            waited = time.perf_counter() - t1
            if waited > SETTLE_GRACE_S and err > self.settle_abort:
                self.halt()
                j = ARM_JOINTS[int(np.argmax(np.abs(now - final)))]
                raise Abort(f"{j} 가 목표에 못 감 (오차 {err:.0f}도) -> 막힘으로 보고 정지")
            if waited > (timeout or self.m["move_timeout"]):
                print(f"[robot] 도달 대기 시간초과 (오차 {err:.1f}도) - 계속 진행")
                break
            time.sleep(self.dt)
        self.q = np.asarray(qs[-1], float)

    def goto_motor(self, motor: dict, grip=None, check=True):
        q = self.kin.motor_to_q(motor)
        if check:
            self.check(self.q_plan, [q], False, "자세 이동")
        self.follow([q], grip=motor.get("gripper") if grip is None else grip, timeout=self.m["move_timeout"] + 2)


# ---------------------------------------------------------------- 로그
def tee_console(path):
    """print 출력을 터미널과 파일에 함께 쓴다. 파일 쓰기가 실패해도 실행은 계속."""
    import sys
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "a", buffering=1)
    except OSError as e:
        print("[log] 출력 파일을 못 엶:", e)
        return

    class Tee:
        def __init__(self, a):
            self.a = a

        def write(self, x):
            try:
                f.write(x)
            except Exception:  # noqa: BLE001
                pass
            return self.a.write(x)

        def flush(self):
            self.a.flush()

        def __getattr__(self, k):
            return getattr(self.a, k)

    sys.stdout, sys.stderr = Tee(sys.stdout), Tee(sys.stderr)


class TrialLog:
    FIELDS = ["run_id", "time", "color", "x", "y", "yaw", "attempt", "success", "elapsed_s", "note"]

    def __init__(self, path):
        self.path = site_paths.P(path) if path in site_paths.SITE_FILES else HERE / path   # 실행 기록도 장소별
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        self.f = open(self.path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if new:
            self.w.writeheader()
        self.run_id = time.strftime("%m%d_%H%M%S")

    def log(self, **kw):
        kw.setdefault("time", time.strftime("%H:%M:%S"))
        self.w.writerow({"run_id": self.run_id, **kw})
        self.f.flush()


# ---------------------------------------------------------------- 계획 + 실행
def find_cubes(img, H, ccfg, det: Detector | None = None):
    """{color: (x, y, yaw)} 와 표시용 이미지. HSV 면 원래 detect(), YOLO/hybrid 면 색마다 1개로 변환."""
    if det is None or det.backend == "hsv":
        dets = detect(img, H, ccfg)
        return dets, lambda: draw(img, detect_pixels(img, ccfg), ccfg.get("roi"), dets)
    insts = instances_to_robot(H, det.detect_px(img, expect=len(COLOR_ORDER))[0])
    return instances_to_legacy(insts), lambda: draw_instances(img, insts, ccfg)


def shoot(cam, H, ccfg, cfg, tag, img=None, det: Detector | None = None):
    img = cam.read() if img is None else img
    dets, vis = find_cubes(img, H, ccfg, det)
    frame = vis()
    if cfg["logging"].get("save_images"):
        d = HERE / "logs" / "img"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{tag}.jpg"), frame)
    try:
        import live
        live.get().top(frame)
        live.get().status(status="top camera shot", line="top: " + ", ".join(f"{c}({v[0]:.2f},{v[1]:.2f})" for c, v in dets.items()))
    except Exception:  # noqa: BLE001
        pass
    return dets


def rim_ok(r, g):
    """찾은 테두리가 그럴듯한지 (geometry.rim_max_angle_deg, rim_expect_xy 가 있을 때만 검사)."""
    if r is None:
        return False
    rim = np.asarray(r["rim_xy"], float)
    ang = abs(math.degrees(math.atan2(*(rim[1] - rim[0])[::-1])))
    ang = min(ang, 180 - ang)
    if g.get("rim_max_angle_deg") is not None and ang > g["rim_max_angle_deg"]:
        print(f"[주의] 바구니 테두리가 {ang:.0f}도 돌아가 보임 -> 이 화면은 버림")
        return False
    if g.get("rim_expect_xy"):                             # 바구니를 늘 같은 자리에 두는 곳(연구실): 그 자리에서 크게 벗어나면 잘못 찾은 것
        off = float(np.linalg.norm(rim - np.asarray(g["rim_expect_xy"], float), axis=1).max())
        if off > g.get("rim_expect_tol", 0.03):
            print(f"[주의] 찾은 바구니 테두리가 평소 자리에서 {off * 100:.1f}cm 벗어남 -> 이 화면은 버림")
            return False
    return True


def find_basket(img, H, cfg, ccfg, walls, cam=None):
    """위 카메라 화면에서 바구니 테두리를 찾아 (벽, 인식 영역)을 갱신. 못 찾으면 받은 것을 그대로 돌려줌.
    cam 을 주면 이상한 결과(rim_ok 실패)일 때 새 화면으로 다시 찾는다 (모두 geometry.rim_tries 장, 기본 4)."""
    g = cfg.get("geometry") or {}
    if not g.get("rim_from_camera"):
        return walls, ccfg
    try:
        import basket_vision as bv
        bv.WHITE_DESK = bool(g.get("rim_white_desk"))
        for k in range(int(g.get("rim_tries", 4)) if cam is not None else 1):
            if k:
                time.sleep(0.15)
                img = cam.read()
            size = tuple(g.get("basket_size", (0.435, 0.29)))
            r = bv.detect_rim(img, H, size, inset=0.0, mag=g.get("rim_mag"))
            lo, hi = g.get("rim_mag_range") or (0, 9)
            if r is not None and r["mag_measured"] and not lo <= r["mag"] <= hi and g.get("rim_mag"):
                print(f"[주의] 잰 테두리 배율 {r['mag']:.3f} 가 범위 밖 -> 저장값 {g['rim_mag']} 로 계산")    # 12/09 밤: 같은 장면에서 1.02~1.03 과 1.10~1.12 를 오감
                r = bv.detect_rim(img, H, size, inset=0.0, mag=g["rim_mag"], measure=False)
            if rim_ok(r, g):
                break
            r = None
        if r is None:
            print("[주의] 화면에서 바구니 테두리를 못 찾음 -> 저장된 벽 위치 사용")
            return walls, ccfg
        w = Walls(r["rim_xy"], g.get("rim_top_z", 0.093), g.get("wall_clear_xy", 0.01), g.get("wall_clear_z", 0.0), True)
        rim = np.float64(r["rim_xy"])
        nad = np.float64(r["nadir"])
        top_px = cv2.perspectiveTransform((nad + (rim - nad) * r["mag"]).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        ccfg = dict(ccfg, roi=top_px.round().astype(int).tolist(), floor_roi=bv.floor_roi_px(rim, H, taper=0.012))
        print("바구니 테두리(화면에서 찾음): " + " ".join(f"({p[0]:.3f},{p[1]:.3f})" for p in rim) +
              f"  배율 {r['mag']:.3f}{'' if r['mag_measured'] else '(저장값)'}")
        try:
            import live
            live.get().status(line="basket rim found", roi=ccfg["roi"], floor_roi=ccfg["floor_roi"])
        except Exception:  # noqa: BLE001
            pass
        return w, ccfg
    except Exception as e:  # noqa: BLE001
        print(f"[주의] 바구니 테두리 찾기 실패({e}) -> 저장된 벽 위치 사용")
        return walls, ccfg


def walls_away_dir(x, y, rim, near):
    """(x, y) 에서 near 안에 있는 모든 벽의 안쪽 법선을 (가까울수록 크게) 더한 방향. 구석 큐브는 두 벽을 함께 피한다.
    12/15: 왼쪽 벽 7.1cm·로봇 쪽 벽 7.5cm 인 구석의 초록에서 가장 가까운 벽만 보고 골라, 카메라가 로봇 쪽 벽을 향했다. 없으면 None"""
    P = np.asarray(rim, float)
    c = P.mean(0)
    P = P[np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))]
    out = np.zeros(2)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        d = b - a
        t = float(np.clip(np.dot([x, y] - a, d) / (d @ d), 0, 1))
        dist = float(np.linalg.norm(a + t * d - [x, y]))
        if dist <= near:
            nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            out += (nrm if np.dot(c - a, nrm) > 0 else -nrm) * (near - dist + 0.01)
    n = float(np.linalg.norm(out))
    return out / n if n > 1e-6 else None


def camera_up_turns(mv: Mover, q0, x, y, z, yaw, others=()):
    """손목 90도 회전 후보(큐브는 90도 대칭)를 '손목 카메라가 위를 향하는 순'으로 정렬.
    카메라가 달린 쪽(Walls.CAM_DIR)이 위로 가면 벽·바닥에서 가장 멀고, 12/08 텔레옵도 항상 그렇게 잡았다
    (추종 목표 화면도 그 방향에서 찍힌 것).
    수직으로 내려갈 때는 어느 쪽도 위가 아니므로 덜 돌리는 쪽을 먼저 쓰고, 벽 검사에 걸리면 다음 후보로 넘어간다."""
    try:
        q = np.array(mv.ik(x, y, z, yaw=yaw, seed=q0), float)
    except ReachError:
        return [0, 1, -1, 2, -2]
    cand = []
    g = mv.cfg.get("geometry") or {}
    away_n = None                                      # 벽 가까운 큐브: 손목 카메라가 벽 반대쪽(바구니 안쪽)을 향하는 방향을 먼저 (geometry.cam_away_from_wall)
    if g.get("cam_away_from_wall") and mv.walls is not None:
        rim = np.asarray(mv.walls.rim, float)
        away_n = walls_away_dir(x, y, rim, g.get("cam_away_near_m", 0.08))
    for k in (0, 1, -1, 2, -2):
        qk = q.copy()
        qk[4] += k * math.pi / 2
        if mv.kin.lower[4] <= qk[4] <= mv.kin.upper[4]:
            T = mv.kin.fk(qk)
            up = float(Walls.CAM_DIR[0] * T[2, 0] + Walls.CAM_DIR[1] * T[2, 1])   # 카메라 쪽의 위쪽 성분: 1 = 정확히 위
            if away_n is not None:                     # 카메라 쪽 수평 방향이 벽 안쪽 법선과 같은 쪽일수록 좋음 (1 = 벽 반대쪽)
                side = Walls.CAM_DIR[0] * T[:2, 0] + Walls.CAM_DIR[1] * T[:2, 1]
                up = float(side @ away_n) / max(float(np.linalg.norm(side)), 1e-6) + 0.5 * up
            jaw = T[:2, 0] / max(np.linalg.norm(T[:2, 0]), 1e-6)                  # 집게가 벌어지는 방향 (수평 성분)
            blocked = 0
            for ox, oy in others:                          # 집게 양쪽 자리에 옆 큐브가 있으면 밀게 됨
                d = np.array([ox - x, oy - y])
                along, perp = abs(float(d @ jaw)), abs(float(d[0] * jaw[1] - d[1] * jaw[0]))
                blocked += along < 0.05 and perp < 0.03
            cand.append((blocked, -round(up, 1), abs(k), k))
    return [c[-1] for c in sorted(cand)] or [0]


def flat_roll(mv: Mover, q0, x, y, z, yaw):
    """많이 기울여 집어야 하는 먼 큐브용 손목 각도: 집게가 벌어지는 방향(툴 x)이 지면과 수평, 카메라 쪽(툴 +y)이 위.
    기울기가 kinematics.flat_tilt_deg 보다 작으면 None (평소처럼 큐브 면에 맞춤)."""
    try:
        q = np.array(mv.ik(x, y, z, yaw=yaw, seed=q0), float)
    except ReachError:
        return None
    T = mv.kin.fk(q)
    tilt = math.degrees(math.acos(min(1.0, max(-1.0, -T[2, 2]))))
    if tilt < mv.cfg["kinematics"].get("flat_tilt_deg", 40):
        return None
    best = None
    for r in np.radians(np.arange(math.degrees(mv.kin.lower[4]), math.degrees(mv.kin.upper[4]), 2.0)):
        qr = q.copy()
        qr[4] = r
        up = float(mv.kin.fk(qr)[2, 1])
        if best is None or up > best[0] + 1e-6 or (abs(up - best[0]) < 1e-6 and abs(r - q[4]) < abs(best[1] - q[4])):
            best = (up, float(r))
    return best[1]


def lift_path(mv: Mover, q, holding, what="들어올리기"):
    """지금 자리에서 나르는 높이로 올라가는 길. 먼 큐브는 수직으로 다 못 올라가므로(팔 길이) 낮게, 또는 몸 쪽으로 당기며 올라간다."""
    p = mv.tool(q)
    zc = mv.m["z_carry"]
    first = None
    for target in ((p[0], p[1], zc), (p[0], p[1], zc - 0.025), (p[0] * 0.9, p[1] * 0.9, zc), (p[0] * 0.8, p[1] * 0.8, zc), (p[0], p[1], zc - 0.045)):
        try:
            path = mv.line(q, target, step=0.02)
            mv.check(q, path, holding, what)
            return path
        except ReachError as e:
            first = first or e
    raise first


def set_pick_clear(mv: Mover, x, y):
    """벽 가까운 큐브(geometry.near_wall_m 안)를 집을 때는 벽 수평 여유를 낮춘다 (geometry.near_wall_clear_xy).
    12/10 평가 배치: 로봇 쪽 벽에서 3.9cm 인 큐브에서 추종이 벽 쪽으로 4mm 밖에 못 움직여 포기했다.
    벽을 넘어 다니는 이동(transit)의 여유는 그대로다."""
    w = mv.walls
    g = mv.cfg.get("geometry") or {}
    if w is None or "near_wall_clear_xy" not in g:
        return
    base = float(g.get("wall_clear_xy", 0.01))
    d = float(w._dist_xy(np.array([[x, y, 0.0]]))[0])
    w.clear_xy = float(g["near_wall_clear_xy"]) if d < g.get("near_wall_m", 0.06) else base


def plan_pick(mv: Mover, q0, x, y, yaw, hover=False, others=()):
    """지금 자리에서 바로 큐브 위로. 낮은 곳(놓은 직후)에서 출발해 벽에 걸리면, 먼저 나르는 높이로 올라간 뒤 간다."""
    set_pick_clear(mv, x, y)
    try:
        return _plan_pick(mv, q0, x, y, yaw, hover, others)
    except ReachError as e:
        if mv.tool(q0)[2] > mv.m["z_carry"] - 0.02:
            raise
        try:
            pre = lift_path(mv, q0, False, "놓은 뒤 올라가기")
        except ReachError:
            raise e from None
        over, down, up = _plan_pick(mv, pre[-1], x, y, yaw, hover, others)
        return list(pre) + list(over), down, up


def joint_hop(mv: Mover, q0, path, holding, what):
    """벽을 넘는 이동을 관절 보간 한 번으로 (motion.joint_transit). 직선 경로는 구간마다 가장 많이 도는 관절이 바뀌어
    길어진다(Fable 검토: 92~134도 -> 70~96도). 끝 자세는 직선 경로와 같고, 중간에 집게 끝이 양 끝보다
    joint_transit_dip 넘게 내려가거나 벽 검사(넘는 이동 여유)에 걸리면 None -> 원래 직선 경로를 쓴다."""
    m = mv.m
    if not m.get("joint_transit") or not path:
        return None
    q0, q1 = np.asarray(q0, float), np.asarray(path[-1], float)
    zs = [float(mv.tool(q0 + (q1 - q0) * t)[2]) for t in np.linspace(0.0, 1.0, 21)]
    if min(zs) < min(zs[0], zs[-1]) - m.get("joint_transit_dip", 0.02):
        return None
    try:
        mv.check(q0, [q1], holding, what, transit=True)
    except ReachError:
        return None
    return [q1]


def _plan_pick(mv: Mover, q0, x, y, yaw, hover=False, others=()):
    """큐브 위(나르는 높이) -> 수직 하강 -> 수직 상승. 벽 검사까지 통과해야 반환 (실패 시 ReachError)."""
    m = mv.m
    zg = m["z_grasp"] + (0.01 if hover else 0.0)
    first = None
    flat = flat_roll(mv, q0, x, y, zg, yaw)
    options = ([("flat", flat)] if flat is not None else []) + [("turn", t) for t in camera_up_turns(mv, q0, x, y, zg, yaw, others)]
    k = getattr(mv, "turn_skip", 0) % len(options)       # 같은 큐브를 추종에서 포기한 뒤 다시 집을 때: 손목을 다른 방향부터 시도 (task.retry_turn)
    options = options[k:] + options[:k]
    for kind, val, zo in [(k, v, z) for z in (m["z_carry"], m["z_carry"] - 0.025, m["z_carry"] - 0.045) for k, v in options]:
        try:                                               # 먼 큐브는 나르는 높이까지 팔이 안 닿음 -> 조금 낮게 접근
            over = mv.line(q0, (x, y, zo), yaw_end=yaw, step=0.04, wall_normal=mv.wall_normal(x, y),
                           roll_turn=val if kind == "turn" else 0, roll_abs=val if kind == "flat" else None)
            down = mv.line(over[-1], (x, y, zg), step=0.02)
            hop = joint_hop(mv, q0, over, False, "큐브 위로")
            if hop is None:
                mv.check(q0, over, False, "큐브 위로", transit=True)
            else:
                over = hop
            mv.check(over[-1], down, False, "내려가기")
            up = lift_path(mv, down[-1], not hover)
            return over, down, up
        except ReachError as e:
            first = first or e
    raise first


def plan_place(mv: Mover, q0, slot):
    m = mv.m
    x, y = slot
    over = mv.line(q0, (x, y, m["z_carry"]), yaw_end=mv.cfg.get("place_yaw"), step=0.04)
    down = mv.line(over[-1], (x, y, m["z_release"]), step=0.02)
    up = mv.line(down[-1], (x, y, m["z_carry"]), step=0.02)     # 놓은 뒤 항상 나르는 높이까지 (낮게 돌아가다 벽에 부딪힘, 12/09)
    hop = joint_hop(mv, q0, over, True, "A4 로 나르기")
    if hop is None:
        mv.check(q0, over, True, "A4 로 나르기", transit=True)
    else:
        over = hop
    mv.check(over[-1], down, True, "놓으러 내려가기")
    mv.check(down[-1], up, False, "놓은 뒤 올라가기")
    return over, down, up


def pick(mv: Mover, plan, hover=False, servo=None, color=None, during_close=None):
    """servo(WristServo)가 있으면: 큐브 위 pre_height 까지만 계획대로 내려가고, 그 뒤는 손목 카메라로 보면서 맞춘다."""
    m = mv.m
    over, down, up = plan
    set_pick_clear(mv, *mv.tool(down[-1])[:2])            # 미리 계산한 다음 큐브 계획이 여유 값을 바꿨을 수 있음
    tm = mv.tm = {}
    t0 = time.perf_counter()
    blend = servo is not None and m.get("blend_descent")   # 큐브 위에서 멈추지 않고 바로 추종 시작 높이까지 이어서 내려감
    if blend and mv.walls is not None:                     # 모서리를 깎으며 내려가므로 벽에서 먼 큐브만 (Fable 검토: 벽 8cm 안은 멈춘 뒤 내려감)
        gxy = mv.tool(down[-1])
        blend = float(mv.walls._dist_xy(gxy[None, :])[0]) >= m.get("blend_descent_min_wall", 0.08)
    if not blend:
        mv.follow(over, grip=m["gripper_open"])
        tm["가기"] = time.perf_counter() - t0
        t0 = time.perf_counter()
    if servo is not None:
        from wrist_servo import learned_offset, log_offset
        goal = mv.tool(down[-1])
        sc = mv.cfg.get("servo") or {}
        pre = sc.get("pre_height", 0.05)
        z_min = sc.get("z_min", 0.012)
        off = learned_offset(goal[0], goal[1]) if sc.get("use_learned_offset", True) else np.zeros(3)
        start = np.array([goal[0] + off[0], goal[1] + off[1], max(goal[2] + off[2], z_min) + pre])    # 지난 추종들이 고친 만큼 미리 보정
        q_from = np.asarray(over[-1], float) if blend else mv.q
        try:
            path = mv.line(q_from, start, step=0.01)
            mv.check(q_from, path, False, "추종 시작 위치")
        except ReachError:
            path = mv.line(q_from, (goal[0], goal[1], m["z_grasp"] + pre), step=0.01)
        if blend:
            mv.follow(list(over) + list(path), grip=m["gripper_open"], tol=sc.get("step_tol_deg", 2.5), timeout=1.0)
            tm["가기"] = time.perf_counter() - t0
            t0 = time.perf_counter()
        else:
            mv.follow(path, tol=sc.get("step_tol_deg", 2.5), timeout=1.0)      # 팔이 멈춘 뒤에 첫 화면을 봄
        found = servo.descend(mv, z_min, color=color)
        st = getattr(servo, "tm", None)
        if st and st["n"]:
            print(f"    추종 {st['n']}걸음: 보기 {st['see']:.2f} | 계산 {st['plan']:.2f} | 이동 {st['move']:.2f} s")
        if found:
            log_offset(goal[0], goal[1], goal, mv.kin.fk_motor(mv.robot.read())[:3, 3], color)
        if not found:
            if hover or not (mv.cfg.get("servo") or {}).get("fallback_open_loop", False):
                try:
                    mv.follow(lift_path(mv, mv.q, False))
                except ReachError as e:
                    raise Abort(f"빠져나올 길이 없음: {e}") from e
                return False, -1.0                          # 못 맞췄으면 닫지 않고 올라감
            print("    추종 실패 -> 위 카메라 좌표로 그대로 내려감")
            mv.follow(mv.line(mv.q, goal, step=0.01), tol=m["tol_fine"])
        try:
            up = lift_path(mv, mv.q, not hover, "들어올리기(추종 후)")       # 고친 자리에서 위로
        except ReachError as e:
            print(f"    집은 뒤 올라갈 길이 없음 -> 닫지 않고 빠져나옴: {e}")
            try:
                mv.follow(lift_path(mv, mv.q, False))
            except ReachError as e2:
                raise Abort(f"빠져나올 길이 없음: {e2}") from e2
            return False, -1.0
    else:
        mv.follow(down, tol=m["tol_fine"])
    if hover:
        time.sleep(1.5)
        mv.follow(up)
        return True, 0.0
    sc_ = mv.cfg.get("servo") or {}
    if servo is not None and color and sc_.get("align_squeeze"):
        # 큐브가 집게에 대해 많이 돌아가 있으면 모서리를 물어 놓친다 (12/09 연구실: 놓친 6회 중 5회). 살짝 조였다 풀면 큐브가 집게에 맞춰 돈다.
        try:
            from wrist_servo import cube_angle
            a0 = cube_angle(servo.cam.read(), color)
            if a0 is not None and abs(a0) > sc_.get("align_angle_deg", 15.0):
                mv.robot.gripper(sc_.get("align_grip", 12.5), wait=sc_.get("align_wait", 0.30))
                mv.robot.gripper(m["gripper_open"], wait=0.20)
                again = servo.descend(mv, sc_.get("z_min", 0.012), color=color, max_iter=6, verbose=False)
                a1 = cube_angle(servo.cam.read(), color)
                print(f"    큐브가 집게에 {a0:+.0f}도 돌아가 있음 -> 살짝 조였다 풀어 맞춤 -> " +
                      ("화면에서 놓침" if a1 is None else f"{a1:+.0f}도") + ("" if again else " (다시 맞추기 실패)"))
                if not again:
                    mv.follow(lift_path(mv, mv.q, False))
                    return False, -1.0
                up = lift_path(mv, mv.q, True, "들어올리기(맞춘 뒤)")
        except ReachError as e:
            print(f"    맞춘 뒤 올라갈 길 계산 실패 -> 처음 계획대로: {e}")
    tm["맞추기"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    shots = []
    overlap = m.get("overlap_close")                       # 닫히기를 기다리는 동안 다음 계획을 계산 (팔이 서 있는 시간에 계산하지 않게)
    if servo is not None:                                  # 닫기 직전·직후 손목 화면 저장 (빈손으로 닫힌 원인 확인용)
        shots.append(servo.cam.peek() if overlap else servo.cam.read())
    if overlap:
        t_c = time.perf_counter()
        mv.robot.gripper(m["gripper_close"])
        if during_close is not None:
            try:
                during_close(up[-1])
            except Exception as e:  # noqa: BLE001
                print(f"    [미리 계획 실패: {e}]")
        time.sleep(max(0.0, m["gripper_close_wait"] - (time.perf_counter() - t_c)))
        g = mv.robot.read()["gripper"]
    else:
        g = mv.robot.gripper(m["gripper_close"], wait=m["gripper_close_wait"])
    if servo is not None:
        try:
            shots.append(servo.cam.peek() if overlap else servo.cam.read())
            Tz = mv.kin.fk_motor(mv.robot.read())
            d = HERE / "logs" / "img"
            d.mkdir(parents=True, exist_ok=True)
            vis = np.hstack(shots)
            cv2.putText(vis, f"{color} grip {g:.1f} tool z {Tz[2, 3] * 1000:.0f}mm tilt {np.degrees(np.arccos(np.clip(-Tz[2, 2], -1, 1))):.0f}", (8, 24), 0, 0.7, (0, 255, 255), 2)
            cv2.imwrite(str(d / f"grasp_{time.strftime('%H%M%S')}_{color}_{'ok' if g > m['grasp_min'] else 'empty'}.jpg"), vis)
            print(f"    닫음: 그리퍼 {g:.1f}, 툴 높이 {Tz[2, 3] * 1000:.0f}mm")
        except Exception:  # noqa: BLE001
            pass
    ok = g > m["grasp_min"]
    mv.follow(up, grip=m["gripper_close"], tol=2 * m["tol_fine"])     # 나르는 높이까지 다 올라간 뒤에만 옆으로
    tm["닫고 올리기"] = time.perf_counter() - t0
    if ok:   # 들어올린 뒤 다시 확인 (미끄러짐)
        g2 = mv.robot.read()["gripper"]
        ok = g2 > m["grasp_min"]
        g = min(g, g2)
    return ok, g


def place(mv: Mover, slot, plan=None):
    m = mv.m
    try:
        if plan is not None and plan_start_ok(mv, plan):
            over, down, up = plan                          # 닫는 동안 미리 계산한 것 (출발 자세가 같을 때만)
        else:
            over, down, up = plan_place(mv, mv.q, slot)    # 실제 위치에서 다시 계획
    except ReachError as e:
        # 먼 큐브는 낮게 들려 있어 A4 로 바로 가면 벽에 걸림 -> 바구니 안쪽 위(나르는 높이)를 거쳐서 감
        plan, via = None, None
        w = mv.walls
        ctr = np.mean(w.rim, axis=0) if w is not None else np.array([0.25, 0.25])
        p = mv.tool(mv.q)
        for f in (0.5, 0.75, 0.3):
            wp = (p[0] + (ctr[0] - p[0]) * f, p[1] + (ctr[1] - p[1]) * f, m["z_carry"])
            try:
                via = mv.line(mv.q, wp, step=0.02)
                mv.check(mv.q, via, True, "바구니 안쪽으로 올라가기")
                plan = plan_place(mv, via[-1], slot)
                break
            except ReachError:
                plan = None
        if plan is None:
            raise Abort(f"큐브를 든 채 놓기 경로가 막힘: {e}") from e
        mv.follow(via)
        over, down, up = plan
    if m.get("blend_place"):                               # 종이 위에서 멈추지 않고 이어서 내려감 (종이 쪽은 벽이 없음)
        mv.follow(list(over) + list(down), tol=m.get("tol_release", 3.0), timeout=0.5)
    else:
        mv.follow(over)
        mv.follow(down, tol=m.get("tol_release", 3.0), timeout=0.5)      # 종이 가까이 내린 뒤 놓음 (높이서 놓으면 튕겨 나감)
    mv.robot.gripper(m["gripper_open"], wait=m["gripper_open_wait"])
    if m.get("blend_next"):
        mv.pending = list(up)                              # 올라가기는 다음 이동 앞에 붙여서 한 번에 (다음 큐브로 멈추지 않고 이어 감)
    else:
        mv.follow(up)


def plan_start_ok(mv: Mover, plan, tol=1e-6):
    """미리 계산한 놓기 경로가 지금 자세(mv.q)에서 출발하는 것인지."""
    return getattr(plan, "q0", None) is not None and np.allclose(plan.q0, mv.q, atol=tol)


class Planned(tuple):
    """(over, down, up) + 출발 자세 q0."""
    def __new__(cls, parts, q0):
        o = super().__new__(cls, parts)
        o.q0 = np.asarray(q0, float)
        return o


def order_nearest(dets, start_xy):
    """현재 위치에서 가까운 순(탐욕)."""
    left, cur, out = dict(dets), start_xy, []
    while left:
        c = min(left, key=lambda k: math.hypot(left[k][0] - cur[0], left[k][1] - cur[1]))
        out.append(c)
        cur = left.pop(c)[:2]
    return out


def plan_only(cfg, kin, walls, H, ccfg, image, hover, det=None):
    if image:
        img = cv2.imread(image)
    else:
        from camera import Camera
        cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"])
        img = cam.read()
        cam.release()
    walls, ccfg = find_basket(img, H, cfg, ccfg, walls)
    if walls is None and (cfg.get("geometry") or {}).get("require_walls"):
        print("실패: 바구니 테두리를 못 찾음 -> 실제 실행은 시작하지 않음 (팔이 화면을 가리면 python run.py --rest)")
        return
    dets, _ = find_cubes(img, H, ccfg, det)
    mv = Mover(None, kin, cfg, walls)
    m = cfg["motion"]
    slots = [tuple(s) for s in cfg["place_slots"]]
    print(walls.describe() if walls else "벽 정보 없음 -> 벽 충돌 검사 안 함")
    q_home, slot_i = mv.q, 0
    for c in order_nearest(dets, (0.2, 0.0)):
        x, y, yaw = dets[c]
        x, y = x + m["dx"], y + m["dy"]
        t = time.perf_counter()
        try:
            _, down, up = plan_pick(mv, q_home, x, y, yaw, hover)
            if not hover:
                plan_place(mv, up[-1], slots[min(slot_i, len(slots) - 1)])
                slot_i += 1
            T = kin.fk(down[-1])
            tilt = math.degrees(math.acos(min(1.0, max(-1.0, -T[2, 2]))))
            print(f"OK    {c:7s} ({x:.3f},{y:.3f}) yaw={yaw:5.1f} 기울기 {tilt:3.0f}도  집기 관절: "
                  + " ".join(f"{v:6.1f}" for v in kin.q_to_motor(down[-1]).values())
                  + f"  (계획 {time.perf_counter() - t:.2f}s)")
        except ReachError as e:
            print(f"건너뜀 {c:7s} ({x:.3f},{y:.3f}) {e}")
    print("미검출:", [c for c in COLOR_ORDER if c not in dets])


def rest_mode(cfg, kin, walls):
    """어디에 있든: 수직으로 나르는 높이까지 -> home -> 휴식 자세 -> 토크 OFF (느린 속도)."""
    from robot_io import Robot
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"], configure=False)
    try:
        cur, rest = robot.read(), cfg.get("rest_pose")
        if rest and max(abs(cur[j] - rest[j]) for j in ARM_JOINTS) < 8:
            print("이미 휴식 자세 -> 토크 OFF 만 합니다")
            return
        robot.safe_torque_on()
        mv = Mover(robot, kin, cfg, walls, slow=True)
        p = mv.tool(mv.q)
        print(f"현재 툴 위치 ({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})")
        if p[2] < cfg["motion"]["z_carry"] - 0.01:
            try:
                mv.follow(mv.line(mv.q, (p[0], p[1], cfg["motion"]["z_carry"]), step=0.01))
            except ReachError as e:
                print("수직 상승 계획 실패 -> home 으로 바로:", e)
        mv.goto_motor(cfg["home_pose"], check=False)
        if cfg.get("rest_pose"):
            mv.goto_motor(cfg["rest_pose"], check=False)
            print("휴식 자세 도착 -> 토크 OFF")
        else:
            input(">>> rest_pose 없음. 팔을 손으로 받치고 Enter -> 토크 OFF")
    except Abort as e:
        print("[정지]", e, "-> 토크 유지. 손으로 팔을 받친 뒤 Ctrl+C 로 끝내고 다시 --rest")
        robot.hold_on_exit()
    finally:
        robot.disconnect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", metavar="COLOR")
    ap.add_argument("--hover", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--rest", action="store_true", help="휴식 자세로 천천히 내리고 토크 OFF")
    ap.add_argument("--go", action="store_true", help="준비 자세에 도착하면 Enter 를 기다리지 않고 바로 시작 (타이머도 그때 시작)")
    ap.add_argument("--slow", action="store_true", help="속도·가속도 1/3 (첫 테스트용)")
    ap.add_argument("--stop-on-fail", action="store_true", help="집기 실패·건너뛴 큐브가 생기면 바로 마무리")
    ap.add_argument("--no-servo", action="store_true", help="손목 카메라 추종 끄기 (위 카메라 좌표만 사용)")
    ap.add_argument("--H", default=str(site_paths.P("H.npy")), help="호모그래피 파일 (기본: 지금 장소의 H.npy)")
    ap.add_argument("--config", default=str(site_paths.P("config.yaml")))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    kin = SO101Kinematics.from_config(cfg)
    walls = Walls.from_config(cfg)
    if args.rest:
        return rest_mode(cfg, kin, walls)
    H = np.load(args.H)
    ccfg = load_colors()
    m = cfg["motion"]
    det = Detector(cfg, ccfg)
    print(f"[run] 검출기 {det.backend}" + (f" (요청 {det.requested})" if det.requested != det.backend else ""))
    if args.plan_only:
        return plan_only(cfg, kin, walls, H, ccfg, args.image, args.hover, det)

    from camera import Camera
    from robot_io import Robot
    cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"],
                 exposure=cfg["camera"].get("exposure"))
    cam.start_stream(publish="top")                      # 계속 읽기 (최신 프레임 즉시 사용 + 실시간 창 live.py)
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
    log = TrialLog(cfg["logging"]["trials_csv"])
    tee_console(HERE / "logs" / "console" / f"run_{log.run_id}.log")     # 터미널 출력도 파일로 (정지·포기 이유를 나중에 확인)
    robot.set_motion_params(acceleration=m.get("acceleration"), velocity=m.get("velocity"),
                            gripper_acceleration=m.get("gripper_acceleration"))
    robot.torque(True)
    walls, ccfg = find_basket(cam.read(), H, cfg, ccfg, walls, cam=cam)      # 팔이 휴식 자세일 때(바구니를 가리지 않음) 테두리 찾기
    if walls is None and (cfg.get("geometry") or {}).get("require_walls"):
        robot.hold_on_exit()                               # 토크를 끄지 않음: 앞 실행이 공중에서 멈춘 팔이면 떨어진다 (12/09 22:09 실제로 떨어짐)
        raise SystemExit("바구니 테두리를 못 찾아 벽 검사를 할 수 없음 -> 안전을 위해 시작하지 않음. 팔은 토크를 켠 채 그 자리에 둠.\n"
                         "  팔이 화면을 가리고 있으면: python run.py --rest 로 내린 뒤 다시. 아니면 바구니 위치·조명 확인")
    mv = Mover(robot, kin, cfg, walls, slow=args.slow)
    print(walls.describe() if walls else "[주의] 벽 정보 없음 -> 벽 충돌 검사 안 함")
    print(f"속도 상한 {mv.vmax:.0f}도/s, 가속 {mv.amax:.0f}도/s^2" + (" (--slow)" if args.slow else ""))
    servo, wcam = None, None
    if (cfg.get("servo") or {}).get("enabled") and not args.no_servo:
        try:
            from wrist_servo import WristServo
            wcam = Camera(cfg["camera"].get("wrist_index", "/dev/cam_wrist"), 640, 480)
            wcam.start_stream(publish="wrist")
            servo = WristServo(cfg, wcam)
            print(f"[run] 손목 카메라 추종 켜짐 (검출 {servo.det.name})")
        except Exception as e:  # noqa: BLE001
            print(f"[run] 손목 카메라 추종 꺼짐: {e}")
            servo = None
    home = cfg["home_pose"]
    slots = [tuple(s) for s in cfg["place_slots"]]
    n_target = 1 if args.one else 5
    finished = aborted = False
    rec = None
    if cfg["logging"].get("record_video"):
        try:
            import live
            rec = live.Recorder([cam, wcam])
        except Exception as e:  # noqa: BLE001
            print(f"[run] 영상 저장 안 함: {e}")

    try:
        mv.goto_motor(home, check=False)       # 휴식 자세 <-> home 은 가르쳐 둔 안전한 이동 (휴식 자세가 바구니 모서리 바로 옆)
        if args.go:
            print(">>> 바로 시작 (--go: Enter 를 기다리지 않음, Ctrl+C = 그 자리 정지)")
        else:
            input(">>> Enter 를 누르면 시작 (타이머 시작, Ctrl+C = 그 자리 정지)")
        t0 = time.perf_counter()
        if rec is not None:
            rec.start_clock()
        dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_0", det=det)
        if args.one:
            dets = {k: v for k, v in dets.items() if k == args.one}
        print(f"[{time.perf_counter() - t0:5.2f}s] 검출: " +
              ", ".join(f"{c}({v[0]:.3f},{v[1]:.3f},{v[2]:.0f}d)" for c, v in dets.items()))
        done, tries, slot_i, shots = [], {c: 0 for c in COLOR_ORDER}, 0, 1
        servo_fail = {}
        ahead = {}                                         # 닫는 동안 미리 계산한 계획 (motion.overlap_close)
        cur_xy = (0.2, 0.0)
        while slot_i < min(n_target, len(slots)):
            todo = {c: v for c, v in dets.items() if c not in done and tries[c] <= m["max_retries"]}
            if not todo:
                if args.hover and done:                     # 멈춰 보기는 한 바퀴만 (재촬영하면 큐브가 그대로 있어 끝없이 반복됨)
                    print("멈춰 보기 한 바퀴 끝")
                    break
                if shots > 4:
                    print("더 이상 찾을 큐브 없음")
                    break
                mv.goto_motor(home)                         # 못 찾은 큐브가 있으면 다시 촬영
                dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}", det=det)
                shots += 1
                if args.one:
                    dets = {k: v for k, v in dets.items() if k == args.one}
                for c_ in [c_ for c_ in done if c_ in dets]:  # 옮겼다고 기록했는데 바구니에 아직 있음 (다른 색을 집었던 것) -> 다시 대상
                    done.remove(c_)
                    tries[c_] = 0
                if not {c for c in dets if c not in done and tries[c] <= m["max_retries"]}:
                    print("재촬영해도 남은 큐브 없음")
                    break
                continue
            c = order_nearest(todo, cur_xy)[0]
            x, y, yaw = todo[c]
            x, y = x + m["dx"], y + m["dy"]
            tries[c] += 1
            tc = time.perf_counter()
            try:
                others = [(v[0], v[1]) for k, v in dets.items() if k != c and k not in done]
                t_plan = time.perf_counter()
                pre = ahead.pop("next", None)
                if pre is not None and pre[0] == (c, x, y, yaw) and np.allclose(pre[2], mv.q_plan, atol=1e-6):
                    plan = pre[1]                          # 앞 큐브를 닫는 동안 미리 계산한 계획
                else:
                    mv.turn_skip = servo_fail.get(c, 0) if (cfg.get("task") or {}).get("retry_turn") else 0
                    plan = plan_pick(mv, mv.q_plan, x, y, yaw, hover=args.hover, others=others)
                    mv.turn_skip = 0
                    if not args.hover:
                        plan_place(mv, plan[2][-1], slots[slot_i])     # 놓기까지 미리 확인
                t_plan = time.perf_counter() - t_plan
            except ReachError as e:
                print(f"  {c}: 건너뜀 - {e}")
                try:
                    import live
                    live.get().status(result=f"{c}: SKIP ({'wall' if '벽' in str(e) else 'reach'})")
                except Exception:  # noqa: BLE001
                    pass
                log.log(color=c, x=f"{x:.4f}", y=f"{y:.4f}", yaw=f"{yaw:.1f}", attempt=tries[c],
                        success=0, elapsed_s=0, note=str(e)[:80])
                tries[c] = 99
                if args.stop_on_fail:
                    print("--stop-on-fail: 마무리")
                    break
                continue
            import live
            live.get().status(status="going to cube", cube=c, line=f"--- {c} at ({x:.3f},{y:.3f}) try {tries[c]}")
            def during_close(up_end, c=c, slot_i=slot_i):
                """닫히는 0.3초 동안: 이 큐브를 놓을 경로와, 성공했을 때 다음 큐브를 집을 경로를 미리 계산."""
                if args.hover or not m.get("overlap_close"):
                    return
                pp = Planned(plan_place(mv, up_end, slots[slot_i]), up_end)
                ahead["place"] = pp
                rest = {k: v for k, v in dets.items() if k not in done and k != c and tries[k] <= m["max_retries"]}
                if rest and slot_i + 1 < min(n_target, len(slots)):
                    c2 = order_nearest(rest, slots[slot_i])[0]
                    x2, y2, yaw2 = rest[c2]
                    x2, y2 = x2 + m["dx"], y2 + m["dy"]
                    q2 = np.asarray(pp[2][-1], float)       # 이 큐브를 놓고 올라간 자세 = 다음 계획의 출발점
                    try:
                        others2 = [(v[0], v[1]) for k, v in rest.items() if k != c2]
                        p2 = plan_pick(mv, q2, x2, y2, yaw2, others=others2)
                        ahead["next"] = ((c2, x2, y2, yaw2), p2, q2)
                    except ReachError:
                        pass

            ahead.clear()
            ok, g = pick(mv, plan, hover=args.hover, servo=servo, color=c, during_close=during_close)
            if not ok and g < 0:                           # 닫아 보지도 못함 (추종 포기: 벽에 막힘 등) -> 다음 시도는 손목 방향을 바꿔서
                servo_fail[c] = servo_fail.get(c, 0) + 1
            live.get().status(status="grasped -> placing" if ok else "grasp failed", result=None if ok else f"{c}: FAIL (grip {g:.1f})")
            if args.hover:
                done.append(c)
                print(f"[{time.perf_counter() - t0:5.2f}s] {c}: {'멈춤 확인' if ok else '추종 실패'} ({time.perf_counter() - tc:.2f}s)")
                continue
            if ok:
                t_pl = time.perf_counter()
                place(mv, slots[slot_i], plan=ahead.pop("place", None))
                print("    시간: 계획 %.1f | " % t_plan + " | ".join(f"{k} {v:.1f}" for k, v in getattr(mv, "tm", {}).items()) + " | 놓기 %.1f s" % (time.perf_counter() - t_pl))
                live.get().status(status="placed", result=f"{c}: OK (slot {slot_i})")
                slot_i += 1
                done.append(c)
                cur_xy = slots[slot_i - 1]
            dt = time.perf_counter() - tc
            print(f"[{time.perf_counter() - t0:5.2f}s] {c}: {'성공' if ok else '실패'} "
                  f"(그리퍼 {g:.1f}, {dt:.2f}s, 시도 {tries[c]})")
            log.log(color=c, x=f"{x:.4f}", y=f"{y:.4f}", yaw=f"{yaw:.1f}", attempt=tries[c],
                    success=int(ok), elapsed_s=f"{dt:.2f}", note="" if ok else f"grip={g:.1f}")
            if not ok:
                mv.robot.gripper(m["gripper_open"])
                if args.stop_on_fail:
                    print("--stop-on-fail: 마무리")
                    break
                mv.goto_motor(home)                         # 팔 치우고 재촬영
                dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}", det=det)
                shots += 1
                for c_ in [c_ for c_ in done if c_ in dets]:
                    done.remove(c_)
                    tries[c_] = 0
            elif m.get("reshoot_after_place") and len(done) < n_target:
                new = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}", det=det)
                shots += 1
                dets.update({k: v for k, v in new.items() if k not in done})
        total = time.perf_counter() - t0
        mv.goto_motor(home)
        print(f"\n===== 완료 {slot_i}/{n_target}  전체 {total:.2f}s  (최대 추종 오차 {mv.max_track:.1f}도, 정지 기준의 {mv.max_ratio * 100:.0f}%, 실제 관절 최고 속도 {mv.max_speed:.0f}도/s) =====")
        if mv.late_n:
            print(f"{1 / mv.dt:.0f}Hz 경로 보내기가 10ms 넘게 늦은 횟수 {mv.late_n}번 (최대 {mv.late_max * 1000:.0f}ms)")
        if mv.min_cross is not None and mv.walls is not None:
            print(f"벽 위를 지날 때 집게 끝 최저 높이 {mv.min_cross * 1000:.0f}mm (계산값. 벽 윗면 설정 {mv.walls.top * 1000:.0f}mm, 그때 관절 뒤처짐 {mv.cross_lag:.0f}도)")
        log.log(color="TOTAL", attempt=sum(min(t, m['max_retries'] + 1) for t in tries.values()),
                success=slot_i, elapsed_s=f"{total:.2f}",
                note=f"vmax={mv.vmax:.0f} amax={mv.amax:.0f} hz={1 / mv.dt:.0f} ema={mv.ema_tau} track={mv.max_track:.1f} ratio={mv.max_ratio:.2f} vreal={mv.max_speed:.0f} late={mv.late_n}"
                     + (f" cross={mv.min_cross * 1000:.0f}mm" if mv.min_cross is not None else ""))
        if cfg.get("rest_pose"):
            mv.goto_motor(cfg["rest_pose"], check=False)    # 접힌 휴식 자세로 내린 뒤 토크 OFF
        finished = True
    except Abort as e:
        aborted = True
        print(f"\n[정지] {e}")
    except KeyboardInterrupt:
        aborted = True
        mv.halt()
        print("\n[정지] Ctrl+C")
    except Exception:
        aborted = True
        mv.halt()
        raise
    finally:
        if aborted:
            robot.hold_on_exit()
            print("토크를 켠 채 종료합니다 (팔은 그 자리에 고정). 주변을 정리한 뒤:  python run.py --rest")
        elif finished and not cfg.get("rest_pose"):
            try:
                input(">>> Enter 를 누르면 토크 OFF 후 종료 (팔이 떨어지니 손으로 받치세요)")
            except (EOFError, KeyboardInterrupt):
                pass
        robot.disconnect()
        if rec is not None:
            print(f"영상: {rec.stop()}")
        cam.release()
        if wcam is not None:
            wcam.release()


if __name__ == "__main__":
    main()
