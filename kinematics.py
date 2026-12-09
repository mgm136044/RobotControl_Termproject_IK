"""SO-101 FK/IK (numpy 전용, URDF 직접 파싱).

좌표계: URDF base_link 프레임 (단위 m). z 위쪽.
관절 순서: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll
- 내부 계산은 rad, 모터(LeRobot use_degrees=True) 값은 deg.
- 모터 deg = sign * rad2deg(q) + offset  (config.yaml 의 joint_sign / joint_offset_deg)

툴 프레임(gripper_frame_link): z축 = 집게가 향하는 방향(접근 방향), x축 = 집게가 닫히는 방향.

CLI:
  python kinematics.py --fk 0 0 0 0 0             # 모터 deg 입력 -> 툴 위치
  python kinematics.py --ik 0.25 0.10 0.03 30     # x y z(m) yaw(deg) -> 모터 deg
  python kinematics.py --reach                    # config 의 바구니 구석/놓는 자리 도달 가능 여부
"""
from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 수학 유틸
def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def axis_angle_R(axis, th):
    x, y, z = axis
    c, s, C = math.cos(th), math.sin(th), 1 - math.cos(th)
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def wrap_pm(a, period):
    """a 를 [-period/2, period/2) 로 감싼다."""
    return (a + period / 2) % period - period / 2


# ---------------------------------------------------------------- URDF
@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    T_origin: np.ndarray
    axis: np.ndarray
    lower: float = -math.pi
    upper: float = math.pi


def load_chain(urdf_path, base="base_link", tip="gripper_frame_link"):
    root = ET.parse(urdf_path).getroot()
    by_child = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        a = j.find("axis")
        axis = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else np.zeros(3)
        if np.linalg.norm(axis) > 0:
            axis = axis / np.linalg.norm(axis)
        lim = j.find("limit")
        jt = Joint(
            name=j.get("name"), type=j.get("type"),
            parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            T_origin=make_T(rpy_to_R(*rpy), xyz), axis=axis,
        )
        if lim is not None and jt.type == "revolute":
            jt.lower, jt.upper = float(lim.get("lower")), float(lim.get("upper"))
        by_child[jt.child] = jt
    chain, link = [], tip
    while link != base:
        jt = by_child[link]
        chain.append(jt)
        link = jt.parent
    return chain[::-1]


# ---------------------------------------------------------------- 결과
@dataclass
class IKResult:
    ok: bool
    q: np.ndarray                     # rad, ARM_JOINTS 순서
    pos_err: float                    # m
    tilt_deg: float                   # 수직에서 기울인 각도
    msg: str = ""
    motor_deg: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 메인 클래스
class SO101Kinematics:
    def __init__(self, urdf_path=None, joint_sign=None, joint_offset_deg=None,
                 limit_margin_deg=3.0, tool_offset=(0.0, 0.0, 0.0)):
        urdf_path = urdf_path or HERE / "urdf" / "so101_new_calib.urdf"
        self.chain = load_chain(urdf_path)
        self.active = [j for j in self.chain if j.type == "revolute"]
        assert [j.name for j in self.active] == ARM_JOINTS, [j.name for j in self.active]
        m = math.radians(limit_margin_deg)
        self.lower = np.array([j.lower + m for j in self.active])
        self.upper = np.array([j.upper - m for j in self.active])
        self.sign = np.array([float((joint_sign or {}).get(n, 1)) for n in ARM_JOINTS])
        self.offset = np.array([float((joint_offset_deg or {}).get(n, 0)) for n in ARM_JOINTS])
        # 툴 프레임 기준 추가 오프셋 (손가락 끝 위치 미세조정, m)
        self.tool_offset = np.asarray(tool_offset, dtype=float)
        self._roll_sign = None
        # 빠른 FK 용: 회전 관절마다 '그 관절 앞의 고정 변환을 모두 곱한 것'을 미리 계산 (경로 계획 시간의 대부분이 FK 였음, 12/09)
        self._segs, A = [], np.eye(4)
        for j in self.chain:
            A = A @ j.T_origin
            if j.type == "revolute":
                self._segs.append((A, np.array(j.axis, float), bool(np.allclose(j.axis, [0.0, 0.0, 1.0]))))
                A = np.eye(4)
        self._tail = None if np.allclose(A, np.eye(4)) else A

    @classmethod
    def from_config(cls, cfg):
        k = cfg.get("kinematics", {})
        return cls(
            urdf_path=HERE / k.get("urdf", "urdf/so101_new_calib.urdf"),
            joint_sign=k.get("joint_sign"), joint_offset_deg=k.get("joint_offset_deg"),
            limit_margin_deg=k.get("limit_margin_deg", 3.0),
            tool_offset=k.get("tool_offset", [0, 0, 0]),
        )

    # ---- 모터 <-> rad
    def motor_to_q(self, motor: dict) -> np.ndarray:
        d = np.array([motor[n] for n in ARM_JOINTS], dtype=float)
        return np.radians((d - self.offset) * self.sign)

    def q_to_motor(self, q) -> dict:
        d = self.sign * np.degrees(np.asarray(q)) + self.offset
        return {n: float(v) for n, v in zip(ARM_JOINTS, d)}

    # ---- FK
    def fk(self, q) -> np.ndarray:
        return self._fk(q)[0]

    def _fk(self, q, frames=0):
        """툴 T. frames=n 이면 앞쪽 n 개 관절의 (회전축 방향, 원점) 도 함께 (자코비안용)."""
        T, Z, P = None, [], []
        for i, (A, axis, is_z) in enumerate(self._segs):
            T = A.copy() if T is None else T @ A
            if i < frames:
                Z.append(T[:3, 2].copy() if is_z else T[:3, :3] @ axis)
                P.append(T[:3, 3].copy())
            if is_z:                                         # z 축 회전: 앞의 두 열만 섞임
                c, s = math.cos(q[i]), math.sin(q[i])
                c0 = T[:, 0] * c + T[:, 1] * s
                T[:, 1] = T[:, 1] * c - T[:, 0] * s
                T[:, 0] = c0
            else:
                T = T @ make_T(axis_angle_R(axis, q[i]), np.zeros(3))
        if self._tail is not None:
            T = T @ self._tail
        if np.any(self.tool_offset):
            T = T @ make_T(np.eye(3), self.tool_offset)
        return T, Z, P

    def fk_frames(self, q):
        """관절마다의 원점 위치 [(관절 이름, xyz)] 와 툴 T (충돌 검사용)."""
        T = np.eye(4)
        i = 0
        out = []
        for j in self.chain:
            T = T @ j.T_origin
            if j.type == "revolute":
                T = T @ make_T(axis_angle_R(j.axis, q[i]), np.zeros(3))
                i += 1
            out.append((j.name, T[:3, 3].copy()))
        if np.any(self.tool_offset):
            T = T @ make_T(np.eye(3), self.tool_offset)
            out.append(("tool_offset", T[:3, 3].copy()))
        return out, T

    def fk_motor(self, motor: dict) -> np.ndarray:
        return self.fk(self.motor_to_q(motor))

    @staticmethod
    def jaw_yaw(T):
        """집게 닫힘 방향(툴 x축)의 XY 평면 각도(rad)."""
        x = T[:3, 0]
        return math.atan2(x[1], x[0])

    # ---- IK (pan, lift, elbow, flex 를 풀고 roll 은 고정)
    def _solve4(self, p_t, a_t, roll, seed, w_axis=0.05, iters=60):
        q = seed.copy()
        q[4] = roll
        lam = 1e-3

        def resid_T(T):
            return np.concatenate([T[:3, 3] - p_t, w_axis * (T[:3, 2] - a_t)])

        def jac(qq):
            """해석적 자코비안 (예전에는 관절마다 FK 를 다시 불러 차분으로 구함 -> FK 호출이 5배)."""
            T, Z, P = self._fk(qq, frames=4)
            Z, D = np.array(Z), T[:3, 3] - np.array(P)
            a = T[:3, 2]
            J = np.empty((6, 4))
            J[0], J[1], J[2] = Z[:, 1] * D[:, 2] - Z[:, 2] * D[:, 1], Z[:, 2] * D[:, 0] - Z[:, 0] * D[:, 2], Z[:, 0] * D[:, 1] - Z[:, 1] * D[:, 0]
            J[3], J[4], J[5] = Z[:, 1] * a[2] - Z[:, 2] * a[1], Z[:, 2] * a[0] - Z[:, 0] * a[2], Z[:, 0] * a[1] - Z[:, 1] * a[0]
            J[3:] *= w_axis
            return J, resid_T(T)

        J, r = jac(q)
        for _ in range(iters):
            step = np.linalg.solve(J.T @ J + lam * np.eye(4), -J.T @ r)
            q_new = q.copy()
            q_new[:4] = np.clip(q[:4] + step, self.lower[:4], self.upper[:4])
            J_new, r_new = jac(q_new)
            if r_new @ r_new < r @ r:
                q, r, J = q_new, r_new, J_new
                lam = max(lam * 0.3, 1e-7)
                if np.linalg.norm(step) < 1e-7:
                    break
            else:
                lam *= 10
                if lam > 1e4:
                    break
        T = self.fk(q)
        pos_err = float(np.linalg.norm(T[:3, 3] - p_t))
        ang_err = math.degrees(math.acos(np.clip(T[:3, 2] @ a_t, -1, 1)))
        return q, pos_err, ang_err

    def _pan_dir(self):
        """+pan 이 +y 쪽으로 도는지(-1) / -y 쪽으로 도는지(+1) (URDF 기준 한 번만 계산)."""
        if not hasattr(self, "_pd"):
            q = np.zeros(5)
            q[0] = 0.3
            self._pd = 1.0 if self.fk(q)[1, 3] < 0 else -1.0
        return self._pd

    def _seeds(self, p_t, q_seed):
        pan = math.atan2(p_t[1], p_t[0])
        seeds = []
        if q_seed is not None:
            seeds.append(np.asarray(q_seed, dtype=float).copy())
        for lift, elbow, flex in [(0.0, 0.0, 1.2), (0.5, -0.5, 1.0), (-0.5, 0.8, 1.2), (-1.0, 1.4, 0.8)]:
            seeds.append(np.array([-pan * self._pan_dir(), lift, elbow, flex, 0.0]))
        return [np.clip(s, self.lower, self.upper) for s in seeds]

    def ik_down(self, x, y, z, yaw_deg=None, q_seed=None, max_tilt_deg=45.0,
                pos_tol=0.003, roll_default=0.0, roll_ref=None, wall_normal=None) -> IKResult:
        """툴 끝을 (x,y,z) 에 정확히, 접근방향은 '가능한 한' 수직 아래로.
        관절 4개(pan~flex) vs 위치 3개 -> 남는 자유도 1개로 수직과의 각도를 최소화 (기울기 자동 결정).
        yaw_deg: 큐브 면 방향(deg, 90도 주기). None 이면 roll 은 seed 의 roll (없으면 roll_default).
        roll_ref: (rad) 주면 90도 후보 중 이 값에 가장 가까운 roll (하강 중 손목이 90도 뒤집히지 않게).
        wall_normal: (XY 단위벡터) 주면 집게 닫힘 방향이 이 벽과 평행(=법선과 수직)인 후보를 우선."""
        p_t = np.array([x, y, z], dtype=float)
        down = np.array([0.0, 0.0, -1.0])
        roll = float(q_seed[4]) if (q_seed is not None and yaw_deg is None) else roll_default
        best = None
        for seed in self._seeds(p_t, q_seed):
            q, pe, ae = self._solve4(p_t, down, roll, seed, w_axis=0.01, iters=80)
            if best is None or pe + 1e-4 * ae < best[1] + 1e-4 * best[2]:
                best = (q, pe, ae)
            if pe < 0.002 and ae <= max_tilt_deg:
                break
        q = best[0]
        ref = roll_ref
        for _ in range(2 if yaw_deg is not None else 0):   # 집게 방향 맞추기 (툴 오프셋 때문에 2회)
            roll = self._roll_for_yaw(q, math.radians(yaw_deg), roll_ref=ref,
                                      wall_normal=wall_normal if ref is None else None)
            if roll_ref is not None or wall_normal is not None:
                ref = roll                                 # 2회째는 1회째 선택을 유지 (둘 다 없으면 원래 동작)
            q, _, _ = self._solve4(p_t, down, roll, q, w_axis=0.01, iters=30)
        q, pe, ae = self._solve4(p_t, down, q[4], q, w_axis=0.002, iters=20)   # 위치 다듬기
        ok = pe < pos_tol and ae <= max_tilt_deg + 0.5
        res = IKResult(ok, q, pe, ae)
        if not ok:
            res.msg = (f"[경고] 작업 범위 밖: ({x:.3f},{y:.3f},{z:.3f}) "
                       f"위치오차 {pe * 1000:.1f}mm, 기울기 {ae:.0f}도 (허용 {max_tilt_deg:.0f}도)")
        elif ae > 5:
            res.msg = f"[주의] 수직 불가 -> {ae:.0f}도 기울여 접근"
        res.motor_deg = self.q_to_motor(q)
        return res

    def _roll_for_yaw(self, q, yaw_t, roll_ref=None, wall_normal=None):
        """현재 자세에서 집게 닫힘 방향이 yaw_t(90도 주기) 와 맞도록 하는 roll(rad).
        후보(90도 간격) 선택: roll_ref 가 있으면 그것에 가장 가까운 것,
        wall_normal 이 있으면 닫힘 방향이 벽과 평행한 것 중 |roll| 최소, 둘 다 없으면 |roll| 최소(원래 동작)."""
        if self._roll_sign is None:
            qa, qb = q.copy(), q.copy()
            qa[4], qb[4] = 0.0, 0.1
            d = wrap_pm(self.jaw_yaw(self.fk(qb)) - self.jaw_yaw(self.fk(qa)), 2 * math.pi)
            self._roll_sign = 1.0 if d > 0 else -1.0
        cur = self.jaw_yaw(self.fk(q))
        delta = wrap_pm(yaw_t - cur, math.pi / 2)      # [-45, 45) 도
        roll = q[4] + self._roll_sign * delta
        # 관절 한계/중립에 가까운 쪽 선택 (90도 대칭)
        cands = [roll + k * math.pi / 2 for k in range(-3, 4)]
        cands = [c for c in cands if self.lower[4] <= c <= self.upper[4]]
        if not cands:
            return float(np.clip(roll, self.lower[4], self.upper[4]))
        if roll_ref is not None:
            return min(cands, key=lambda c: abs(c - roll_ref))
        if wall_normal is not None:
            n = np.asarray(wall_normal, float)[:2]
            n = n / (np.linalg.norm(n) + 1e-12)

            def dot_n(c):                      # |cos(닫힘 방향, 벽 법선)| : 0 = 벽과 평행 (좋음)
                qq = np.array(q, dtype=float)
                qq[4] = c
                j = self.fk(qq)[:3, 0][:2]
                return abs(float(j @ n)) / (np.linalg.norm(j) + 1e-12)
            dn = {c: dot_n(c) for c in cands}
            best = min(dn.values())
            return min((c for c in cands if dn[c] <= best + 0.05), key=abs)
        return min(cands, key=abs)

    @staticmethod
    def nearest_wall_normal(x, y, floor_xy, near=0.04):
        """바구니 안쪽 바닥 다각형(로봇 좌표 m)에서 (x,y) 에 가장 가까운 벽의 안쪽 법선. near 보다 멀면 None."""
        P = np.asarray(floor_xy, float)
        if len(P) < 3:
            return None
        c = P.mean(0)
        ang = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
        P = P[np.argsort(ang)]
        best = None
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            d = b - a
            t = float(np.clip(np.dot([x, y] - a, d) / (d @ d), 0, 1))
            dist = float(np.linalg.norm(a + t * d - [x, y]))
            if best is None or dist < best[0]:
                nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                if np.dot(c - a, nrm) < 0:
                    nrm = -nrm
                best = (dist, nrm)
        return best[1] if best and best[0] <= near else None


# ---------------------------------------------------------------- CLI
def load_config(path=None):
    import site_paths
    path = path or site_paths.P("config.yaml")
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _fmt(motor):
    return "  ".join(f"{k}={v:7.1f}" for k, v in motor.items())


def main():
    ap = argparse.ArgumentParser()
    import site_paths
    ap.add_argument("--config", default=str(site_paths.P("config.yaml")))
    ap.add_argument("--fk", nargs=5, type=float, metavar="DEG")
    ap.add_argument("--ik", nargs=4, type=float, metavar=("X", "Y", "Z", "YAW"))
    ap.add_argument("--reach", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config) if Path(args.config).exists() else {}
    kin = SO101Kinematics.from_config(cfg)

    if args.fk:
        T = kin.fk_motor(dict(zip(ARM_JOINTS, args.fk)))
        print("tool xyz(m):", np.round(T[:3, 3], 4), " 접근방향:", np.round(T[:3, 2], 3),
              f" jaw yaw: {math.degrees(kin.jaw_yaw(T)):.1f}")
    if args.ik:
        x, y, z, yaw = args.ik
        r = kin.ik_down(x, y, z, yaw)
        print(("OK " if r.ok else "FAIL ") + r.msg)
        print(_fmt(r.motor_deg), f" err={r.pos_err * 1000:.1f}mm tilt={r.tilt_deg:.1f}")
    if args.reach:
        g = cfg.get("geometry", {})
        pts = {}
        for i, c in enumerate(g.get("basket_corners_xy", [])):
            pts[f"바구니 구석{i}"] = (c[0], c[1], cfg["motion"]["z_grasp"])
        for i, s in enumerate(cfg.get("place_slots", [])):
            pts[f"놓는자리{i}"] = (s[0], s[1], cfg["motion"]["z_release"])
        for name, (x, y, z) in pts.items():
            r = kin.ik_down(x, y, z, 0)
            print(f"{name:10s} ({x:.3f},{y:.3f},{z:.3f}) -> {'OK ' if r.ok else 'FAIL'} "
                  f"tilt={r.tilt_deg:.0f} err={r.pos_err * 1000:.1f}mm {r.msg}")


if __name__ == "__main__":
    main()
