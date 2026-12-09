"""바구니 벽과 팔(링크·그리퍼·들고 있는 큐브)의 충돌 검사.

벽 = 바구니 테두리 다각형의 각 변(로봇 x, y), 높이는 책상부터 wall_top_z 까지.
팔 위의 점이 어느 변에서든 수평으로 clear_xy 안에 있고, 높이가 wall_top_z + clear_z 보다 낮으면 충돌로 본다.
바구니 안쪽이라도 벽에서 떨어진 곳은 낮아도 괜찮다 (큐브를 집는 곳).

테두리 위치는 data/basket_rim.json (python calib_homography.py --teach-basket 으로 측정)이 있으면 그것을,
없으면 config.yaml geometry 의 추정값(basket_corners_xy, wall_top_z)을 쓰고 여유를 더 크게 잡는다.

CLI:  python walls.py        # 지금 쓰는 벽 정보와 home/rest 자세 검사 결과 출력
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import site_paths

HERE = Path(__file__).resolve().parent
RIM_PATH = site_paths.P("data/basket_rim.json")
UNMEASURED_EXTRA_XY = 0.02      # 측정 안 한 추정 벽이면 수평 여유를 이만큼 더


class Walls:
    # 그리퍼 몸통: 집게 끝에서 접근축 반대로 BODY_BACK(m) 지점 둘레에 반지름 BODY_RADIUS 고리
    # 손목 카메라: 그리퍼 왼쪽에 고정 (방향은 아래 CAM_DIR). 12/09 측정 카메라~큐브 약 9cm
    BODY_BACK = (0.05, 0.09)
    BODY_RADIUS = 0.028
    CAM_BACK = (0.06, 0.09, 0.12)
    CAM_SIDE = (0.035, 0.06)      # 그리퍼 축에서 카메라 쪽으로 떨어진 거리 (m)
    CAM_HALF = 0.02               # 카메라 폭의 절반
    CUBE_CLEAR_XY = 0.015         # 들고 있는 큐브와 벽 사이 수평 여유
    # 카메라가 달린 방향 (툴 x, y 성분). 12/08 텔레옵: 기울여 잡은 20회 모두 이 방향이 위를 향함 (툴 +x 에서 124도, 흩어짐 11도)
    CAM_DIR = (-0.56, 0.83)
    # 벌어진 집게(움직이는 턱). geometry.jaw_check 가 켜져 있을 때만 검사 (setup() 이 채움). 12/09 연구실: 벌린 턱이 바구니 벽을 침
    # URDF: 턱 회전축은 툴 기준 x -2.8cm, 뒤로 7.5cm. 닫히면 턱 끝이 툴 원점, theta 만큼 벌리면 툴 -x 쪽으로 돈다
    BODY_PTS = None               # (N,3) 툴 좌표의 실제 그리퍼 몸통 겉면 점. geometry.body_model: mesh 면 원통 고리 대신 씀
    JAW_OPEN_DEG = None           # None = 검사 안 함 (기존 동작)
    JAW_PIVOT = (-0.028, 0.075)   # (툴 x, 집게 끝에서 뒤로) m
    JAW_THICK = 0.012             # 턱 바깥면까지 두께
    JAW_EXTRA_XY = 0.0            # 턱 점에만 더하는 수평 여유 (바구니 벽은 아래로 갈수록 안쪽으로 들어옴)

    def __init__(self, rim_xy, top_z, clear_xy=0.03, clear_z=0.02, measured=False):
        self.rim = np.asarray(rim_xy, float)
        self.top = float(top_z)
        self.measured = measured
        self.clear_xy = float(clear_xy) + (0.0 if measured else UNMEASURED_EXTRA_XY)
        self.clear_z = float(clear_z)
        n = len(self.rim)
        self.segs = [(self.rim[i], self.rim[(i + 1) % n]) for i in range(n)]

    @classmethod
    def from_config(cls, cfg):
        g = cfg.get("geometry", {}) or {}
        cls.setup(cfg)
        if RIM_PATH.exists():
            d = json.load(open(RIM_PATH))
            w = cls(d["rim_xy"], d["wall_top_z"], g.get("wall_clear_xy", 0.03), g.get("wall_clear_z", 0.02), True)
            if not d.get("closed", True):          # 팔이 닿는 테두리만 잰 열린 선: 마지막 점과 첫 점을 잇지 않음
                w.segs = w.segs[:-1]
            return w
        rim = g.get("basket_corners_xy")
        if not rim:
            return None
        return cls(rim, g.get("wall_top_z", 0.09), g.get("wall_clear_xy", 0.03), g.get("wall_clear_z", 0.02), False)

    @classmethod
    def setup(cls, cfg):
        """벌어진 집게 검사 설정 (geometry.jaw_check). 벽을 화면에서 새로 찾아 Walls 를 다시 만들어도 유지되도록 클래스에 둔다."""
        g = cfg.get("geometry", {}) or {}
        cam = g.get("wrist_cam") or {}                     # 손목 카메라 치수 (없으면 클래스 기본 어림값)
        cls.CAM_BACK = tuple(cam.get("back", (0.06, 0.09, 0.12)))
        cls.CAM_SIDE = tuple(cam.get("side", (0.035, 0.06)))
        cls.CAM_HALF = float(cam.get("half_width", 0.02))
        if g.get("body_model") == "mesh":
            # SO-101 공개 3D 모델(TheRobotStudio/SO-ARM100 의 wrist_roll_follower_so101_v1 + sts3215 모터)을 툴 좌표로 옮겨
            # 집게 끝에서 1cm 간격 단면의 볼록 껍질 점으로 줄인 것. 원통 고리(반지름 2.8cm)는 집게 옆 방향으로 1.5cm 과하게 봄
            cls.BODY_PTS = np.load(HERE / "urdf" / "gripper_body_tool_pts.npy").astype(float)
        else:
            cls.BODY_PTS = None
        if g.get("jaw_check"):
            cls.JAW_OPEN_DEG = float(cfg["motion"]["gripper_open"]) * float(g.get("jaw_deg_per_unit", 1.29))
            cls.JAW_EXTRA_XY = float(g.get("jaw_wall_extra_xy", 0.0))
        else:
            cls.JAW_OPEN_DEG, cls.JAW_EXTRA_XY = None, 0.0

    @staticmethod
    def jaw_points(kin, q, step=0.008):
        """벌어진 턱의 바깥면을 따라 찍은 점 (회전축 -> 턱 끝). JAW_OPEN_DEG 가 None 이면 빈 배열."""
        if Walls.JAW_OPEN_DEG is None:
            return np.zeros((0, 3))
        T = kin.fk(q)
        tip, xa, ax = T[:3, 3], T[:3, 0], T[:3, 2]
        px, pb = Walls.JAW_PIVOT
        a0 = np.arctan2(-px, pb)                             # 닫혔을 때 회전축->턱 끝 방향 (집게 축에서 +x 쪽으로)
        L = float(np.hypot(px, pb))
        a = a0 - np.radians(Walls.JAW_OPEN_DEG)
        end = np.array([px + L * np.sin(a), pb - L * np.cos(a)])      # (툴 x, 뒤로) 턱 끝
        out = np.array([-np.cos(a), -np.sin(a)])                       # 턱 바깥쪽 (툴 x, 뒤로)
        n = max(int(L / step), 2)
        pts = []
        for t in np.linspace(0.0, 1.0, n + 1):
            x, back = np.array([px, pb]) * (1 - t) + end * t + out * Walls.JAW_THICK
            pts.append(tip + xa * x - ax * back)
        return np.array(pts)

    def describe(self):
        src = "측정값 data/basket_rim.json" if self.measured else "추정값(config) - --teach-basket 으로 측정 권장"
        return (f"바구니 벽: {src}, 윗면 z={self.top:.3f}m, 판정 여유 수평 {self.clear_xy * 100:.0f}cm / "
                f"높이 {self.clear_z * 100:.0f}cm")

    # ---------------------------------------------------------------- 팔 위의 점
    @staticmethod
    def arm_points(kin, q, holding=False, step=0.01):
        """어깨(shoulder_lift)부터 툴까지 관절 사이를 step 간격으로 찍은 점 + 집게 끝 (+ 들고 있는 큐브 아래쪽)."""
        frames, T = kin.fk_frames(q)
        xyz = [p for name, p in frames if name != "shoulder_pan"]
        pts = []
        for a, b in zip(xyz[:-1], xyz[1:]):
            n = max(int(np.linalg.norm(b - a) / step), 1)
            pts += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)]
        tip, ax = T[:3, 3], T[:3, 2]               # ax: 집게가 향하는 방향
        pts += [tip + ax * 0.01]
        xa, ya = T[:3, 0], T[:3, 1]                 # 접근축에 수직인 두 방향
        if Walls.BODY_PTS is not None:              # 실제 그리퍼 몸통 모양
            B = Walls.BODY_PTS
            pts += list(tip + B[:, :1] * xa + B[:, 1:2] * ya + B[:, 2:3] * ax)
        else:
            for back in Walls.BODY_BACK:            # 그리퍼 몸통 둘레 (원통으로 어림)
                c = tip - ax * back
                pts += [c + Walls.BODY_RADIUS * (np.cos(t) * xa + np.sin(t) * ya) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        for back in Walls.CAM_BACK:                 # 손목 카메라 (툴 +y 쪽)
            c = tip - ax * back
            side = Walls.CAM_DIR[0] * xa + Walls.CAM_DIR[1] * ya
            across = -Walls.CAM_DIR[1] * xa + Walls.CAM_DIR[0] * ya
            pts += [c + side * d + across * h for d in Walls.CAM_SIDE for h in (-Walls.CAM_HALF, Walls.CAM_HALF)]
        return np.array(pts)

    @staticmethod
    def cube_points(kin, q):
        """들고 있는 2.5cm 큐브의 아래쪽 점들 (팔과 달리 두께 여유가 필요 없어 더 작은 수평 여유로 검사)."""
        T = kin.fk(q)
        return np.array([T[:3, 3] + T[:3, 2] * s for s in (0.0125, 0.025)])

    def _dist_xy(self, P):
        d = np.full(len(P), np.inf)
        for a, b in self.segs:
            ab = b - a
            t = np.clip(((P[:, :2] - a) @ ab) / (ab @ ab), 0.0, 1.0)
            d = np.minimum(d, np.linalg.norm(P[:, :2] - (a + t[:, None] * ab), axis=1))
        return d

    def check(self, kin, q, holding=False):
        """충돌 위험이 있으면 dict(xyz, dist) (가장 벽에 가까운 점), 없으면 None."""
        groups = [(self.arm_points(kin, q), self.clear_xy)]
        if holding:
            groups.append((self.cube_points(kin, q), self.CUBE_CLEAR_XY))
        elif self.JAW_OPEN_DEG is not None:                  # 빈손 = 집게를 벌리고 다님
            groups.append((self.jaw_points(kin, q), self.clear_xy + self.JAW_EXTRA_XY))
        for P, clear in groups:
            low = P[P[:, 2] < self.top + self.clear_z]
            if not len(low):
                continue
            d = self._dist_xy(low)
            i = int(np.argmin(d))
            if d[i] < clear:
                return dict(xyz=low[i], dist=float(d[i]))
        return None

    def check_path(self, kin, q_start, qs, holding=False, step_deg=3.0):
        """q_start -> qs[0] -> ... 관절 직선 보간까지 촘촘히 검사. 첫 충돌 (index, info) 또는 None."""
        prev = np.asarray(q_start, float)
        for i, q in enumerate(qs):
            q = np.asarray(q, float)
            n = max(int(np.degrees(np.abs(q - prev).max()) / step_deg), 1)
            for t in np.linspace(1.0 / n, 1.0, n):
                hit = self.check(kin, prev + (q - prev) * t, holding)
                if hit:
                    return i, hit
            prev = q
        return None


if __name__ == "__main__":
    import yaml

    from kinematics import SO101Kinematics
    cfg = yaml.safe_load(open(site_paths.P("config.yaml")))
    kin = SO101Kinematics.from_config(cfg)
    w = Walls.from_config(cfg)
    if w is None:
        print("벽 정보 없음 (geometry.basket_corners_xy 또는 data/basket_rim.json 필요)")
    else:
        print(w.describe())
        print("테두리 꼭짓점 xy:", np.round(w.rim, 3).tolist())
        for name in ("home_pose", "rest_pose"):
            if cfg.get(name):
                q = kin.motor_to_q(cfg[name])
                print(f"{name}: {'충돌 위험 ' + str(w.check(kin, q)) if w.check(kin, q) else '벽과 안 닿음'}")
