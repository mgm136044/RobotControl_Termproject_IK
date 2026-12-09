"""A4 위 놓을 자리 생성 (9개 대비 3x3 격자).

config.yaml place_grid
  use: true                 # false 면 기존 place_slots 목록 사용
  a4_corners_xy: []         # [보정] --teach 로 잰 A4 네 꼭짓점 (m, 순서 무관). 있으면 격자 중심을 자동 결정
  center_xy, yaw_deg        # a4_corners_xy 가 비었을 때 쓰는 격자 중심/방향 (12/08 사진 추정값)
  rows, cols, pitch         # 3 x 3, 0.05 m
  edge_margin               # 큐브 중심 ~ A4 가장자리 최소 거리 (m)

간격 0.05 m 근거
  - 큐브 2.5 cm + 틈 2.5 cm. 놓을 때 벌린 집게 손가락이 옆 큐브에 닿지 않을 여유,
    놓기 위치 오차(목표 ±1 cm) 를 더해도 큐브끼리 겹치지 않음.
  - 3x3 전체 폭 = 2*0.05 + 0.025 = 12.5 cm -> A4 짧은 변 21 cm 안에 가장자리 여유 3 cm 이상으로 들어감.
  - a4_corners_xy 가 있으면 A4 안에서 '팬 축에 가장 가까운' 위치로 격자를 민다 (먼 자리일수록 수직으로 못 놓음).
채우는 순서: 바구니(기준점)에 가까운 자리부터 -> 5개만 옮길 때도 이동 거리가 짧은 자리를 씀.

CLI:  python slots.py          # 생성된 자리 + IK 도달 확인 (z_release 높이)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAN_AXIS_XY = (0.0388, 0.0)          # URDF base_link 기준 shoulder_pan 축 위치 (m)


def grid_points(center, yaw_deg=0.0, rows=3, cols=3, pitch=0.05):
    c = np.asarray(center, float)
    t = math.radians(yaw_deg)
    ex, ey = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    pts = []
    for i in range(rows):
        for j in range(cols):
            p = c + ex * (i - (rows - 1) / 2) * pitch + ey * (j - (cols - 1) / 2) * pitch
            pts.append((float(p[0]), float(p[1])))
    return pts


def sheet_frame(corners):
    """사각형 네 꼭짓점(순서 무관) -> 중심, 긴 변 방향 단위벡터, 짧은 변 방향, 반길이(긴, 짧은)."""
    P = np.asarray(corners, float)
    assert P.shape == (4, 2), "a4_corners_xy 는 [x, y] 4개"
    c = P.mean(0)
    ang = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
    P = P[np.argsort(ang)]                       # 둘레 순서로 정렬
    e = [P[(i + 1) % 4] - P[i] for i in range(4)]
    L = [np.linalg.norm(v) for v in e]
    k = int(np.argmax(L))
    ex = e[k] / L[k]
    ey = np.array([-ex[1], ex[0]])
    half_long = (L[k] + L[(k + 2) % 4]) / 4
    half_short = (L[(k + 1) % 4] + L[(k + 3) % 4]) / 4
    return c, ex, ey, half_long, half_short


def auto_center(corners, rows=3, cols=3, pitch=0.05, edge_margin=0.03, toward=PAN_AXIS_XY):
    """A4 안에서 격자가 가장자리 여유를 지키면서 toward(팬 축)에 가장 가까운 격자 중심과 방향(deg)."""
    c, ex, ey, hl, hs = sheet_frame(corners)
    lim_l = hl - edge_margin - (rows - 1) / 2 * pitch
    lim_s = hs - edge_margin - (cols - 1) / 2 * pitch
    if lim_l < 0 or lim_s < 0:
        raise ValueError(f"격자({rows}x{cols}, 간격 {pitch} m, 여유 {edge_margin} m)가 A4 에 안 들어감")
    d = np.asarray(toward, float) - c
    sl = float(np.clip(d @ ex, -lim_l, lim_l))
    ss = float(np.clip(d @ ey, -lim_s, lim_s))
    center = c + ex * sl + ey * ss
    return (float(center[0]), float(center[1])), math.degrees(math.atan2(ex[1], ex[0]))


def order_slots(slots, ref_xy):
    return sorted(slots, key=lambda p: (math.hypot(p[0] - ref_xy[0], p[1] - ref_xy[1]), p[0], p[1]))


def make_slots(cfg: dict):
    """config -> 놓을 자리 목록 [(x, y)] (채우는 순서대로)."""
    pg = cfg.get("place_grid") or {}
    if not pg.get("use"):
        return [tuple(s) for s in cfg.get("place_slots", [])]
    rows, cols, pitch = int(pg.get("rows", 3)), int(pg.get("cols", 3)), float(pg.get("pitch", 0.05))
    a4 = pg.get("a4_corners_xy") or []
    if len(a4) == 4:
        center, yaw = auto_center(a4, rows, cols, pitch, float(pg.get("edge_margin", 0.03)))
    else:
        center, yaw = pg.get("center_xy", [0.239, -0.128]), float(pg.get("yaw_deg", 0.0))
    pts = grid_points(center, yaw, rows, cols, pitch)
    basket = (cfg.get("geometry") or {}).get("basket_corners_xy") or []
    ref = np.mean(np.asarray(basket, float), 0) if len(basket) >= 3 else pg.get("fill_from_xy", [0.25, 0.25])
    return order_slots(pts, ref)


if __name__ == "__main__":
    import yaml

    import site_paths
    from kinematics import SO101Kinematics
    cfg = yaml.safe_load(open(site_paths.P("config.yaml")))
    kin = SO101Kinematics.from_config(cfg)
    z = cfg["motion"]["z_release"]
    for i, (x, y) in enumerate(make_slots(cfg)):
        r = kin.ik_down(x, y, z, cfg.get("place_yaw") or 0.0, max_tilt_deg=cfg["kinematics"].get("max_tilt_deg", 45))
        rr = math.hypot(x - PAN_AXIS_XY[0], y - PAN_AXIS_XY[1])
        print(f"자리{i}: ({x:.3f}, {y:.3f})  팬축거리 {rr * 100:.1f}cm  {'OK ' if r.ok else 'FAIL'} 기울기 {r.tilt_deg:.0f}도 {r.msg}")
