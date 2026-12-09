"""위 카메라 화면에서 바구니 테두리를 찾아 로봇 좌표로 (실행할 때마다 -> 바구니가 움직여도 반영).

- 흰 바구니 덩어리의 바깥 윤곽 -> 네 꼭짓점 (화소)
- 좌표 변환 H 는 바구니 바닥 높이 기준이라, 9cm 위에 있는 테두리는 카메라에서 볼 때 바깥으로 벌어져 보인다(시차).
  바구니의 실제 크기(geometry.basket_size)를 알고 있으므로 '보이는 크기 / 실제 크기' 로 벌어진 비율을 구해
  카메라 바로 아래 점(화면 중심)을 기준으로 되돌린다.

  python basket_vision.py            # 지금 화면으로 찾아서 출력 + logs/img/basket_rim.jpg
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import site_paths

HERE = Path(__file__).resolve().parent


def _proj(H, uv):
    return cv2.perspectiveTransform(np.float64(uv).reshape(-1, 1, 2), H).reshape(-1, 2)


WHITE_DESK = False   # geometry.rim_white_desk (연구실 true). True 이고 화면의 45% 넘게 흰색이면 책상까지 흰 것으로 보고 다르게 가름


def _mask(img):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] < 60) & (hsv[..., 2] > 150)
    white_desk = WHITE_DESK and white.mean() > 0.45         # 강의실 사진은 38~39% (설정을 켜지 않으면 항상 원래 방법)
    if white_desk:
        # 책상까지 흰색(연구실): 책상은 바구니·종이보다 살짝 누렇다 -> 흰 화소 안에서 노란 기(Lab b)로 다시 가름.
        # 차이가 8비트로 2~4단계뿐이라 실수로 넓게 평균한 뒤 계산한다 (8비트 그대로 가르면 화면마다 테두리가 10cm 씩 흔들림, 12/09)
        lb = cv2.cvtColor(cv2.blur(img.astype(np.float32) / 255.0, (11, 11)), cv2.COLOR_BGR2LAB)[..., 2]
        v = lb[white]
        lo, hi = np.percentile(v, [1, 99])
        q = np.clip((v - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        t, _ = cv2.threshold(q.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        white &= lb <= lo + t / 255.0 * (hi - lo)
    m = white.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))   # 큐브·작은 구멍 메우기
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if white_desk:                                           # 책상 위 그림자·반사가 바구니에 가늘게 붙는 것을 떼어냄
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (51, 51)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > 0.08 * m.size and x + w / 2 < img.shape[1] * 0.55 and (best is None or a > st[best][4]):
            best = i
    return None if best is None else (lab == best)


def _fit_line(pts):
    """점들 -> (한 점, 방향). 튀는 점을 빼 가며 맞춤."""
    pts = np.float64(pts)
    for _ in range(3):
        vx, vy, x0, y0 = cv2.fitLine(np.float32(pts), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        d = np.abs((pts[:, 0] - x0) * vy - (pts[:, 1] - y0) * vx)
        keep = d < max(2.0, 2.0 * np.median(d))
        if keep.sum() < 10 or keep.all():
            break
        pts = pts[keep]
    return np.array([x0, y0]), np.array([vx, vy])


def _cross(l1, l2):
    (p, d), (q, e) = l1, l2
    t = np.linalg.solve(np.array([d, -e]).T, q - p)
    return p + t[0] * d


def rim_edges(img):
    """흰 바구니 덩어리의 오른쪽·위·아래 가장자리 직선 (화소). 로봇 쪽 두 벽(오른쪽, 아래)은 구멍이 없어 또렷하다.
    -> dict(right, top, bottom) 각 (점, 방향). bottom 은 화면 밖으로 잘리면 None."""
    m = _mask(img)
    if m is None:
        return None
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    hgt, wid = y1 - y0, x1 - x0
    rows = range(int(y0 + 0.2 * hgt), int(y0 + 0.8 * hgt), 3)
    right = _fit_line([(np.where(m[r])[0].max(), r) for r in rows if m[r].any()])
    xr = right[0][0]
    cols = range(int(xr - 0.75 * min(wid, 200)), int(xr - 0.15 * min(wid, 200)), 3)      # 오른쪽 벽에 가까운 쪽 (왼쪽은 화면 밖일 수 있음)
    top = _fit_line([(c, np.where(m[:, c])[0].min()) for c in cols if m[:, c].any()])
    bpts = [(c, np.where(m[:, c])[0].max()) for c in cols if m[:, c].any()]
    bpts = [q for q in bpts if q[1] < img.shape[0] - 4]
    bottom = _fit_line(bpts) if len(bpts) >= 15 else None
    return dict(right=right, top=top, bottom=bottom)


def detect_rim(img, H, size=(0.435, 0.29), inset=0.008, mag=None, measure=True):
    """-> dict(rim_xy=[4점: 로봇쪽-오른쪽, 먼쪽-오른쪽, 먼쪽-왼쪽, 로봇쪽-왼쪽] (테두리 안쪽 선, 로봇 좌표), mag, px) 또는 None

    좌표 변환 H 는 바구니 바닥 높이 기준이라 9cm 위 테두리는 바깥으로 벌어져 보인다. 오른쪽 벽의 보이는 길이 / 실제 길이로
    그 배율(mag)을 재고(위·아래 모서리가 다 보일 때), 화면 중심 아래 점을 기준으로 되돌린다.
    measure=False: 재지 않고 받은 mag(저장값)를 쓴다."""
    e = rim_edges(img)
    if e is None:
        return None
    long_, short_ = max(size), min(size)
    tr = _cross(e["right"], e["top"])
    a_tr = _proj(H, [tr])[0]
    d = _proj(H, [e["right"][0] + 50 * e["right"][1]])[0] - _proj(H, [e["right"][0]])[0]
    d /= np.linalg.norm(d)
    if d[0] > 0:                                             # 오른쪽 벽 방향: 먼 쪽 -> 로봇 쪽 (x 가 줄어드는 방향)
        d = -d
    m_meas = None
    if measure and e["bottom"] is not None:
        a_br = _proj(H, [_cross(e["right"], e["bottom"])])[0]
        m_meas = float(np.linalg.norm(a_tr - a_br) / long_)
        if not 1.02 < m_meas < 1.35:
            m_meas = None
    mag = m_meas or mag
    if mag is None:
        return None
    nadir = _proj(H, [[img.shape[1] / 2, img.shape[0] / 2]])[0]       # 카메라 바로 아래 (화면 중심으로 근사)
    far_r = nadir + (a_tr - nadir) / mag                     # 먼 쪽-오른쪽 꼭짓점 (실제 위치)
    near_r = far_r + d * long_
    n = np.array([-d[1], d[0]])
    if n[1] < 0:                                             # 바구니 안쪽 = 로봇 왼쪽(+y)
        n = -n
    rim = np.array([near_r, far_r, far_r + n * short_, near_r + n * short_])
    ctr = rim.mean(0)
    rim_in = rim + np.sign(ctr - rim) * 0 + (ctr - rim) / np.linalg.norm(ctr - rim, axis=1, keepdims=True) * inset * np.sqrt(2)
    return dict(rim_xy=rim_in.tolist(), mag=float(mag), mag_measured=m_meas is not None, px_tr=tr.tolist(), nadir=nadir.tolist())


def floor_roi_px(rim_xy, H, taper=0.02):
    """테두리(로봇 좌표) -> 큐브를 찾을 바닥 영역 (화소). 바닥은 테두리보다 taper 만큼 안쪽."""
    rim = np.float64(rim_xy)
    ctr = rim.mean(0)
    fl = rim + (ctr - rim) / np.linalg.norm(ctr - rim, axis=1, keepdims=True) * taper * np.sqrt(2)
    return _proj(np.linalg.inv(H), fl).round().astype(int).tolist()


def draw(img, r):
    vis = img.copy()
    H = np.load(site_paths.P("H.npy"))
    nad, rim = np.float64(r["nadir"]), np.float64(r["rim_xy"])
    top_px = _proj(np.linalg.inv(H), nad + (rim - nad) * r["mag"])          # 테두리 높이에서 보이는 자리
    cv2.polylines(vis, [np.int32(top_px)], True, (0, 0, 255), 2)
    cv2.polylines(vis, [np.int32(floor_roi_px(rim, H))], True, (0, 255, 0), 1)
    return vis


if __name__ == "__main__":
    import yaml
    from camera import Camera
    cfg = yaml.safe_load(open(site_paths.P("config.yaml")))
    cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"])
    img = cam.read()
    cam.release()
    r = detect_rim(img, np.load(site_paths.P("H.npy")), tuple((cfg.get("geometry") or {}).get("basket_size", (0.435, 0.29))))
    print(r)
    if r:
        (HERE / "logs" / "img").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(HERE / "logs" / "img" / "basket_rim.jpg"), draw(img, r))
