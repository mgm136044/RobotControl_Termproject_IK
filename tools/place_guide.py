"""바구니·A4 를 제자리에 놓도록 위 카메라 화면에 윤곽을 겹쳐 보여 준다 (팔은 움직이지 않음).

  python tools/place_guide.py

- 흰 선      = 바구니가 있던 자리 (지금 장소 colors.json 의 roi)
- 하늘색 선  = A4 를 놓을 자리. place_slots 가 이 안에 들어가도록 잡은 네모 (config 의 place_slots 는 바꾸지 않음)
- 노란 원    = 큐브를 놓을 자리 5곳 (place_slots)
- 초록 선    = 지금 화면에서 찾은 바구니 테두리. 못 찾으면 위에 빨간 글씨
- 큐브 표시  = 지금 검출된 큐브 (색, 로봇 좌표 cm)
- 키: q 종료, s 화면 저장 (logs/place_guide_*.png)
run.py / live_feed.py 와 동시에 쓸 수 없다 (카메라를 같이 못 엶).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import site_paths  # noqa: E402

A4 = (0.297, 0.210)          # 긴 변(로봇 정면 방향 x), 짧은 변(y)


def a4_rect(slots, margin_near=0.06):
    """place_slots 를 모두 담는 A4 네모 (로봇 좌표 네 꼭짓점). 로봇 쪽 가장자리는 가장 가까운 자리에서 margin_near 만큼 앞."""
    s = np.float64(slots)
    x0 = s[:, 0].min() - margin_near
    yc = (s[:, 1].min() + s[:, 1].max()) / 2
    return np.float64([[x0, yc + A4[1] / 2], [x0 + A4[0], yc + A4[1] / 2], [x0 + A4[0], yc - A4[1] / 2], [x0, yc - A4[1] / 2]])


def main():
    import basket_vision as bv
    import run
    from detect import load_colors

    cfg = yaml.safe_load(open(site_paths.P("config.yaml")))
    H = np.load(site_paths.P("H.npy"))
    Hi = np.linalg.inv(H)
    ccfg = load_colors()
    g = cfg.get("geometry") or {}
    bv.WHITE_DESK = bool(g.get("rim_white_desk"))
    slots = [tuple(s) for s in cfg["place_slots"]]
    rect = a4_rect(slots)
    to_px = lambda xy: cv2.perspectiveTransform(np.float64(xy).reshape(-1, 1, 2), Hi).reshape(-1, 2).round().astype(np.int32)
    rect_px, slot_px = to_px(rect), to_px(slots)
    print("A4 자리 (로봇 좌표 m):", " ".join(f"({p[0]:.3f},{p[1]:.3f})" for p in rect))

    src = cfg["camera"]["index"]
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"카메라 열기 실패: {src}")
    win = "place guide: white=basket  cyan=A4  yellow=place slots  (q quit, s save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 960)
    last, rim, dets, state = 0.0, None, {}, {}
    while True:
        ok, img = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        now = time.time()
        if now - last > 0.5:
            last = now
            try:
                rim = bv.detect_rim(img, H, tuple(g.get("basket_size", (0.435, 0.29))), inset=0.0, mag=g.get("rim_mag"))
            except Exception:  # noqa: BLE001
                rim = None
            c2 = ccfg
            if rim is not None:
                r_xy, nad = np.float64(rim["rim_xy"]), np.float64(rim["nadir"])
                top = to_px(nad + (r_xy - nad) * rim["mag"])
                c2 = dict(ccfg, roi=top.tolist(), floor_roi=bv.floor_roi_px(r_xy, H, taper=0.012))
                state = dict(rim_px=top, rim_xy=r_xy)
            else:
                state = {}
            try:
                dets, _ = run.find_cubes(img, H, c2)
            except Exception:  # noqa: BLE001
                dets = {}
        vis = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        P2 = lambda p: (np.int32(p) * 2).reshape(-1, 1, 2)
        if ccfg.get("roi"):
            cv2.polylines(vis, [P2(ccfg["roi"])], True, (255, 255, 255), 2)
            cv2.putText(vis, "basket", tuple(int(v) for v in (np.int32(ccfg["roi"][0]) * 2 + (6, 24))), 0, 0.7, (255, 255, 255), 2)
        cv2.polylines(vis, [P2(rect_px)], True, (255, 220, 0), 2)
        cv2.putText(vis, "A4", tuple(int(v) for v in (rect_px[1] * 2 + (6, 24))), 0, 0.7, (255, 220, 0), 2)
        for i, p in enumerate(slot_px):
            cv2.circle(vis, tuple(int(v) for v in p * 2), 14, (0, 230, 255), 2)
            cv2.putText(vis, str(i + 1), tuple(int(v) for v in (p * 2 + (-5, 6))), 0, 0.5, (0, 230, 255), 1)
        if state:
            cv2.polylines(vis, [P2(state["rim_px"])], True, (0, 255, 0), 2)
            cv2.putText(vis, "basket rim: found", (20, 36), 0, 0.9, (0, 255, 0), 2)
        else:
            cv2.putText(vis, "basket rim: NOT found", (20, 36), 0, 0.9, (0, 0, 255), 2)
        cv2.putText(vis, f"cubes: {len(dets)}  " + " ".join(dets), (20, 72), 0, 0.9, (0, 255, 0) if len(dets) >= 5 else (0, 200, 255), 2)
        for c, (x, y, yaw) in dets.items():
            p = to_px([[x, y]])[0] * 2
            cv2.circle(vis, tuple(int(v) for v in p), 6, (0, 0, 0), -1)
            cv2.putText(vis, f"{c} ({x * 100:.0f},{y * 100:.0f})", tuple(int(v) for v in (p + (10, -8))), 0, 0.55, (0, 0, 0), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            d = HERE / "logs"
            d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / f"place_guide_{time.strftime('%H%M%S')}.png"), vis)
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
