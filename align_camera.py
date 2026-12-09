"""위 카메라를 예전 위치로 되돌리기: 기준 사진의 윤곽선을 실시간 화면에 겹쳐 보여 준다.

  python align_camera.py [--ref data/ref_top_20261208.png] [--cam /dev/cam_top]

- 초록 선 = 기준 사진의 윤곽 (책상 이음선, 로봇 베이스, 뒤쪽 물건처럼 안 움직이는 것에 맞춘다.
  바구니·A4·큐브는 옮겨졌을 수 있으니 맞추는 기준으로 쓰지 않는다)
- 위쪽 숫자 = 화면 네 구석이 기준에서 어긋난 정도(px). 화살표 = 지금 화면 속 물체를 옮겨야 할 방향.
  3px 아래면 초록색 "OK".
- 키: q 종료, e 윤곽선만/사진 반투명 겹침 전환, s 현재 화면 저장(logs/align_*.png)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def fixed_mask(shape, roi=None):
    """안 움직이는 배경만 쓰도록 바구니(roi)와 A4(흰 종이) 쪽을 뺀 마스크."""
    m = np.full(shape[:2], 255, np.uint8)
    if roi is not None:
        cv2.fillPoly(m, [cv2.convexHull(np.int32(roi))], 0)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(HERE / "data" / "ref_top_20261208.png"))
    ap.add_argument("--cam", default="/dev/cam_top")
    a = ap.parse_args()

    ref = cv2.imread(a.ref)
    if ref is None:
        raise SystemExit(f"기준 사진 없음: {a.ref}")
    g_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(g_ref, (5, 5), 0), 40, 110), np.ones((2, 2), np.uint8))
    hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 50) & (hsv[..., 2] > 150)).astype(np.uint8) * 255      # 바구니·A4 (옮겨질 수 있음)
    mask_ref = cv2.erode(255 - white, np.ones((15, 15), np.uint8))
    orb = cv2.ORB_create(2500)
    k_ref, d_ref = orb.detectAndCompute(g_ref, mask_ref)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    src = int(a.cam) if a.cam.isdigit() else a.cam
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ref.shape[1])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ref.shape[0])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"카메라 열기 실패: {a.cam}")

    win = "align camera: green = reference (q quit, e edges/blend, s save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 960)
    h, w = ref.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]]).reshape(-1, 1, 2)
    blend, last, info = False, 0.0, None
    while True:
        ok, img = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        now = time.time()
        if now - last > 0.3:                       # 어긋남 추정 (초당 3번)
            last = now
            k, d = orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
            info = None
            if d is not None and len(k) > 30:
                m = sorted(bf.match(d_ref, d), key=lambda x: x.distance)[:400]
                if len(m) >= 20:
                    p1 = np.float32([k_ref[x.queryIdx].pt for x in m])
                    p2 = np.float32([k[x.trainIdx].pt for x in m])
                    Hm, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
                    if Hm is not None and inl is not None and int(inl.sum()) >= 15:
                        moved = cv2.perspectiveTransform(corners, Hm).reshape(-1, 2)
                        d_px = moved - corners.reshape(-1, 2)          # 기준 -> 지금 위치
                        info = (float(np.linalg.norm(d_px[:4], axis=1).mean()), d_px, int(inl.sum()))
        vis = cv2.addWeighted(img, 0.5, ref, 0.5, 0) if blend else img.copy()
        vis[edges > 0] = (0, 255, 0)
        if info:
            err, d_px, n = info
            good = err < 3
            col = (0, 200, 0) if good else (0, 0, 255)
            txt = f"{'OK ' if good else ''}off {err:.1f}px  (center dx {d_px[4][0]:+.0f}, dy {d_px[4][1]:+.0f})  matches {n}"
            for (cx, cy), (dx, dy) in zip(corners.reshape(-1, 2), d_px):   # 지금 화면 내용이 가야 할 방향
                cx, cy = int(np.clip(cx, 40, w - 40)), int(np.clip(cy, 60, h - 40))
                if np.hypot(dx, dy) > 2:
                    cv2.arrowedLine(vis, (cx, cy), (int(cx - dx * 2), int(cy - dy * 2)), (0, 0, 255), 2, tipLength=0.3)
        else:
            col, txt = (0, 165, 255), "matching..."
        cv2.putText(vis, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(vis, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imshow(win, vis)
        key = cv2.waitKey(15) & 0xFF
        try:                                       # Qt 창은 X 로 닫으면 -1 대신 오류를 냄
            closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            closed = True
        if key in (ord("q"), 27) or closed:
            break
        if key == ord("e"):
            blend = not blend
        if key == ord("s"):
            (HERE / "logs").mkdir(exist_ok=True)
            p = HERE / "logs" / f"align_{time.strftime('%H%M%S')}.png"
            cv2.imwrite(str(p), img)
            print("저장:", p)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
