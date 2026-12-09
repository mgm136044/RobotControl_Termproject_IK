"""색별 HSV 범위 보정 -> colors.json

사용법
  python calib_hsv.py --cam 0                  # 고정 카메라 실시간 조정
  python calib_hsv.py --image a.jpg            # 저장된 사진으로 조정 (로봇 없어도 됨)
  python calib_hsv.py --check "data/hsv_imgs/*.jpg" [--show]   # 일괄 검증 (5색 모두 검출?)

키 (조정 모드)
  1~5 : 색 선택 (빨 주 노 초 파)     좌클릭 : 그 픽셀 HSV 로 현재 색 범위 자동 설정
  r   : ROI(바구니 안쪽, 테두리 포함) 4점 클릭 시작     x : ROI 삭제
  f   : 바닥 ROI(floor_roi: 바구니 '바닥' 네 구석) 4점 클릭 -> 중심이 바닥 밖인 덩어리(벽 구멍 등) 제외   g : 바닥 ROI 삭제
  c   : 현재 프레임을 data/hsv_imgs/ 에 저장 (나중에 --check 용)
  s   : colors.json 저장           q/ESC : 종료(저장 안 함)
  빨강은 Hmin > Hmax 로 두면 0/180 양쪽 범위를 합쳐서 사용.
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import cv2
import numpy as np

import site_paths
from detect import COLOR_ORDER, DRAW_BGR, color_mask, detect_pixels, draw, load_colors, roi_mask, save_colors

HERE = Path(__file__).resolve().parent
COLORS_PATH = site_paths.P("colors.json")
IMG_DIR = site_paths.D("data/hsv_imgs")

DEFAULT = {
    "colors": {
        # 12/08 실물 탑뷰 30장 기준 (빨 H≈0-1, 주 H≈18, 노 H≈27, 초 H≈40, 파 H≈105, 로봇몸체 H≈125-129)
        "red": {"lo": [168, 110, 60], "hi": [6, 255, 255]},
        "orange": {"lo": [9, 130, 120], "hi": [22, 255, 255]},
        "yellow": {"lo": [23, 110, 120], "hi": [34, 255, 255]},
        "green": {"lo": [35, 70, 50], "hi": [85, 255, 255]},
        "blue": {"lo": [95, 110, 50], "hi": [118, 255, 255]},
    },
    "roi": None,
    "min_area": 150,
    "max_area": 5000,
}
TB = ["Hmin", "Hmax", "Smin", "Smax", "Vmin", "Vmax"]
TB_MAX = [179, 179, 255, 255, 255, 255]


def load_or_default():
    if COLORS_PATH.exists():
        c = load_colors(COLORS_PATH)
        for k, v in DEFAULT.items():
            c.setdefault(k, v)
        return c
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT.items()}


def check_mode(pattern, show):
    ccfg = load_colors(COLORS_PATH)
    files = sorted(glob.glob(pattern))
    if not files:
        print("이미지 없음:", pattern)
        return
    n_ok = 0
    miss_cnt = {c: 0 for c in COLOR_ORDER}
    for f in files:
        img = cv2.imread(f)
        t = time.perf_counter()
        px = detect_pixels(img, ccfg)
        dt = (time.perf_counter() - t) * 1000
        miss = [c for c in COLOR_ORDER if c not in px]
        for c in miss:
            miss_cnt[c] += 1
        n_ok += not miss
        print(f"{'OK  ' if not miss else 'FAIL'} {Path(f).name}  {len(px)}/5  {dt:.1f}ms"
              + (f"  미검출: {','.join(miss)}" if miss else ""))
        if show:
            cv2.imshow("check", draw(img, px, ccfg.get("roi")))
            if cv2.waitKey(0) & 0xFF in (ord("q"), 27):
                break
    print(f"\n전체 {n_ok}/{len(files)} 장 5색 모두 검출. 색별 실패 횟수: {miss_cnt}")


def tune_mode(args):
    ccfg = load_or_default()
    cam = None
    if args.image:
        still = cv2.imread(args.image)
        assert still is not None, args.image
    else:
        from camera import Camera
        cam = Camera(args.cam, args.width, args.height)

    state = {"color": "red", "roi_pts": None, "frame": None, "roi_key": "roi"}
    win = "calib_hsv"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def set_tb(name):
        r = ccfg["colors"][name]
        vals = [r["lo"][0], r["hi"][0], r["lo"][1], r["hi"][1], r["lo"][2], r["hi"][2]]
        for t, v in zip(TB, vals):
            cv2.setTrackbarPos(t, win, int(v))

    def get_tb():
        v = [cv2.getTrackbarPos(t, win) for t in TB]
        return {"lo": [v[0], v[2], v[4]], "hi": [v[1], v[3], v[5]]}

    for t, mx in zip(TB, TB_MAX):
        cv2.createTrackbar(t, win, 0, mx, lambda _x: None)
    set_tb("red")

    def on_mouse(ev, x, y, _f, _p):
        if ev != cv2.EVENT_LBUTTONDOWN or state["frame"] is None:
            return
        fw = state["frame"].shape[1]
        if x >= fw:          # 오른쪽(마스크) 화면 클릭 -> 왼쪽 좌표로
            x -= fw
        if state["roi_pts"] is not None:
            state["roi_pts"].append([int(x), int(y)])
            print("ROI 점", len(state["roi_pts"]), (x, y))
            if len(state["roi_pts"]) == 4:
                ccfg[state["roi_key"]] = state["roi_pts"]
                state["roi_pts"] = None
                print(f"{state['roi_key']} 설정 완료")
            return
        hsv = cv2.cvtColor(cv2.GaussianBlur(state["frame"], (5, 5), 0), cv2.COLOR_BGR2HSV)
        patch = hsv[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3)
        h, s, v = np.median(patch, axis=0).astype(int)
        lo_h, hi_h = (h - 8) % 180, (h + 8) % 180
        ccfg["colors"][state["color"]] = {"lo": [int(lo_h), max(40, s - 70), max(30, v - 80)],
                                          "hi": [int(hi_h), 255, 255]}
        set_tb(state["color"])
        print(f"{state['color']}: 클릭 HSV=({h},{s},{v}) -> {ccfg['colors'][state['color']]}")

    cv2.setMouseCallback(win, on_mouse)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    print(__doc__)

    while True:
        frame = still.copy() if cam is None else cam.read(flush=1)
        state["frame"] = frame
        ccfg["colors"][state["color"]] = get_tb()
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        r = ccfg["colors"][state["color"]]
        m = color_mask(hsv, r["lo"], r["hi"]) & roi_mask(frame.shape, ccfg.get("roi"))
        px = detect_pixels(frame, ccfg)
        vis = draw(frame, px, ccfg.get("roi"))
        if ccfg.get("floor_roi"):
            cv2.polylines(vis, [np.array(ccfg["floor_roi"], np.int32)], True, (255, 0, 255), 1)
        if state["roi_pts"]:
            for p in state["roi_pts"]:
                cv2.circle(vis, tuple(p), 5, (255, 255, 255), -1)
        missing = [c for c in COLOR_ORDER if c not in px]
        msg = f"[{state['color']}]  detected {len(px)}/5" + (f"  missing: {','.join(missing)}" if missing else "")
        if state["roi_pts"] is not None:
            msg += f"  | ROI click {len(state['roi_pts']) + 1}/4"
        cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, DRAW_BGR[state["color"]], 2)
        mask_bgr = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        cv2.imshow(win, np.hstack([vis, mask_bgr]))
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if ord("1") <= k <= ord("5"):
            state["color"] = COLOR_ORDER[k - ord("1")]
            set_tb(state["color"])
        elif k == ord("r"):
            state["roi_pts"], state["roi_key"] = [], "roi"
            print("ROI: 바구니 안쪽 4 모서리를 순서대로 클릭")
        elif k == ord("f"):
            state["roi_pts"], state["roi_key"] = [], "floor_roi"
            print("바닥 ROI: 바구니 '바닥' 4 모서리(벽이 시작되는 선)를 순서대로 클릭")
        elif k == ord("g"):
            ccfg.pop("floor_roi", None)
        elif k == ord("x"):
            ccfg["roi"] = None
        elif k == ord("c"):
            p = IMG_DIR / f"{time.strftime('%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(p), frame)
            print("저장:", p)
        elif k == ord("s"):
            save_colors(ccfg, COLORS_PATH)
            print("colors.json 저장 완료")
    if cam:
        cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="0")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--image")
    ap.add_argument("--check")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if a.check:
        check_mode(a.check, a.show)
    else:
        tune_mode(a)
