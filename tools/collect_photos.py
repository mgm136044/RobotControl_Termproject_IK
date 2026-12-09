"""평가 자리에서 위 카메라 사진 모으기 (YOLO 학습용). 로봇은 쓰지 않음.

  python tools/collect_photos.py --cam 0 --out datasets/raw/1215_site
키
  SPACE / c : 현재 프레임 저장           a : 자동 저장 켜기/끄기 (--interval 초마다)
  q / ESC   : 종료
화면 위쪽에 HSV 로 찾은 큐브 수가 표시된다 (자동 라벨이 될지 미리 보는 용도).

찍는 요령 (README 'YOLO 준비' 참고)
  - 배치를 매번 바꾼다: 벽에 붙은 큐브, 구석, 돌아간 큐브, 큐브끼리 붙은 것, 같은 색 여러 개(9개면)
  - 조명도 바꿔 본다: 천장등만 / 창가 / 그림자(손이나 팔이 일부 가림)
  - 팔이 바구니 위를 가리는 장면도 몇 장 (검출이 그때 어떻게 되는지 확인용)
  - 사진은 원본(640x480) PNG 로 저장. 레포에는 넣지 않음(.gitignore: datasets/)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from camera import Camera  # noqa: E402
from detect import detect_instances_px, draw_instances, load_colors  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="0")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", default=str(ROOT / "datasets" / "raw" / time.strftime("%m%d_%H%M")))
    ap.add_argument("--interval", type=float, default=1.0, help="자동 저장 간격 (s)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ccfg = load_colors()
    cam = Camera(a.cam, a.width, a.height)
    n = len(list(out.glob("*.png")))
    auto, last = False, 0.0
    print(__doc__)
    print("저장 위치:", out)
    try:
        while True:
            frame = cam.read(flush=1)
            ins = detect_instances_px(frame, ccfg)
            vis = draw_instances(frame, ins, ccfg)
            msg = f"saved {n}  HSV cubes {len(ins)}  auto {'ON' if auto else 'off'}"
            cv2.putText(vis, msg, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(vis, msg, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.imshow("collect", vis)
            k = cv2.waitKey(30) & 0xFF
            now = time.time()
            if k in (ord("q"), 27):
                break
            if k == ord("a"):
                auto = not auto
            if k in (ord(" "), ord("c")) or (auto and now - last >= a.interval):
                p = out / f"img_{time.strftime('%H%M%S')}_{n:04d}.png"
                cv2.imwrite(str(p), frame)          # 원본 저장 (그림 없이)
                n += 1
                last = now
                print("저장:", p.name, f"(HSV {len(ins)}개)")
    finally:
        cam.release()
        cv2.destroyAllWindows()
    print(f"총 {n}장: {out}")


if __name__ == "__main__":
    main()
