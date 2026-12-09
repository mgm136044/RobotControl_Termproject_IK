"""실행 상황 실시간 화면.

  python live.py          # 창 띄우기 (run.py 와 따로 실행. q 종료)

run.py / wrist_servo.py 가 logs/live/ 에 최신 화면(top.jpg, wrist.jpg)과 상태(status.json)를 쓰고,
이 창이 0.1초마다 읽어 보여 준다. 카메라는 run.py 가 잡고 있으므로 화면은 촬영·추종 걸음마다 갱신된다.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DIR = HERE / "logs" / "live"


class Live:
    """run.py 쪽에서 쓰는 기록기. 실패해도 실행에 영향을 주지 않는다."""

    def __init__(self):
        DIR.mkdir(parents=True, exist_ok=True)
        self.state = dict(status="start", cube="", lines=[], results=[], t=time.time())
        self._flush()

    def _write(self, name, img):
        try:
            tmp = DIR / f".{name}.tmp.jpg"
            cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            os.replace(tmp, DIR / f"{name}.jpg")
        except Exception:  # noqa: BLE001
            pass

    def _flush(self):
        try:
            self.state["t"] = time.time()
            tmp = DIR / ".status.tmp"
            tmp.write_text(json.dumps(self.state))
            os.replace(tmp, DIR / "status.json")
        except Exception:  # noqa: BLE001
            pass

    def top(self, img):
        self._write("top", img)

    def wrist(self, img):
        self._write("wrist", img)

    def status(self, status=None, cube=None, line=None, result=None):
        if status is not None:
            self.state["status"] = status
        if cube is not None:
            self.state["cube"] = cube
        if line:
            self.state["lines"] = (self.state["lines"] + [line])[-7:]
        if result:
            self.state["results"] = (self.state["results"] + [result])[-8:]
        self._flush()


LIVE: Live | None = None


def get() -> Live:
    global LIVE
    if LIVE is None:
        LIVE = Live()
    return LIVE


def _txt(img, s, org, scale=0.55, col=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th)


def viewer():
    win = "IK live: top camera | wrist camera (q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 700)
    blank = np.zeros((480, 640, 3), np.uint8)
    while True:
        tiles = []
        for name, label in (("top", "TOP camera"), ("wrist", "WRIST camera")):
            im = cv2.imread(str(DIR / f"{name}.jpg"))
            im = blank.copy() if im is None else cv2.resize(im, (640, 480))
            _txt(im, label, (8, 470), 0.6, (0, 255, 255), 2)
            tiles.append(im)
        try:
            st = json.loads((DIR / "status.json").read_text())
        except Exception:  # noqa: BLE001
            st = dict(status="(waiting for run.py)", cube="", lines=[], results=[], t=0)
        panel = np.full((220, 1280, 3), 30, np.uint8)
        age = time.time() - st.get("t", 0)
        _txt(panel, f"STATE: {st['status']}   CUBE: {st['cube']}   (updated {age:.1f}s ago)", (10, 28), 0.75, (0, 255, 0) if age < 3 else (0, 165, 255), 2)
        for i, ln in enumerate(st.get("lines", [])[-7:]):
            _txt(panel, ln, (10, 58 + i * 23), 0.5)
        for i, r in enumerate(st.get("results", [])[-8:]):
            _txt(panel, r, (860, 58 + i * 20), 0.5, (0, 220, 0) if "OK" in r else (80, 80, 255))
        cv2.imshow(win, np.vstack([np.hstack(tiles), panel]))
        k = cv2.waitKey(100) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    viewer()
