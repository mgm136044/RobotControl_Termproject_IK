"""OpenCV 카메라 (항상 최신 프레임을 받도록 버퍼 비우기)."""
from __future__ import annotations

import sys
import time

import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, exposure=None, autofocus_off=True):
        src = int(index) if str(index).isdigit() else index   # 숫자 또는 /dev/video* 경로
        # 리눅스는 V4L2, 맥은 기본 백엔드(AVFoundation). 맥에서 노출/자동초점 설정은 대개 적용되지 않음 (미검증)
        self.cap = cv2.VideoCapture(src) if sys.platform == "darwin" else cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"카메라 {index} 열기 실패")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if autofocus_off:
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if exposure is not None:      # 노출 고정 (V4L2: 1=manual)
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
        for _ in range(10):           # 자동 노출/화이트밸런스 안정화
            self.cap.read()
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[camera] {index} 열림: {w}x{h}")

    def start_stream(self, publish=None):
        """뒤에서 계속 읽기 시작. read() 는 '호출한 뒤에 찍힌' 프레임을 바로 돌려준다 (버퍼 비우기 불필요).
        publish 이름을 주면 프레임을 공유 메모리(live.py 의 실시간 창)에도 쓴다."""
        import threading
        self._latest, self._t, self._run = None, 0.0, True
        self._cond = threading.Condition()
        self._pub = None
        if publish:
            try:
                import live
                self._pub = live.FramePub(publish)
            except Exception as e:  # noqa: BLE001
                print(f"[camera] 실시간 창 공유 실패(무시): {e}")

        def loop():
            while self._run:
                ok, img = self.cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                with self._cond:
                    self._latest, self._t = img, time.monotonic()
                    self._cond.notify_all()
                if self._pub is not None:
                    self._pub.put(img)

        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()

    def read(self, flush=3):
        """버퍼에 쌓인 이전 프레임을 버리고 최신 프레임 반환."""
        if getattr(self, "_run", False):
            t0 = time.monotonic() + 0.035                  # 노출 시간만큼 뒤에 찍힌 프레임
            with self._cond:
                fresh = self._cond.wait_for(lambda: self._t >= t0, timeout=1.0)
                if not fresh and self._latest is None:
                    raise RuntimeError("카메라 프레임 읽기 실패")
                self.stale = not fresh                       # True: 1초 동안 새 프레임이 안 와서 옛 화면을 돌려줌 (USB 끊김 등)
                return self._latest.copy()
        for _ in range(flush):
            self.cap.grab()
        ok, img = self.cap.read()
        if not ok:
            time.sleep(0.05)
            ok, img = self.cap.read()
            if not ok:
                raise RuntimeError("카메라 프레임 읽기 실패")
        return img

    def release(self):
        if getattr(self, "_run", False):
            self._run = False
            self._th.join(timeout=1.0)
        self.cap.release()
