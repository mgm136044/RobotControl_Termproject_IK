"""OpenCV 카메라 (항상 최신 프레임을 받도록 버퍼 비우기)."""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "1")   # 카메라가 끊겼을 때 read() 가 10초씩 막히지 않게 (초)

import cv2  # noqa: E402


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, exposure=None, autofocus_off=True):
        self._args = (index, width, height, fps, exposure, autofocus_off)
        self.stale = False
        self.cap = self._open(warm=10)
        if self.cap is None:
            raise RuntimeError(f"카메라 {index} 열기 실패")
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[camera] {index} 열림: {w}x{h}")

    def _open(self, warm=10):
        index, width, height, fps, exposure, autofocus_off = self._args
        src = int(index) if str(index).isdigit() else index   # 숫자 또는 /dev/video* 경로
        # 리눅스는 V4L2, 맥은 기본 백엔드(AVFoundation). 맥에서 노출/자동초점 설정은 대개 적용되지 않음 (미검증)
        cap = cv2.VideoCapture(src) if sys.platform == "darwin" else cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if autofocus_off:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if exposure is not None:      # 노출 고정 (V4L2: 1=manual)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
        for _ in range(warm):         # 자동 노출/화이트밸런스 안정화
            cap.read()
        return cap

    def _reopen(self):
        """USB 가 끊겼다 다시 붙으면 열어 둔 장치는 죽은 채로 남는다 (12/09 연구실: 벽에 부딪힌 뒤 손목 카메라) -> 새로 열고 읽기 스레드를 바꿈.
        성공하면 True. 옛 스레드는 막혀 있던 read() 가 끝나면 스스로 끝난다."""
        now = time.monotonic()
        if now - getattr(self, "_last_reopen", 0.0) < 1.0:
            return False
        self._last_reopen = now
        cap = self._open(warm=3)
        if cap is None:
            return False
        print(f"[camera] {self._args[0]} 다시 연결함")
        self.cap = cap
        self._gen += 1
        self._start_thread()
        return True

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

        self._gen = 0
        self._start_thread()

    def _start_thread(self):
        import threading
        gen, cap = self._gen, self.cap

        def loop():
            while self._run and self._gen == gen:
                ok, img = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                if self._gen != gen:
                    break
                with self._cond:
                    self._latest, self._t = img, time.monotonic()
                    self._cond.notify_all()
                if self._pub is not None:
                    self._pub.put(img)
            if self._gen != gen:                             # 교체된 옛 장치는 여기서 닫음
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass

        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()

    def peek(self):
        """기다리지 않고 지금 가진 최신 프레임 (스트림 모드). 스트림이 아니면 read()."""
        if getattr(self, "_run", False) and getattr(self, "_latest", None) is not None:
            with self._cond:
                return self._latest.copy()
        return self.read()

    def read(self, flush=3):
        """버퍼에 쌓인 이전 프레임을 버리고 최신 프레임 반환."""
        if getattr(self, "_run", False):
            t0 = time.monotonic() + 0.035                  # 노출 시간만큼 뒤에 찍힌 프레임
            with self._cond:
                fresh = self._cond.wait_for(lambda: self._t >= t0, timeout=1.0)
                if not fresh and self._latest is None:
                    raise RuntimeError("카메라 프레임 읽기 실패")
                self.stale = not fresh                       # True: 1초 동안 새 프레임이 안 와서 옛 화면을 돌려줌 (USB 끊김 등)
            if self.stale and self._reopen():                # 다시 연결되면 새 화면을 한 번 더 기다림
                t1 = time.monotonic()
                with self._cond:
                    self.stale = not self._cond.wait_for(lambda: self._t >= t1, timeout=1.5)
            with self._cond:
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
