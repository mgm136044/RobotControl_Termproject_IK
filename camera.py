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

    def read(self, flush=3):
        """버퍼에 쌓인 이전 프레임을 버리고 최신 프레임 반환."""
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
        self.cap.release()
