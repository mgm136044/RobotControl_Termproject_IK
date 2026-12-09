"""검출기 선택 (config.yaml detector.backend: hsv | yolo | hybrid) + HSV 자동 대체.

  hsv    : 기존 HSV 색 분할 (기본값. 12/10 평가용)
  yolo   : YOLO 검출. 가중치가 없거나 로드/추론이 실패하면 HSV 로 자동 대체.
           검출 수가 부족하면(기대 개수보다 적고 HSV 가 더 많이 찾으면) 그 프레임은 HSV 결과 사용.
  hybrid : YOLO 결과 + YOLO 가 못 찾은 자리의 HSV 결과를 합침 (놓침 줄이기, 오검출은 늘 수 있음)

모든 검출기는 같은 형식 [dict(color, u, v, angle, area, box, score, src, ...)] 을 돌려준다.
"""
from __future__ import annotations

import time

from detect import dedupe_instances, detect_instances_px


class HSVDetector:
    name = "hsv"
    backend_desc = "hsv"

    def __init__(self, ccfg: dict):
        self.ccfg = ccfg
        self.last_ms = 0.0

    def detect_px(self, img) -> list[dict]:
        t = time.perf_counter()
        out = detect_instances_px(img, self.ccfg)
        self.last_ms = (time.perf_counter() - t) * 1000
        return out


def _inside_box(d, xyxy, pad=4.0):
    x1, y1, x2, y2 = xyxy
    return x1 - pad <= d["u"] <= x2 + pad and y1 - pad <= d["v"] <= y2 + pad


class Detector:
    """run.py 가 쓰는 검출기. detect_px(img, expect=None) -> (instances, 사용한 경로 문자열)."""

    def __init__(self, cfg: dict, ccfg: dict, verbose=True):
        dc = (cfg or {}).get("detector", {}) or {}
        self.requested = dc.get("backend", "hsv")
        self.fallback = dc.get("fallback", True)
        self.hsv = HSVDetector(ccfg)
        self.yolo = None
        self.backend = self.requested
        self.verbose = verbose
        if self.requested in ("yolo", "hybrid"):
            y = dc.get("yolo", {}) or {}
            try:
                from yolo_detect import YoloDetector
                self.yolo = YoloDetector(y.get("weights", "models/cubes_yolo.onnx"), runtime=y.get("runtime", "auto"),
                                         device=y.get("device", "auto"), onnx_provider=y.get("onnx_provider", "coreml"),
                                         conf=y.get("conf", 0.35), iou=y.get("iou", 0.5), imgsz=y.get("imgsz", 640),
                                         ccfg=ccfg, s_min=y.get("angle_s_min", 60))
                self._log(f"[detector] {self.requested} 사용: {self.yolo.backend_desc} ({self.yolo.path.name})")
            except Exception as e:  # noqa: BLE001
                if not self.fallback:
                    raise
                self._log(f"[detector] YOLO 준비 실패 -> HSV 로 대체: {e}")
                self.backend = "hsv"
        elif self.requested != "hsv":
            raise ValueError(f"detector.backend 는 hsv | yolo | hybrid : {self.requested}")
        self.last_ms = 0.0

    def _log(self, s):
        if self.verbose:
            print(s)

    def detect_px(self, img, expect: int | None = None):
        t = time.perf_counter()
        try:
            out, used = self._detect(img, expect)
        finally:
            self.last_ms = (time.perf_counter() - t) * 1000
        return out, used

    def _detect(self, img, expect):
        if self.backend == "hsv" or self.yolo is None:
            return self.hsv.detect_px(img), "hsv"
        try:
            y = dedupe_instances(self.yolo.detect_px(img))   # 한 큐브에 두 색 박스가 나오면 점수 큰 쪽만
        except Exception as e:  # noqa: BLE001
            if not self.fallback:
                raise
            self._log(f"[detector] YOLO 추론 실패 -> 이번 프레임 HSV: {e}")
            return self.hsv.detect_px(img), "hsv(fallback:error)"
        if self.backend == "hybrid":
            h = self.hsv.detect_px(img)
            extra = [d for d in h if not any(_inside_box(d, k["xyxy"]) for k in y)]
            return dedupe_instances(y + extra), f"hybrid(yolo {len(y)} + hsv {len(extra)})"
        need = max(1, int(expect)) if expect else 1
        if self.fallback and len(y) < need:
            h = self.hsv.detect_px(img)
            if len(h) > len(y):
                self._log(f"[detector] YOLO {len(y)}개 < 기대 {need}개, HSV {len(h)}개 -> 이번 프레임 HSV")
                return h, "hsv(fallback:count)"
        return y, "yolo"
