"""YOLO 큐브 검출기 (5클래스: red/orange/yellow/green/blue).

출력은 detect.detect_instances_px() 와 같은 형식의 dict 목록이라 run.py 는 검출기 종류를 몰라도 된다.
  dict(color, u, v, angle, area, box(4점), fill, score, src="yolo", xyxy, angle_src)

큐브 회전각: 일반 검출 박스(축 정렬) 안에서 '채도 마스크 + minAreaRect' 로 계산한다 (OBB 모델 아님).
  - 큐브는 90도 대칭이라 OBB 의 각도 회귀가 0/90 경계에서 불안정하고, 라벨도 회전 박스가 필요하다.
  - 흰 바구니 위 유색 큐브라 박스 안 채도 마스크가 깨끗하고, 집기에 필요한 정밀도(약 ±10도)는 충분하다.
  - 마스크가 실패하면 박스 중심 + 각도 0 (angle_src="bbox") 으로 대체한다.

추론 런타임 (config detector.yolo.runtime)
  torch : ultralytics + PyTorch (.pt).  device: mps(맥 GPU) | cpu | auto
  onnx  : onnxruntime (.onnx).  onnx_provider: coreml(맥 ANE/GPU) | cpu
  auto  : 확장자로 결정 (.onnx -> onnx, .pt/.mlpackage -> ultralytics)
M4 맥 실측(640x480, 사전학습 nano, 추론만): PyTorch MPS 약 9ms, ONNX+CoreML EP 약 4.8ms, ONNX CPU 약 11ms, PyTorch CPU 약 26ms.

CLI:  python yolo_detect.py --weights best.onnx img.png [--show]
"""
from __future__ import annotations

import ast
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from detect import COLOR_ORDER, in_floor

HERE = Path(__file__).resolve().parent


def _resolve(p) -> Path:
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else HERE / p


# ---------------------------------------------------------------- 박스 안 각도/중심 다듬기
def refine_in_box(img, xyxy, s_min=60, v_min=40, pad=4) -> dict:
    """박스 안 채도 마스크의 가장 큰 덩어리 -> 중심(모멘트), minAreaRect 각도/상자. 실패 시 박스 기반."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    a, b = max(0, int(x1) - pad), max(0, int(y1) - pad)
    c, d = min(w, int(math.ceil(x2)) + pad), min(h, int(math.ceil(y2)) + pad)
    box_area = max((x2 - x1) * (y2 - y1), 1.0)
    fallback = dict(u=(x1 + x2) / 2, v=(y1 + y2) / 2, angle=0.0, area=box_area,
                    box=[[x1, y2], [x1, y1], [x2, y1], [x2, y2]], fill=1.0, angle_src="bbox")
    if c - a < 4 or d - b < 4:
        return fallback
    hsv = cv2.cvtColor(img[b:d, a:c], cv2.COLOR_BGR2HSV)
    s = hsv[..., 1]
    thr, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((s >= max(s_min, thr)) & (hsv[..., 2] >= v_min)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return fallback
    cc = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cc)
    if area < 0.25 * box_area:
        return fallback
    cc = cc + np.array([[a, b]])
    (u, v), (rw, rh), ang = cv2.minAreaRect(cc)
    M = cv2.moments(cc)
    if M["m00"] > 0:
        u, v = M["m10"] / M["m00"], M["m01"] / M["m00"]
    return dict(u=float(u), v=float(v), angle=float(ang), area=float(area),
                box=cv2.boxPoints(((u, v), (rw, rh), ang)).tolist(),
                fill=float(area / max(rw * rh, 1)), angle_src="mask")


# ---------------------------------------------------------------- ONNX 후처리
def letterbox(img, new_hw, color=114):
    h, w = img.shape[:2]
    r = min(new_hw[0] / h, new_hw[1] / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    top, left = (new_hw[0] - nh) // 2, (new_hw[1] - nw) // 2
    out = np.full((new_hw[0], new_hw[1], 3), color, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if r != 1 else img
    return out, r, (left, top)


def decode_onnx_output(out, conf=0.35, iou=0.5, max_det=50):
    """ultralytics ONNX 출력 -> [(x1,y1,x2,y2,score,cls)] (입력 이미지 좌표, letterbox 미보정).
    - end-to-end (YOLO26 기본): (1, N, 6) = x1,y1,x2,y2,score,cls  (NMS 이미 적용)
    - 일반 (YOLO11 등):        (1, 4+nc, A) = cx,cy,w,h,cls점수...   -> 여기서 NMS (색 무관, 큐브는 겹치지 않음)"""
    out = np.asarray(out)
    if out.ndim == 3 and out.shape[2] == 6 and out.shape[1] > out.shape[2]:
        det = out[0]
        det = det[det[:, 4] >= conf]
        return [tuple(map(float, d[:5])) + (int(d[5]),) for d in det[:max_det]]
    p = out[0].T if out.shape[1] < out.shape[2] else out[0]          # (A, 4+nc)
    scores = p[:, 4:]
    cls = scores.argmax(1)
    sc = scores[np.arange(len(p)), cls]
    keep = sc >= conf
    p, cls, sc = p[keep], cls[keep], sc[keep]
    if not len(p):
        return []
    xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    boxes_xywh = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy]
    idx = cv2.dnn.NMSBoxes(boxes_xywh, sc.astype(float).tolist(), conf, iou)
    idx = np.array(idx).reshape(-1)[:max_det]
    return [tuple(map(float, xyxy[i])) + (float(sc[i]), int(cls[i])) for i in idx]


# ---------------------------------------------------------------- 검출기
class YoloDetector:
    name = "yolo"

    def __init__(self, weights, runtime="auto", device="auto", onnx_provider="coreml", conf=0.35, iou=0.5,
                 imgsz=640, ccfg: dict | None = None, s_min=60):
        self.path = _resolve(weights)
        if not self.path.exists():
            raise FileNotFoundError(f"YOLO 가중치 없음: {self.path}")
        self.conf, self.iou, self.imgsz, self.s_min = conf, iou, imgsz, s_min
        self.ccfg = ccfg or {}
        suf = self.path.suffix.lower()
        if runtime == "auto":
            runtime = "onnx" if suf == ".onnx" else "torch"
        self.runtime = runtime
        if runtime == "onnx":
            import onnxruntime as ort
            avail = ort.get_available_providers()
            provs = ["CPUExecutionProvider"]
            if onnx_provider == "coreml" and "CoreMLExecutionProvider" in avail:
                provs = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            self.sess = ort.InferenceSession(str(self.path), providers=provs)
            inp = self.sess.get_inputs()[0]
            self.in_name = inp.name
            shp = inp.shape
            self.in_hw = (int(shp[2]), int(shp[3])) if all(isinstance(v, int) for v in shp[2:]) else (imgsz, imgsz)
            meta = self.sess.get_modelmeta().custom_metadata_map
            names = ast.literal_eval(meta["names"]) if "names" in meta else dict(enumerate(COLOR_ORDER))
            self.names = {int(k): str(v) for k, v in names.items()}
            self.backend_desc = f"onnx:{self.sess.get_providers()[0]}"
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(self.path), task="detect")
            if device == "auto":
                try:
                    import torch
                    device = "mps" if torch.backends.mps.is_available() else "cpu"
                except Exception:  # noqa: BLE001
                    device = "cpu"
            self.device = device if suf == ".pt" else None
            self.names = {int(k): str(v) for k, v in self.model.names.items()}
            self.backend_desc = f"ultralytics:{suf[1:]}:{self.device or 'native'}"
        unknown = [n for n in self.names.values() if n not in COLOR_ORDER]
        if unknown:
            print(f"[yolo] 경고: 클래스 이름 {unknown} 은 색 이름이 아님 (그대로 color 로 사용)")
        self.last_ms = 0.0

    # 원시 박스 [(x1,y1,x2,y2,score,cls)] (원본 이미지 좌표)
    def boxes(self, img):
        if self.runtime == "onnx":
            lb, r, (dx, dy) = letterbox(img, self.in_hw)
            x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            out = self.sess.run(None, {self.in_name: x})[0]
            res = []
            for x1, y1, x2, y2, s, c in decode_onnx_output(out, self.conf, self.iou):
                res.append(((x1 - dx) / r, (y1 - dy) / r, (x2 - dx) / r, (y2 - dy) / r, s, c))
            return res
        kw = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False)
        if self.device:
            kw["device"] = self.device
        r = self.model.predict(img, **kw)[0]
        b = r.boxes
        if b is None or not len(b):
            return []
        xyxy, sc, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
        return [tuple(map(float, xyxy[i])) + (float(sc[i]), int(cl[i])) for i in range(len(xyxy))]

    def detect_px(self, img) -> list[dict]:
        t = time.perf_counter()
        out = []
        for x1, y1, x2, y2, s, c in self.boxes(img):
            d = refine_in_box(img, (x1, y1, x2, y2), s_min=self.s_min)
            if not in_floor(self.ccfg, d["u"], d["v"]):
                continue
            out.append(dict(color=self.names.get(c, str(c)), score=float(s), src="yolo",
                            xyxy=[x1, y1, x2, y2], **d))
        self.last_ms = (time.perf_counter() - t) * 1000
        return out


if __name__ == "__main__":
    import argparse

    from detect import draw_instances, load_colors
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--runtime", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--provider", default="coreml")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    det = YoloDetector(a.weights, a.runtime, a.device, a.provider, a.conf, ccfg=load_colors())
    print("backend:", det.backend_desc)
    for f in a.images:
        img = cv2.imread(f)
        if img is None:
            print("읽기 실패:", f)
            sys.exit(1)
        ins = det.detect_px(img)
        print(f"{Path(f).name}: {len(ins)}개 {det.last_ms:.1f}ms  " +
              ", ".join(f"{d['color']}({d['u']:.0f},{d['v']:.0f},{d['score']:.2f})" for d in ins))
        if a.show:
            cv2.imshow("yolo", draw_instances(img, ins, load_colors()))
            cv2.waitKey(0)
