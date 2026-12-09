"""HSV vs YOLO 비교 (라벨이 있는 사진 + 조명 변화를 입힌 사본).

  python tools/eval_detectors.py --images "datasets/cubes/images/val/*.png" --weights models/cubes_yolo.onnx \
      --json runs/eval.json

라벨: 같은 이름의 labels/.../*.txt (YOLO 형식). 지표 (조건 x 검출기)
  found     : 라벨 큐브 중 검출 중심이 그 박스 안에 들어온 비율 (색 무관 -> 집을 수 있는지)
  color_ok  : 그중 색까지 맞은 비율 (순서 자유라 집기에는 필수 아님)
  fp        : 라벨 박스 어디에도 안 들어간 검출 수 (사진당 평균)
  err_px    : 검출 중심과 라벨 박스 중심 거리 중앙값
  ms        : 검출 시간 중앙값 (YOLO 는 박스 안 각도 계산 포함)
주의: 라벨이 HSV 자동 라벨이면 'orig' 조건의 HSV 는 정의상 만점이다. 조명 변화 조건만 의미가 있다.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from detect import COLOR_ORDER, load_colors  # noqa: E402
from detector import HSVDetector  # noqa: E402
from synth import color_jitter  # noqa: E402

CONDITIONS = {
    "orig": {}, "dark_0.6": dict(gain=0.6), "bright_1.3": dict(gain=1.3),
    "warm10": dict(wb=(0.9, 1, 1.1)), "warm20": dict(wb=(0.8, 1, 1.2)),
    "cool10": dict(wb=(1.1, 1, 0.9)), "cool20": dict(wb=(1.2, 1, 0.8)),
    "desat0.7": dict(sat=0.7), "desat0.5": dict(sat=0.5),
}


def load_labels(img_path, W, H):
    p = Path(img_path)
    lab = p.parent.parent.parent / "labels" / p.parent.name / f"{p.stem}.txt"
    out = []
    if lab.exists():
        for ln in lab.read_text().split("\n"):
            if ln.strip():
                c, cx, cy, w, h = ln.split()
                cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                out.append((COLOR_ORDER[int(c)], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def score(dets, gts, pad=3.0):
    used, found, color_ok, errs = set(), 0, 0, []
    for c, x1, y1, x2, y2 in gts:
        cand = [(np.hypot(d["u"] - (x1 + x2) / 2, d["v"] - (y1 + y2) / 2), i) for i, d in enumerate(dets)
                if i not in used and x1 - pad <= d["u"] <= x2 + pad and y1 - pad <= d["v"] <= y2 + pad]
        if cand:
            e, i = min(cand)
            used.add(i)
            found += 1
            color_ok += dets[i]["color"] == c
            errs.append(e)
    return found, color_ok, len(dets) - len(used), errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--runtime", default="auto")
    ap.add_argument("--provider", default="coreml")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    ccfg = load_colors()
    files = sorted(glob.glob(a.images))
    dets = {"hsv": HSVDetector(ccfg)}
    if a.weights:
        from yolo_detect import YoloDetector
        dets["yolo"] = YoloDetector(a.weights, a.runtime, "auto", a.provider, a.conf, ccfg=ccfg)
        print("yolo backend:", dets["yolo"].backend_desc)
    res = {}
    for cond in a.conditions.split(","):
        kw = CONDITIONS[cond]
        for name, det in dets.items():
            tot = f = co = fp = 0
            errs, ms = [], []
            for fpath in files:
                img = cv2.imread(fpath)
                H, W = img.shape[:2]
                gts = load_labels(fpath, W, H)
                im = color_jitter(img, **kw) if kw else img
                t = time.perf_counter()
                out = det.detect_px(im)
                ms.append((time.perf_counter() - t) * 1000)
                a1, a2, a3, e = score(out, gts)
                tot += len(gts)
                f += a1
                co += a2
                fp += a3
                errs += e
            res.setdefault(cond, {})[name] = dict(
                n_img=len(files), n_cubes=tot, found=round(f / max(tot, 1), 3), color_ok=round(co / max(tot, 1), 3),
                fp_per_img=round(fp / max(len(files), 1), 2),
                err_px=round(float(np.median(errs)), 2) if errs else None, ms=round(float(np.median(ms)), 2))
            r = res[cond][name]
            print(f"{cond:11s} {name:5s} found {r['found']:.2f}  color {r['color_ok']:.2f}  fp/img {r['fp_per_img']:.2f}"
                  f"  err {r['err_px']}px  {r['ms']}ms")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
