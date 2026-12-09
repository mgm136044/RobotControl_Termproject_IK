"""YOLO 큐브 검출 학습 -> ONNX(/CoreML) 내보내기 -> 이 맥에서 추론 시간 측정.

  python tools/train_yolo.py --data datasets/cubes/cubes.yaml --model yolo26n.pt --epochs 60 \
      --project runs/cubes --out models/cubes_yolo.onnx

- 모델: yolo26n.pt (기본, NMS 없는 end-to-end 출력) 또는 yolo11n.pt. 처음 실행 때 ultralytics 가 사전학습 가중치를 내려받음.
- 색이 곧 클래스이므로 색상(hue) 증강은 아주 작게 (hsv_h 0.01). 채도/밝기 증강은 크게.
- 큐브 회전은 상하/좌우 뒤집기 + 합성(make_train_aug.py) 으로. 회전 증강(degrees)은 박스가 헐거워져 기본 0.
- 결과: <project>/<name>/weights/best.pt, 같은 폴더에 best.onnx (입력 1x3x480x640 고정), --out 으로 복사.
- 가중치·runs·datasets 는 레포에 넣지 않는다 (.gitignore).
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def bench_onnx(onnx_path, images, n=40):
    import cv2
    import onnxruntime as ort

    from yolo_detect import letterbox
    res = {}
    imgs = [cv2.imread(f) for f in images[:10]] or [np.zeros((480, 640, 3), np.uint8)]
    for prov in (["CoreMLExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]):
        if prov[0] not in ort.get_available_providers():
            continue
        s = ort.InferenceSession(str(onnx_path), providers=prov)
        inp = s.get_inputs()[0]
        hw = tuple(int(v) for v in inp.shape[2:])
        xs = []
        for im in imgs:
            lb, _, _ = letterbox(im, hw)
            xs.append(lb[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        for x in xs[:3]:
            s.run(None, {inp.name: x})
        ts = []
        for i in range(n):
            t = time.perf_counter()
            s.run(None, {inp.name: xs[i % len(xs)]})
            ts.append((time.perf_counter() - t) * 1000)
        res[prov[0]] = dict(median_ms=round(float(np.median(ts)), 2), p95_ms=round(float(np.percentile(ts, 95)), 2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto", help="auto | mps | cpu")
    ap.add_argument("--project", default=str(ROOT / "runs" / "cubes"))
    ap.add_argument("--name", default=time.strftime("train_%m%d_%H%M"))
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--time-hours", type=float, default=0.0,
                    help="학습 시간 (0=없음). 주면 ultralytics 가 --epochs 대신 이 시간에 맞춰 epoch 수를 다시 정함")
    ap.add_argument("--hsv-h", type=float, default=0.01)
    ap.add_argument("--hsv-s", type=float, default=0.5)
    ap.add_argument("--hsv-v", type=float, default=0.4)
    ap.add_argument("--coreml", action="store_true", help="CoreML(.mlpackage) 도 내보내기")
    ap.add_argument("--out", default=str(ROOT / "models" / "cubes_yolo.onnx"), help="ONNX 복사 위치")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    from ultralytics import YOLO
    dev = a.device
    if dev == "auto":
        import torch
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(a.model)
    kw = dict(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=dev, project=a.project,
              name=a.name, patience=a.patience, workers=a.workers, exist_ok=True, plots=True, verbose=False,
              hsv_h=a.hsv_h, hsv_s=a.hsv_s, hsv_v=a.hsv_v, degrees=0.0, translate=0.1, scale=0.3,
              fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=max(1, a.epochs // 6), seed=0, deterministic=False)
    if a.time_hours > 0:
        kw["time"] = a.time_hours
    t0 = time.perf_counter()
    model.train(**kw)
    t_train = time.perf_counter() - t0
    run_dir = Path(a.project) / a.name
    best = run_dir / "weights" / "best.pt"
    print(f"\n학습 시간 {t_train / 60:.1f} 분 ({dev}), best: {best}")

    bm = YOLO(str(best))
    val = bm.val(data=a.data, imgsz=a.imgsz, device=dev, verbose=False, plots=False)
    metrics = dict(map50=float(val.box.map50), map50_95=float(val.box.map), precision=float(val.box.mp),
                   recall=float(val.box.mr))
    print("검증:", metrics)

    t1 = time.perf_counter()
    onnx_path = Path(bm.export(format="onnx", imgsz=[480, 640], simplify=True, dynamic=False, verbose=False))
    print(f"ONNX 내보내기 {time.perf_counter() - t1:.1f}s: {onnx_path}")
    ml_path = None
    if a.coreml:
        try:
            ml_path = bm.export(format="coreml", imgsz=[480, 640], nms=False, verbose=False)
            print("CoreML:", ml_path)
        except Exception as e:  # noqa: BLE001
            print("CoreML 내보내기 실패 (ONNX + CoreML EP 사용 권장):", e)
    import yaml
    dcfg = yaml.safe_load(open(a.data))
    vimgs = sorted(glob.glob(str(Path(dcfg["path"]) / dcfg["val"] / "*.png")))
    lat = bench_onnx(onnx_path, vimgs)
    print("ONNX 추론 시간 (이 기계):", lat)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, out)
    res_csv = run_dir / "results.csv"
    ran = max(0, len(res_csv.read_text().strip().splitlines()) - 1) if res_csv.exists() else None
    summary = dict(model=a.model, epochs_requested=a.epochs, epochs_ran=ran, time_hours=a.time_hours or None,
                   device=dev, train_minutes=round(t_train / 60, 2),
                   metrics=metrics, onnx=str(out), coreml=str(ml_path) if ml_path else None, onnx_latency=lat)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"-> {out}  (config.yaml detector.yolo.weights 에 이 경로)\n요약: {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
