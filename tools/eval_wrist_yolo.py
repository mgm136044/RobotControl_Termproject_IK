"""Compare wrist YOLO models on the same labeled images (recall, precision, box size and center, color agreement).

  # 1) real autonomous-run frames from logs/video (wrist half of the recording) -> a labeled test set + review sheets
  python tools/eval_wrist_yolo.py make-video-set --videos logs/video --out datasets/wrist_runs_test --site lab
  # 2) look at datasets/wrist_runs_test/preview/sheet_*.jpg and list bad frame ids, then
  python tools/eval_wrist_yolo.py eval --set datasets/wrist_v3_shade:val --set datasets/wrist_v3_shade:val_shade \
      --set datasets/wrist_runs_test:test --reject datasets/wrist_runs_test/reject.txt \
      --model old=models/wrist_yolo.pt --model new=runs/wrist/v3_shade/weights/best.pt --out eval.json
  # 3) classroom-like check: fixed lighting conditions + replay of the servo's cube choice (pick_det, classroom
  #    hue boundaries, shade_fill and target). --model mask=mask is the robot without YOLO.
  IK_SITE=classroom python tools/eval_wrist_yolo.py eval --set datasets/wrist_class_runs_test:test \
      --reject datasets/wrist_class_runs_test/reject.txt --conditions orig,dark0.6,warm20,cool20,sat0.7,shade \
      --tracker --model mask=mask --model old=models/wrist_yolo.pt --model new=...

A label matches a detection when IoU >= 0.5 (greedy, highest confidence first). Detections use conf 0.4, the value
wrist_servo.WristDetector uses on the robot. Labels are HSV auto labels with fill_shade (see tools/wrist_shade.py),
so the numbers measure agreement with that convention, not human truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import wrist_shade as wsh  # noqa: E402

DEPLOY_CONF = 0.4
MATCH_IOU = 0.5
WRIST_PANEL = (640, 480)          # live.Recorder: [top | wrist] side by side, 56 px caption bar below
BATCH = 32
DARK_QUANTILE = 0.25
COLORS = ("red", "orange", "yellow", "green", "blue")


def set_site_hues(site: str | None) -> None:
    """Use the wrist hue boundaries of the site the frames came from (servo.hue_center / hue_edges)."""
    if not site or site == "classroom":
        return
    import yaml

    import wrist_servo as ws
    cfg = yaml.safe_load(open(ROOT / "sites" / site / "config.yaml"))
    sc = cfg.get("servo") or {}
    ws.set_hues(sc.get("hue_center"), sc.get("hue_edges"))


def make_video_set(videos: Path, out: Path, every: int, site: str | None, min_sharp: float) -> None:
    """Sample wrist panels from run videos, auto label them and write review sheets with frame ids."""
    set_site_hues(site)
    (out / "images" / "test").mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(exist_ok=True)
    meta = open(out / "meta.jsonl", "w")
    tiles, n = [], 0
    for vid in sorted(videos.glob("*.mp4")):
        cap = cv2.VideoCapture(str(vid))
        k = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            k += 1
            if k % every:
                continue
            w, h = WRIST_PANEL
            img = np.ascontiguousarray(frame[:h, w:2 * w])
            if img.shape[:2] != (h, w) or wsh.sharpness(img) < min_sharp or img.mean() < 20:
                continue
            labels = wsh.label_boxes(img)
            if not labels:
                continue
            fid = f"{n:04d}"
            cv2.imwrite(str(out / "images" / "test" / f"{fid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            meta.write(json.dumps(dict(file=f"images/test/{fid}.jpg", split="test", id=fid, source=vid.name, frame=k,
                                       labels=labels)) + "\n")
            vis = wsh.draw_boxes(img, labels)
            cv2.putText(vis, fid, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)
            tiles.append(vis)
            n += 1
        cap.release()
    meta.close()
    for i in range(0, len(tiles), 20):
        cv2.imwrite(str(out / "preview" / f"sheet_{i // 20:02d}.jpg"), wsh.contact_sheet(tiles[i:i + 20], cols=5))
    print(f"시험 프레임 {n}장 -> {out}/meta.jsonl, 검수 시트 {out}/preview/ (잘못된 라벨의 번호를 reject.txt 에)")


def load_set(spec: str, reject: set[str]) -> tuple[str, list[dict], Path]:
    """'dir:split' -> (name, rows, dir)."""
    d, split = spec.rsplit(":", 1)
    root = Path(d)
    rows = [json.loads(line) for line in open(root / "meta.jsonl")]
    rows = [r for r in rows if r["split"] == split and r.get("id") not in reject]
    return f"{root.name}:{split}", rows, root


def predict(model, imgs: list[np.ndarray]) -> list[list[tuple[list[float], float]]]:
    """Detections at the deployment threshold. model "mask" = the saturation mask the robot falls back to without YOLO."""
    import wrist_servo as ws
    if model == "mask":
        return [[([float(v) for v in b["box"]], 1.0) for b in ws.cube_blobs(im)] for im in imgs]
    out = []
    for i in range(0, len(imgs), BATCH):
        for r in model.predict(imgs[i:i + BATCH], conf=DEPLOY_CONF, verbose=False):
            out.append([([float(x1), float(y1), float(x2 - x1), float(y2 - y1)], float(c))
                        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())])
    return out


def _jitter(wb: tuple[float, float, float] = (1.0, 1.0, 1.0), sat: float = 1.0, gain: float = 1.0):
    from synth import color_jitter
    return lambda img, boxes, rng: color_jitter(img, wb=wb, sat=sat, gain=gain)


# Fixed lighting conditions (not sampled like the training augmentation). wb is (B, G, R).
CONDITIONS = {
    "orig": lambda img, boxes, rng: img,
    "dark0.6": _jitter(gain=0.6),
    "warm20": _jitter(wb=(0.8, 1.0, 1.2)),
    "cool20": _jitter(wb=(1.2, 1.0, 0.8)),
    "sat0.7": _jitter(sat=0.7),
    "shade": wsh.shade_test_variant,      # synthetic shade: same family as the training augmentation
}


def site_servo(site: str) -> dict:
    """servo section of a site's config.yaml; also applies its wrist hue boundaries and shade_fill."""
    import yaml

    import wrist_servo as ws
    path = ROOT / "config.yaml" if site == "classroom" else ROOT / "sites" / site / "config.yaml"
    sc = (yaml.safe_load(open(path)) or {}).get("servo") or {}
    ws.set_hues(sc.get("hue_center"), sc.get("hue_edges"))
    ws.SHADE_FILL = bool(sc.get("shade_fill", False))
    return sc


def gated_pick(dd: list[dict], img: np.ndarray, target: list[float], color: str) -> dict | None:
    """Hypothetical variant (not on the robot): accept the color blob only if its center lies in a detector box,
    otherwise fall back to the detector boxes of that color (12/09 classroom: wooden desk patches pass as yellow)."""
    import wrist_servo as ws
    b = ws.target_blob(img, color, target, None)
    if b is not None and any(d["box"][0] <= b["u"] <= d["box"][0] + d["box"][2] and
                             d["box"][1] <= b["v"] <= d["box"][1] + d["box"][3] for d in dd):
        return b
    return _detector_pick(dd, img, target, color)


def _detector_pick(dd: list[dict], img: np.ndarray, target: list[float], color: str) -> dict | None:
    import wrist_servo as ws
    same = [d for d in dd if ws.box_color(img, d["box"]) == color]
    return min(same, key=lambda d: np.linalg.norm(ws.err3(d, target)[:2])) if same else None


def track(img: np.ndarray, dets: list[tuple[list[float], float]], labels: list[dict], target: list[float],
          src: str, gate: bool = False) -> list[tuple[str, bool, float | None, bool]]:
    """Replay the servo's choice (wrist_servo.pick_det, first step) for every colored cube in the frame.

    gate=True replays gated_pick instead. -> [(color, found the right cube, chosen size / label size, used detector)].
    """
    import wrist_servo as ws
    dd = []
    for b, c in dets:
        u, v, s = ws._feat(b)
        dd.append(dict(u=u, v=v, s=s, box=b, score=c, src=src))
    out = []
    for lab in labels:
        color = lab.get("color")
        if color not in COLORS:
            continue
        b = gated_pick(dd, img, target, color) if gate else ws.pick_det(dd, img, target, color=color)
        if b is None:
            out.append((color, False, None, False))
            continue
        x, y, w, h = lab["box"]
        cu, cv_ = center(b["box"])
        ok = x <= cu <= x + w and y <= cv_ <= y + h
        out.append((color, ok, size(b["box"]) / max(size(lab["box"]), 1e-6) if ok else None, b.get("src") != "color"))
    return out


def match(dets: list[tuple[list[float], float]], labels: list[dict]) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by confidence -> [(label_idx, det_idx)]."""
    pairs, used = [], set()
    for j in sorted(range(len(dets)), key=lambda q: -dets[q][1]):
        best, bi = MATCH_IOU, None
        for i, lab in enumerate(labels):
            if i in used:
                continue
            v = wsh.box_iou(dets[j][0], lab["box"])
            if v >= best:
                best, bi = v, i
        if bi is not None:
            used.add(bi)
            pairs.append((bi, j))
    return pairs


def size(box: list[float]) -> float:
    return float(np.sqrt(box[2] * box[3]))


def center(box: list[float]) -> np.ndarray:
    return np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])


def evaluate(imgs: list[np.ndarray], rows: list[dict], model, color_check: bool, target: list[float] | None,
             gate: bool = False) -> dict:
    import wrist_servo as ws
    preds = predict(model, imgs)
    per = {c: dict(n=0, hit=0, ratio=[], cerr=[]) for c in COLORS + ("unknown",)}
    trk = {c: dict(n=0, hit=0, ratio=[], fallback=0) for c in COLORS}
    shaded = dict(n=0, hit=0)                       # labels whose box fill_shade grew (real shaded side faces)
    bright = [float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2].mean()) for im in imgs]
    dark_cut = float(np.quantile(bright, DARK_QUANTILE)) if bright else 0.0
    dark = dict(n=0, hit=0)                         # labels in the darkest quarter of the frames
    n_det = n_tp = color_ok = color_n = 0
    for img, r, dets, v in zip(imgs, rows, preds, bright):
        labels = r["labels"]
        if target is not None:
            for color, ok, ratio, fb in track(img, dets, labels, target, "mask" if model == "mask" else "yolo",
                                              gate and model != "mask"):
                t = trk[color]
                t["n"] += 1
                t["hit"] += ok
                t["fallback"] += fb
                if ratio is not None:
                    t["ratio"].append(ratio)
        pairs = match(dets, labels)
        n_det += len(dets)
        n_tp += len(pairs)
        hit = {i: j for i, j in pairs}
        for i, lab in enumerate(labels):
            c = per[lab.get("color") or "unknown"]
            c["n"] += 1
            for group, on in ((shaded, lab.get("enlarged")), (dark, v <= dark_cut)):
                if on:
                    group["n"] += 1
                    group["hit"] += i in hit
            if i not in hit:
                continue
            c["hit"] += 1
            d = dets[hit[i]][0]
            c["ratio"].append(size(d) / max(size(lab["box"]), 1e-6))
            c["cerr"].append(float(np.linalg.norm(center(d) - center(lab["box"]))) / max(size(lab["box"]), 1e-6))
            if color_check and lab.get("color"):
                color_n += 1
                color_ok += ws.box_color(img, d) == lab["color"]
    n_lab = sum(v["n"] for v in per.values())
    res = dict(images=len(rows), labels=n_lab, detections=n_det,
               recall=round(sum(v["hit"] for v in per.values()) / max(n_lab, 1), 4),
               precision=round(n_tp / max(n_det, 1), 4))
    if color_check:
        res["color_agree"] = round(color_ok / max(color_n, 1), 4)
    res["shaded_face"] = dict(n=shaded["n"], recall=round(shaded["hit"] / max(shaded["n"], 1), 4))
    res["dark_quarter"] = dict(n=dark["n"], recall=round(dark["hit"] / max(dark["n"], 1), 4), v_max=round(dark_cut, 1))
    if target is not None:
        n_t = sum(t["n"] for t in trk.values())
        res["tracker"] = dict(n=n_t, found=round(sum(t["hit"] for t in trk.values()) / max(n_t, 1), 4),
                              fallback=sum(t["fallback"] for t in trk.values()),
                              per_color={c: dict(n=t["n"], found=round(t["hit"] / max(t["n"], 1), 4),
                                                 size_ratio_median=round(float(np.median(t["ratio"])), 4) if t["ratio"] else None)
                                         for c, t in trk.items() if t["n"]})
    res["per_color"] = {c: dict(n=v["n"], recall=round(v["hit"] / v["n"], 4),
                                size_ratio_median=round(float(np.median(v["ratio"])), 4) if v["ratio"] else None,
                                center_err_median=round(float(np.median(v["cerr"])), 4) if v["cerr"] else None)
                        for c, v in per.items() if v["n"]}
    return res


def run_eval(sets: list[str], models: list[str], reject_file: str | None, out: str | None,
             conditions: list[str], site: str, tracker: bool, gate: bool = False) -> None:
    import wrist_servo as ws
    from ultralytics import YOLO
    reject = set()
    for f in (reject_file or "").split(","):
        if f:
            reject |= set(Path(f).read_text().split())
    site_servo(site)
    targets = (ws.load_servo().get("target") or {}) if tracker else {}
    loaded = {}
    for m in models:
        name, path = m.split("=", 1)
        loaded[name] = "mask" if path == "mask" else YOLO(path)
    results: dict[str, dict] = {}
    for spec in sets:
        name, rows, root = load_set(spec, reject)
        base = [cv2.imread(str(root / r["file"])) for r in rows]
        for cond in conditions:
            rng = np.random.default_rng(12345)
            imgs = [CONDITIONS[cond](im, [lab["box"] for lab in r["labels"]], rng) for im, r in zip(base, rows)]
            color_check = cond == "orig" and not name.endswith("val_shade")    # changed colors on purpose otherwise
            key = f"{name}|{cond}"
            results[key] = {}
            for mn, mdl in loaded.items():
                t = targets.get("mask" if mdl == "mask" else "yolo")
                tgt = [t["u"], t["v"], t["s"]] if t else None
                r = results[key][mn] = evaluate(imgs, rows, mdl, color_check, tgt)
                if gate and mdl != "mask" and tgt:
                    r["tracker_gated"] = evaluate(imgs, rows, mdl, False, tgt, gate=True)["tracker"]
                extra = f" color={r['color_agree']:.3f}" if "color_agree" in r else ""
                extra += f" shaded={r['shaded_face']['recall']:.3f}(n{r['shaded_face']['n']})"
                if "tracker" in r:
                    tr = r["tracker"]
                    gy = " ".join(f"{c}:{tr['per_color'][c]['found']:.2f}" for c in ("green", "yellow") if c in tr["per_color"])
                    extra += f" | track={tr['found']:.3f} fb={tr['fallback']} {gy}"
                if "tracker_gated" in r:
                    extra += f" | gated={r['tracker_gated']['found']:.3f}"
                print(f"[{key}] {mn:>6}: imgs={r['images']} labels={r['labels']} recall={r['recall']:.3f} "
                      f"precision={r['precision']:.3f}{extra}")
    if out:
        Path(out).write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print("->", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mv = sub.add_parser("make-video-set")
    mv.add_argument("--videos", default=str(ROOT / "logs" / "video"))
    mv.add_argument("--out", required=True)
    mv.add_argument("--every", type=int, default=15, help="영상 15fps 기준 1초에 1장")
    mv.add_argument("--site", default="lab", help="영상을 찍은 장소 (손목 색 경계)")
    mv.add_argument("--min-sharp", type=float, default=20.0)
    ev = sub.add_parser("eval")
    ev.add_argument("--set", action="append", required=True, help="dir:split (meta.jsonl 이 있는 폴더)")
    ev.add_argument("--model", action="append", required=True, help="name=path")
    ev.add_argument("--reject", default=None, help="뺄 프레임 번호 파일 (쉼표로 여러 개)")
    ev.add_argument("--out", default=None)
    ev.add_argument("--conditions", default="orig", help=f"쉼표로: {','.join(CONDITIONS)}")
    ev.add_argument("--site", default="classroom", help="손목 색 경계·shade_fill·추종 목표를 읽을 장소")
    ev.add_argument("--tracker", action="store_true", help="추종 코드(pick_det)가 목표 색 큐브를 고르는지도 재현")
    ev.add_argument("--gate", action="store_true", help="가정: 색 덩어리를 YOLO 상자로 확인하는 방식도 함께 재현 (로봇 코드에는 없음)")
    a = ap.parse_args()
    if a.cmd == "make-video-set":
        make_video_set(Path(a.videos), Path(a.out), a.every, a.site, a.min_sharp)
    else:
        run_eval(a.set, a.model, a.reject, a.out, a.conditions.split(","), a.site, a.tracker, a.gate)


if __name__ == "__main__":
    main()
