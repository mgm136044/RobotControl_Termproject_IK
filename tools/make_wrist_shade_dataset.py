"""Build the shade-robust wrist YOLO dataset (class 0 = cube) from the teleop episodes and the overhead photos.

  python tools/make_wrist_shade_dataset.py --out datasets/wrist_v3_shade --top-photos /path/to/top_photos/train

What it does
1. Decodes the wrist video of each LeRobot recording in order (frame k of the mp4 = dataset index k) and keeps
   every --step-th frame as a candidate.
2. Auto labels every candidate (wrist_shade.label_boxes: HSV mask + fill_shade for green/yellow) and cross-checks
   it with the previous wrist YOLO (--check-model). The mask misses cubes that are dark or washed out (red in
   shade, an orange cube in the jaws). Train frames: confident unmatched detections (>= 0.5) become labels, frames
   with unmatched low-confidence detections are skipped. Validation frames: no labels are added (that would favor
   the previous model); frames where the two disagree are skipped. A frame counts as "no cube" only when the
   previous model also sees nothing (>= 0.25).
3. Picks good frames per episode: drops the blurriest --blur-drop share, drops near duplicates of the last kept
   frame, keeps all frames with cubes, and a --neg-frac share of frames without cubes (default 0: in the smoke
   test 3 of 13 "empty" frames still showed a cube that both the mask and the previous model missed).
4. The last episode of each recording is validation (same split as the earlier wrist datasets, no leakage).
5. Train frames get one color-augmented copy (two when fill_shade grew a box). Validation frames get one
   held-out shade variant in images/val_shade (different seed, darker on purpose).
6. Overhead photos go to images/train_top (original + --top-aug copies) so that one yaml can include them
   (wrist_shade.yaml) and another can leave them out (wrist_shade_notop.yaml).
Writes meta.jsonl (per image: split, source, labels with color) for tools/eval_wrist_yolo.py and preview sheets.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import wrist_shade as wsh  # noqa: E402

DEFAULT_REPOS = ["mgm136044/term-cube5_20261208_145348", "mgm136044/term-cube5-v2_20261209_142721"]
CAM_KEY = "observation.images.wrist"
JPEG_QUALITY = 92
DUP_THRESH = 1.5            # mean abs gray difference of 64x48 thumbnails below this = near duplicate
PREVIEW_TILES = 16


def lerobot_root(repo_id: str) -> Path:
    base = Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache" / "huggingface" / "lerobot"))
    return base / repo_id


def episode_ranges(root: Path) -> list[tuple[int, int, int]]:
    """[(episode_index, from_index, to_index)] from meta/episodes."""
    files = sorted(glob.glob(str(root / "meta" / "episodes" / "*" / "*.parquet")))
    ep = pd.concat([pd.read_parquet(f) for f in files]).sort_values("episode_index")
    return [(int(r.episode_index), int(r.dataset_from_index), int(r.dataset_to_index)) for r in ep.itertuples()]


def wrist_video(root: Path) -> Path:
    vids = sorted(glob.glob(str(root / "videos" / CAM_KEY / "*" / "*.mp4")))
    if len(vids) != 1:
        raise SystemExit(f"손목 영상 파일이 1개가 아닙니다 ({len(vids)}개): {root}")
    return Path(vids[0])


def iter_frames(video: Path, step: int):
    """Yield (frame_index, BGR image) for every step-th frame, decoding in order."""
    cap = cv2.VideoCapture(str(video))
    k = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if k % step == 0:
            yield k, img
        k += 1
    cap.release()


def cross_dets(model, img: np.ndarray) -> list[tuple[list[float], float]]:
    """Detections of the previous wrist model as ([x, y, w, h], conf)."""
    r = model.predict(img, conf=wsh.AMBIGUOUS_CONF, verbose=False)[0]
    return [([float(x1), float(y1), float(x2 - x1), float(y2 - y1)], float(c))
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]


def scan(repo_id: str, tag: str, step: int, model) -> list[dict]:
    """First pass: labels, cross-check and quality numbers for every candidate frame (images are not kept)."""
    root = lerobot_root(repo_id)
    if not root.exists():
        raise SystemExit(f"녹화가 이 PC에 없습니다: {root}  (LeRobotDataset('{repo_id}') 로 먼저 내려받기)")
    ranges = episode_ranges(root)
    last_ep = ranges[-1][0]
    ep_of = np.zeros(ranges[-1][2], np.int32)
    for e, a, b in ranges:
        ep_of[a:b] = e
    recs = []
    for k, img in iter_frames(wrist_video(root), step):
        if k >= len(ep_of):
            break
        split = "val" if ep_of[k] == last_ep else "train"
        labels, n_added, ambiguous = wsh.merge_cross_check(img, wsh.label_boxes(img), cross_dets(model, img),
                                                           add=split == "train")
        recs.append(dict(repo=repo_id, tag=tag, index=k, episode=int(ep_of[k]), split=split, added=n_added,
                         ambiguous=ambiguous, sharp=wsh.sharpness(img), thumb=wsh.thumb(img), labels=labels))
    print(f"{repo_id}: 후보 {len(recs)}장 (에피소드 {len(ranges)}개, 검증 에피소드 {last_ep})")
    return recs


def select(recs: list[dict], blur_drop: float, neg_frac: float, rng: np.random.Generator) -> tuple[list[dict], dict]:
    """Per episode: drop blurriest share, drop near duplicates, keep positives and a share of negatives."""
    kept, stats = [], dict(candidates=len(recs), ambiguous=0, blurry=0, duplicate=0, negatives_dropped=0,
                           pseudo_boxes=0)
    by_ep: dict[tuple[str, int], list[dict]] = {}
    for r in recs:
        by_ep.setdefault((r["tag"], r["episode"]), []).append(r)
    for group in by_ep.values():
        cut = float(np.quantile([r["sharp"] for r in group], blur_drop)) if blur_drop > 0 else -1.0
        last = None
        pos, neg = [], []
        for r in group:
            if r["ambiguous"]:
                stats["ambiguous"] += 1
                continue
            if r["sharp"] < cut:
                stats["blurry"] += 1
                continue
            if last is not None and float(np.mean(np.abs(r["thumb"] - last))) < DUP_THRESH:
                stats["duplicate"] += 1
                continue
            last = r["thumb"]
            (pos if r["labels"] else neg).append(r)
        n_neg = min(len(neg), int(round(neg_frac * len(pos) / max(1e-6, 1 - neg_frac))))
        pick = set(rng.choice(len(neg), n_neg, replace=False).tolist()) if n_neg else set()
        stats["negatives_dropped"] += len(neg) - n_neg
        kept += pos + [r for i, r in enumerate(neg) if i in pick]
        stats["pseudo_boxes"] += sum(r["added"] for r in pos)
    kept.sort(key=lambda r: (r["tag"], r["index"]))
    return kept, stats


def write_pair(img_dir: Path, lab_dir: Path, name: str, img: np.ndarray, labels: list[dict]) -> None:
    h, w = img.shape[:2]
    cv2.imwrite(str(img_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    (lab_dir / f"{name}.txt").write_text("".join(wsh.yolo_line(lab["box"], w, h) + "\n" for lab in labels))


def top_labels(img: np.ndarray, ccfg: dict) -> list[dict]:
    """Overhead photo -> axis-aligned cube boxes from the top-camera HSV detector."""
    from detect import detect_instances_px
    out = []
    for d in detect_instances_px(img, ccfg):
        pts = np.array(d["box"], np.float32)
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        out.append(dict(box=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)], color=d["color"], enlarged=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repos", nargs="+", default=DEFAULT_REPOS)
    ap.add_argument("--check-model", default=str(ROOT / "models" / "wrist_yolo.pt"), help="교차 확인용 이전 손목 YOLO")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--blur-drop", type=float, default=0.10, help="에피소드마다 가장 흐린 이 비율을 뺌")
    ap.add_argument("--neg-frac", type=float, default=0.0,
                    help="고른 프레임 중 큐브 없는 프레임의 비율. 기본 0: 색 마스크와 이전 모델이 둘 다 놓친 큐브(바랜 주황 등)가 섞여 있었음")
    ap.add_argument("--hard-extra", type=int, default=1, help="fill_shade 로 상자가 커진 프레임에 더 만드는 증강 사본 수")
    ap.add_argument("--top-photos", default=None, help="위 카메라 사진 폴더 (term-cube5-top-photos-20261208/train)")
    ap.add_argument("--top-colors", default=str(ROOT / "colors.json"), help="위 카메라 사진 라벨용 색 범위 (12/08 강의실)")
    ap.add_argument("--top-aug", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    rng_val = np.random.default_rng(a.seed + 1000)          # held-out shade variants use their own stream
    out = Path(a.out).resolve()
    subs = ("train", "val", "val_shade", "train_top")
    for s in subs:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(a.check_model)
    tags = {repo: chr(ord("a") + i) for i, repo in enumerate(a.repos)}
    recs = [r for repo in a.repos for r in scan(repo, tags[repo], a.step, model)]
    kept, stats = select(recs, a.blur_drop, a.neg_frac, rng)
    want = {(r["tag"], r["index"]): r for r in kept}

    meta = open(out / "meta.jsonl", "w")
    counts = dict(train=0, train_aug=0, val=0, val_shade=0, top=0, top_aug=0, boxes=0, enlarged_boxes=0, pseudo_boxes=0)
    sheets: dict[str, list[np.ndarray]] = {"shade": [], "pseudo": [], "neg": [], "aug": [], "val_shade": [], "top": []}
    for repo in a.repos:
        tag = tags[repo]
        for k, img in iter_frames(wrist_video(lerobot_root(repo)), a.step):
            r = want.get((tag, k))
            if r is None:
                continue
            name = f"{tag}{k:06d}"
            labels = r["labels"]
            boxes = [lab["box"] for lab in labels]
            split = r["split"]
            write_pair(out / "images" / split, out / "labels" / split, name, img, labels)
            meta.write(json.dumps(dict(file=f"images/{split}/{name}.jpg", split=split, source=repo, index=k,
                                       episode=r["episode"], labels=labels)) + "\n")
            counts[split] += 1
            counts["boxes"] += len(labels)
            hard = any(lab["enlarged"] for lab in labels)
            counts["enlarged_boxes"] += sum(lab["enlarged"] for lab in labels)
            counts["pseudo_boxes"] += r["added"]
            if r["added"] and len(sheets["pseudo"]) < PREVIEW_TILES * 2:
                sheets["pseudo"].append(wsh.draw_boxes(img, labels))
            if hard and len(sheets["shade"]) < PREVIEW_TILES * 2:
                sheets["shade"].append(wsh.draw_boxes(img, labels))
            if not labels and len(sheets["neg"]) < PREVIEW_TILES:
                sheets["neg"].append(img)
            if split == "train":
                for j in range(1 + (a.hard_extra if hard else 0)):
                    aug = wsh.augment(img, boxes, rng)
                    write_pair(out / "images" / "train", out / "labels" / "train", f"aug_{name}_{j}", aug, labels)
                    counts["train_aug"] += 1
                    if len(sheets["aug"]) < PREVIEW_TILES and rng.random() < 0.2:
                        sheets["aug"].append(wsh.draw_boxes(aug, labels))
            else:
                var = wsh.shade_test_variant(img, boxes, rng_val)
                write_pair(out / "images" / "val_shade", out / "labels" / "val_shade", f"vs_{name}", var, labels)
                meta.write(json.dumps(dict(file=f"images/val_shade/vs_{name}.jpg", split="val_shade", source=repo,
                                           index=k, episode=r["episode"], labels=labels)) + "\n")
                counts["val_shade"] += 1
                if len(sheets["val_shade"]) < PREVIEW_TILES and rng_val.random() < 0.3:
                    sheets["val_shade"].append(wsh.draw_boxes(var, labels))

    if a.top_photos:
        from detect import load_colors
        ccfg = load_colors(a.top_colors)
        for p in sorted(Path(a.top_photos).glob("*.png")):
            img = cv2.imread(str(p))
            labels = top_labels(img, ccfg)
            boxes = [lab["box"] for lab in labels]
            write_pair(out / "images" / "train_top", out / "labels" / "train_top", p.stem, img, labels)
            meta.write(json.dumps(dict(file=f"images/train_top/{p.stem}.jpg", split="train_top", source="top_photos",
                                       labels=labels)) + "\n")
            counts["top"] += 1
            for j in range(a.top_aug):
                aug = wsh.augment(img, boxes, rng)
                write_pair(out / "images" / "train_top", out / "labels" / "train_top", f"aug_{p.stem}_{j}", aug, labels)
                counts["top_aug"] += 1
            if len(sheets["top"]) < 8:
                sheets["top"].append(wsh.draw_boxes(img, labels))
    meta.close()

    for key, tiles in sheets.items():
        for i in range(0, len(tiles), PREVIEW_TILES):
            cv2.imwrite(str(out / "preview" / f"sheet_{key}{i // PREVIEW_TILES}.jpg"), wsh.contact_sheet(tiles[i:i + PREVIEW_TILES]))
    names = "names:\n  0: cube\n"
    val = "val: [images/val, images/val_shade]\n"
    (out / "wrist_shade.yaml").write_text(f"path: {out}\ntrain: [images/train, images/train_top]\n{val}{names}")
    (out / "wrist_shade_notop.yaml").write_text(f"path: {out}\ntrain: images/train\n{val}{names}")
    summary = dict(args=vars(a), selection=stats, counts=counts)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"-> {out}/wrist_shade.yaml (위 카메라 사진 포함), wrist_shade_notop.yaml (제외). 검수: {out}/preview/")


if __name__ == "__main__":
    main()
