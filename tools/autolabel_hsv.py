"""HSV 검출 결과로 YOLO 형식 자동 라벨 + 검수용 미리보기.

  python tools/autolabel_hsv.py --images "datasets/raw/1215_site/*.png" --out datasets/cubes --expect 9

출력 (--out 아래, 레포에 넣지 않음)
  images/{train,val}/*.png, labels/{train,val}/*.txt   YOLO 형식 (cls cx cy w h, 0~1)
  cubes.yaml        ultralytics 데이터셋 파일 (절대경로) -> train_yolo.py --data 로 사용
  review.csv        사진별 검출 수, 기대 수와 다르면 flag=1
  preview/sheet_*.jpg   12장씩 박스+색 이름을 그린 검수용 모음
검수: preview 를 보고 틀린 사진은 지우거나(이미지+라벨 둘 다), YOLO 형식을 읽는 라벨 도구
     (CVAT, Label Studio, labelImg 등) 로 고친다. flag=1 사진부터 본다.
클래스: 0 red, 1 orange, 2 yellow, 3 green, 4 blue (detect.COLOR_ORDER)
"""
from __future__ import annotations

import argparse
import csv
import glob
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detect import COLOR_ORDER, DRAW_BGR, detect_instances_px, load_colors  # noqa: E402


def inst_to_xyxy(d, W, H):
    b = np.array(d["box"], np.float32)
    x1, y1 = np.clip(b.min(0), 0, [W - 1, H - 1])
    x2, y2 = np.clip(b.max(0), 0, [W - 1, H - 1])
    return float(x1), float(y1), float(x2), float(y2)


def write_yaml(out: Path):
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(COLOR_ORDER))
    (out / "cubes.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")


def preview_sheets(items, out_dir: Path, per=12, cols=4, scale=0.5):
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(items), per):
        tiles = []
        for path, boxes, flag in items[s:s + per]:
            im = cv2.imread(str(path))
            for c, x1, y1, x2, y2 in boxes:
                cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), DRAW_BGR[c], 2)
                cv2.putText(im, c[:3], (int(x1), int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, DRAW_BGR[c], 1)
            cv2.putText(im, f"{Path(path).name} n={len(boxes)}{' CHECK' if flag else ''}", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255) if flag else (0, 160, 0), 2)
            tiles.append(cv2.resize(im, None, fx=scale, fy=scale))
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(out_dir / f"sheet_{s // per:03d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True, help="이미지 glob (여러 개 가능)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--colors", default=None, help="기본: 지금 장소의 colors.json")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--val-images", nargs="*", default=[], help="검증용으로 따로 둘 이미지 glob (있으면 val-frac 무시)")
    ap.add_argument("--expect", type=int, default=0, help="사진당 기대 큐브 수 (다르면 flag)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ccfg = load_colors(a.colors)
    files = sorted({f for g in a.images for f in glob.glob(g)})
    val_set = sorted({f for g in a.val_images for f in glob.glob(g)})
    if not files:
        sys.exit("이미지 없음")
    out = Path(a.out)
    rng = np.random.default_rng(a.seed)
    if val_set:
        files = [f for f in files if f not in val_set]
        split = {f: "train" for f in files} | {f: "val" for f in val_set}
    else:
        idx = rng.permutation(len(files))
        n_val = max(1, int(round(len(files) * a.val_frac))) if len(files) > 1 else 0
        split = {files[i]: ("val" if k < n_val else "train") for k, i in enumerate(idx)}
    for sub in ("train", "val"):
        (out / "images" / sub).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sub).mkdir(parents=True, exist_ok=True)
    rows, items, n_flag = [], [], 0
    for f, sub in sorted(split.items()):
        img = cv2.imread(f)
        if img is None:
            print("읽기 실패:", f)
            continue
        H, W = img.shape[:2]
        ins = detect_instances_px(img, ccfg)
        boxes = [(d["color"], *inst_to_xyxy(d, W, H)) for d in ins]
        flag = int(a.expect > 0 and len(ins) != a.expect)
        n_flag += flag
        stem = Path(f).stem
        dst = out / "images" / sub / f"{stem}.png"
        if Path(f).suffix.lower() == ".png":
            shutil.copy2(f, dst)
        else:
            cv2.imwrite(str(dst), img)
        lines = [f"{COLOR_ORDER.index(c)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                 f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}" for c, x1, y1, x2, y2 in boxes]
        (out / "labels" / sub / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append(dict(image=dst.name, split=sub, n_det=len(ins), expect=a.expect, flag=flag,
                         colors=" ".join(sorted(d["color"] for d in ins))))
        items.append((dst, boxes, flag))
    with open(out / "review.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_yaml(out)
    items.sort(key=lambda t: -t[2])            # flag 된 사진을 앞쪽 시트에
    preview_sheets(items, out / "preview")
    n_tr = sum(r["split"] == "train" for r in rows)
    print(f"라벨 {len(rows)}장 (train {n_tr}, val {len(rows) - n_tr}), 기대 수와 다른 사진 {n_flag}장")
    print(f"데이터셋: {out / 'cubes.yaml'}\n검수: {out / 'preview'} , {out / 'review.csv'}")


if __name__ == "__main__":
    main()
