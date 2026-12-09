"""학습용 증강 사진 추가 (train 쪽만, val 은 건드리지 않음).

  python tools/make_train_aug.py --data datasets/cubes --jitter 3 --synth 200

1) 색 변화 사본 (--jitter 장/원본): 색온도(R/B 0.75~1.25배), 채도 0.6~1.15배, 밝기 0.6~1.3배
   -> 라벨(색 이름)은 그대로. 조명이 바뀌어도 같은 색으로 보도록.
2) 합성 배치 (--synth 장): train 사진에서 큐브를 지운 빈 바구니에, 잘라낸 큐브 조각을
   바닥 안 임의 위치/회전으로 1~9개 붙임 (같은 색 여러 개 포함) + 색 변화.
주의: 합성은 그림자·원근이 실제와 다르다. 현장 사진을 대신하지 않는다 (사진이 적을 때 배치 다양성 보충용).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from detect import COLOR_ORDER, load_colors  # noqa: E402
from synth import color_jitter, cube_patches, empty_basket, random_scene, yolo_lines  # noqa: E402


def rand_jitter(img, rng):
    r = rng.uniform(0.75, 1.25)
    b = rng.uniform(0.75, 1.25)
    return color_jitter(img, wb=(b, 1.0, r), sat=rng.uniform(0.6, 1.15), gain=rng.uniform(0.6, 1.3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="autolabel_hsv.py 의 --out 폴더")
    ap.add_argument("--colors", default=None, help="기본: 지금 장소의 colors.json")
    ap.add_argument("--jitter", type=int, default=3)
    ap.add_argument("--synth", type=int, default=200)
    ap.add_argument("--max-cubes", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ccfg = load_colors(a.colors)
    rng = np.random.default_rng(a.seed)
    d = Path(a.data)
    img_dir, lab_dir = d / "images" / "train", d / "labels" / "train"
    srcs = sorted(p for p in img_dir.glob("*.png") if not p.name.startswith(("aug_", "syn_")))
    n_j = n_s = 0
    for p in srcs:
        img = cv2.imread(str(p))
        lab = (lab_dir / f"{p.stem}.txt").read_text()
        for k in range(a.jitter):
            cv2.imwrite(str(img_dir / f"aug_{p.stem}_{k}.png"), rand_jitter(img, rng))
            (lab_dir / f"aug_{p.stem}_{k}.txt").write_text(lab)
            n_j += 1
    if a.synth > 0 and srcs:
        bgs, patches = [], []
        for p in srcs:
            img = cv2.imread(str(p))
            bgs.append(empty_basket(img, ccfg))
            patches += cube_patches(img, ccfg)
        have = sorted({c for c, _, _ in patches})
        floor = ccfg.get("floor_roi") or ccfg.get("roi")
        for k in range(a.synth):
            n = int(rng.integers(1, a.max_cubes + 1))
            cols = [have[int(i)] for i in rng.integers(len(have), size=n)]
            bg = bgs[int(rng.integers(len(bgs)))]
            im, labels = random_scene(bg, patches, floor, n, rng, colors=cols,
                                      min_dist=float(rng.choice([30.0, 34.0, 40.0])))
            im = rand_jitter(im, rng) if rng.random() < 0.7 else im
            H, W = im.shape[:2]
            cv2.imwrite(str(img_dir / f"syn_{k:04d}.png"), im)
            (lab_dir / f"syn_{k:04d}.txt").write_text("\n".join(yolo_lines(labels, W, H)) + "\n")
            n_s += 1
        print("합성에 쓴 큐브 조각:", len(patches), "색:", have)
    print(f"색 변화 사본 {n_j}장, 합성 배치 {n_s}장 추가 -> {img_dir}")
    print("클래스:", {i: c for i, c in enumerate(COLOR_ORDER)})


if __name__ == "__main__":
    main()
