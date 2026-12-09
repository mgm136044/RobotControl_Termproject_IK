"""손목 카메라용 YOLO 데이터셋: LeRobot 에피소드의 손목 영상에 색 마스크로 자동 라벨 (클래스 1개: cube).

  python tools/make_wrist_dataset.py mgm136044/term-cube5_20261208_145348 --out datasets/wrist --every 5

라벨은 채도 마스크(보라색 집게 제외)에서 나온 것이므로 preview/ 시트로 눈으로 확인할 것.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wrist_servo import cube_blobs, split_by_color  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("--out", default="datasets/wrist")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--cam", default="observation.images.wrist")
    ap.add_argument("--prefix", default="w", help="파일 이름 머리글 (데이터셋마다 다르게)")
    ap.add_argument("--val-ep", type=int, default=4, help="검증용으로 뺄 에피소드")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(a.repo_id)
    out = Path(a.out)
    for s in ("images/train", "images/val", "labels/train", "labels/val", "preview"):
        (out / s).mkdir(parents=True, exist_ok=True)
    n = n_box = 0
    sheet = []
    for i in range(0, len(ds), a.every):
        fr = ds[i]
        img = np.ascontiguousarray((fr[a.cam].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[:, :, ::-1])
        h, w = img.shape[:2]
        bl = split_by_color(img, cube_blobs(img, min_area=900))
        split = "val" if int(fr["episode_index"]) == a.val_ep else "train"      # 마지막 에피소드는 검증용
        name = f"{a.prefix}{i:06d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(out / "labels" / split / f"{name}.txt", "w") as f:
            for b in bl:
                x, y, bw, bh = b["box"]
                f.write(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n")
        n += 1
        n_box += len(bl)
        if n % 40 == 0 and len(sheet) < 96:
            vis = img.copy()
            for b in bl:
                x, y, bw, bh = b["box"]
                cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 3)
            sheet.append(cv2.resize(vis, (320, 240)))
    for k in range(0, len(sheet), 16):
        tiles = sheet[k:k + 16] + [np.zeros((240, 320, 3), np.uint8)] * (16 - len(sheet[k:k + 16]))
        cv2.imwrite(str(out / "preview" / f"sheet_{a.prefix}{k // 16}.jpg"), np.vstack([np.hstack(tiles[r * 4:r * 4 + 4]) for r in range(4)]))
    (out / "wrist.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: cube\n")
    print(f"사진 {n}장, 박스 {n_box}개 -> {out}/wrist.yaml  (검수: {out}/preview/sheet_*.jpg)")


if __name__ == "__main__":
    main()
