"""datasets/wrist 의 저장된 사진에 라벨만 다시 붙인다 (라벨 규칙을 고친 뒤).  python tools/relabel_wrist.py [datasets/wrist]"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wrist_servo import cube_blobs, split_by_color  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "datasets/wrist")
n = nb = 0
sheets = {}
for f in sorted(glob.glob(str(out / "images" / "*" / "*.jpg"))):
    img = cv2.imread(f)
    h, w = img.shape[:2]
    bl = split_by_color(img, cube_blobs(img, min_area=900))
    lab = Path(f.replace("/images/", "/labels/")).with_suffix(".txt")
    lab.write_text("".join(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n" for x, y, bw, bh in (b["box"] for b in bl)))
    n += 1
    nb += len(bl)
    key = Path(f).name[0]
    if n % 37 == 0 and len(sheets.setdefault(key, [])) < 64:
        vis = img.copy()
        for b in bl:
            x, y, bw, bh = b["box"]
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 3)
        sheets[key].append(cv2.resize(vis, (320, 240)))
for old in glob.glob(str(out / "preview" / "*.jpg")):
    Path(old).unlink()
for key, sheet in sheets.items():
    for k in range(0, len(sheet), 16):
        tiles = sheet[k:k + 16] + [np.zeros((240, 320, 3), np.uint8)] * (16 - len(sheet[k:k + 16]))
        cv2.imwrite(str(out / "preview" / f"sheet_{key}{k // 16}.jpg"), np.vstack([np.hstack(tiles[r * 4:r * 4 + 4]) for r in range(4)]))
for c in glob.glob(str(out / "labels" / "*.cache")):
    Path(c).unlink()
print(f"사진 {n}장, 박스 {nb}개")
