"""사진 합성 도구 (오프라인 시험과 YOLO 학습 증강에 공용).

- empty_basket(img, ccfg)        : HSV 로 찾은 큐브를 지워(inpaint) 빈 바구니 배경 생성
- cube_patches(img, ccfg)        : 큐브 조각(색, BGR 조각, 마스크) 잘라내기
- paste_cubes(bg, patches, ...)  : 바구니 바닥(floor_roi) 안 임의 위치/회전으로 붙여 새 배치 생성 + YOLO 박스
- color_jitter(img, ...)         : 색온도(화이트밸런스)/채도/밝기 변화

주의: 합성 장면은 그림자·원근·조명 반사가 실제와 다르다. 실제 현장 사진을 대신하지 못한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detect import COLOR_ORDER, color_mask, detect_instances_px  # noqa: E402


def _blob_mask(img, ccfg, d, pad=6):
    """검출 하나의 색 마스크(전체 이미지 크기)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    rng = ccfg["colors"][d["color"]]
    m = color_mask(hsv, rng["lo"], rng["hi"])
    box = np.array(d["box"], np.float32)
    x, y, w, h = cv2.boundingRect(box)
    sel = np.zeros_like(m)
    sel[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = 255
    m = cv2.morphologyEx(m & sel, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], 0, 255, -1)
    return out


def empty_basket(img, ccfg, dilate=7):
    insts = detect_instances_px(img, ccfg)
    m = np.zeros(img.shape[:2], np.uint8)
    for d in insts:
        m |= _blob_mask(img, ccfg, d)
    m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    return cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)


def cube_patches(img, ccfg, grow=2):
    """[(color, patch_bgr, mask)]  mask 는 0/255, 패치는 큐브만 (가장자리 grow px 포함)."""
    out = []
    for d in detect_instances_px(img, ccfg):
        m = cv2.dilate(_blob_mask(img, ccfg, d), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
        x, y, w, h = cv2.boundingRect(m)
        if w < 5 or h < 5:
            continue
        out.append((d["color"], img[y:y + h, x:x + w].copy(), m[y:y + h, x:x + w].copy()))
    return out


def _rotate(patch, mask, ang):
    h, w = mask.shape
    s = int(np.ceil(np.hypot(h, w))) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[:, 2] += [(s - w) / 2, (s - h) / 2]
    p = cv2.warpAffine(patch, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    m = cv2.warpAffine(mask, M, (s, s), flags=cv2.INTER_NEAREST, borderValue=0)
    return p, m


def sample_points(floor_roi, n, rng, min_dist=34.0, inset=16.0, tries=4000):
    poly = np.array(floor_roi, np.float32)
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    pts = []
    for _ in range(tries):
        if len(pts) == n:
            break
        p = (float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)))
        if cv2.pointPolygonTest(poly, p, True) < inset:
            continue
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= min_dist for q in pts):
            pts.append(p)
    return pts


def paste_cubes(bg, patches, placements):
    """placements: [(patch_index, u, v, angle_deg)] -> (이미지, [(color, x1, y1, x2, y2, u, v)])"""
    img = bg.copy()
    H, W = img.shape[:2]
    labels = []
    for k, u, v, ang in placements:
        color, p, m = patches[k]
        p, m = _rotate(p, m, ang)
        h, w = m.shape
        x, y = int(round(u - w / 2)), int(round(v - h / 2))
        xa, ya, xb, yb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if xb <= xa or yb <= ya:
            continue
        pm = m[ya - y:yb - y, xa - x:xb - x]
        pp = p[ya - y:yb - y, xa - x:xb - x]
        a = cv2.GaussianBlur(pm, (3, 3), 0).astype(np.float32)[..., None] / 255.0
        roi = img[ya:yb, xa:xb].astype(np.float32)
        img[ya:yb, xa:xb] = (pp.astype(np.float32) * a + roi * (1 - a)).astype(np.uint8)
        ys, xs = np.nonzero(pm > 127)
        if len(xs) == 0:
            continue
        labels.append((color, xa + xs.min(), ya + ys.min(), xa + xs.max() + 1, ya + ys.max() + 1,
                       float(xa + xs.mean()), float(ya + ys.mean())))
    return img, labels


def random_scene(bg, patches, floor_roi, n, rng, colors=None, min_dist=34.0):
    """n 개 큐브 무작위 배치. colors 를 주면 그 색 순서대로 (같은 색 여러 번 가능)."""
    pts = sample_points(floor_roi, n, rng, min_dist=min_dist)
    by_color = {}
    for i, (c, _, _) in enumerate(patches):
        by_color.setdefault(c, []).append(i)
    pl = []
    for j, (u, v) in enumerate(pts):
        if colors:
            c = colors[j % len(colors)]
            k = int(rng.choice(by_color[c]))
        else:
            k = int(rng.integers(len(patches)))
        pl.append((k, u, v, float(rng.uniform(0, 90))))
    return paste_cubes(bg, patches, pl)


def color_jitter(img, wb=(1.0, 1.0, 1.0), sat=1.0, gain=1.0):
    """wb: (B, G, R) 배율.  예) 따뜻하게 20% = (0.8, 1.0, 1.2)"""
    x = img.astype(np.float32) * gain
    x *= np.array(wb, np.float32)[None, None, :]
    x = np.clip(x, 0, 255).astype(np.uint8)
    if sat != 1.0:
        h = cv2.cvtColor(x, cv2.COLOR_BGR2HSV).astype(np.float32)
        h[..., 1] = np.clip(h[..., 1] * sat, 0, 255)
        x = cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return x


def yolo_lines(labels, W, H):
    out = []
    for c, x1, y1, x2, y2, *_ in labels:
        cx, cy, w, h = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H
        out.append(f"{COLOR_ORDER.index(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out
