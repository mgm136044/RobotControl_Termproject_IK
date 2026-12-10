"""Shared helpers for the shade-robust wrist YOLO (labels, color augmentation, frame quality).

Used by tools/make_wrist_shade_dataset.py and tools/eval_wrist_yolo.py.

Labels: the same HSV auto label as before (cube_blobs + split_by_color), plus fill_shade for green and yellow
boxes so that their shaded side faces are inside the box (12/10 classroom finding). Red, orange and blue boxes
are unchanged because their side faces were already inside the mask.

Augmentation only changes colors, never geometry, so the labels of an augmented copy are the labels of the source.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wrist_servo as ws  # noqa: E402

LABEL_MIN_AREA = 900                 # same as make_wrist_dataset.py / relabel_wrist.py
SHADE_COLORS = ("green", "yellow")   # colors whose shaded side faces fall out of the mask (wrist_servo._SHADE)
THUMB_SIZE = (64, 48)
SHARP_SIZE = (320, 240)

# Global color shift ranges (camera white balance, exposure, room light)
GAIN_RANGE = (0.45, 1.10)
GAMMA_RANGE = (0.70, 1.40)
WB_RANGE = (0.75, 1.25)
SAT_RANGE = (0.50, 1.15)
HUE_SHIFT = 6                        # OpenCV hue units (0..180)

# Local shade ranges (cast shadows and darker cube side faces)
SHADOW_V_RANGE = (0.35, 0.75)
SHADOW_S_RANGE = (0.70, 1.00)
SHADOW_H_RANGE = (-6.0, 2.0)
SHADOW_BLUR_RANGE = (15.0, 60.0)
FACE_V_RANGE = (0.40, 0.70)
FACE_S_RANGE = (0.60, 0.90)
FACE_H_RANGE = (-6.0, 0.0)
FACE_BAND_RANGE = (0.25, 0.50)


def label_boxes(img: np.ndarray, shade: bool = True) -> list[dict]:
    """Auto label one wrist image -> [dict(box=[x, y, w, h], color, enlarged)].

    color comes from wrist_servo.box_color (None if unclear). enlarged is True when fill_shade grew the box.
    """
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    cls = ws.hue_class(hsv)
    out = []
    for b in ws.split_by_color(img, ws.cube_blobs(img, min_area=LABEL_MIN_AREA)):
        box = [float(v) for v in b["box"]]
        color = ws.box_color(img, box)
        enlarged = False
        if shade and color in SHADE_COLORS:
            core = _color_core(cls, color)
            grown = [float(v) for v in ws.fill_shade(hsv, cls, core, box, color)]
            enlarged = grown != box
            box = grown
        out.append(dict(box=box, color=color, enlarged=enlarged))
    return out


PSEUDO_CONF = 0.5          # cross-check detections at or above this become labels (train only)
AMBIGUOUS_CONF = 0.25      # unmatched cross-check detections between this and PSEUDO_CONF make a frame unusable
MATCH_IOU = 0.3
INSIDE_FRAC = 0.5          # a detection mostly inside an existing label is the same cube (or a merged label)


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)


def inside_frac(det: list[float], lab: list[float]) -> float:
    """Share of det's area that lies inside lab."""
    ix = max(0.0, min(det[0] + det[2], lab[0] + lab[2]) - max(det[0], lab[0]))
    iy = max(0.0, min(det[1] + det[3], lab[1] + lab[3]) - max(det[1], lab[1]))
    return ix * iy / max(det[2] * det[3], 1e-9)


def unmatched(dets: list[tuple[list[float], float]], labels: list[dict]) -> list[tuple[list[float], float]]:
    """Cross-check detections that do not correspond to any label."""
    boxes = [lab["box"] for lab in labels]
    return [(d, c) for d, c in dets
            if all(box_iou(d, b) < MATCH_IOU and inside_frac(d, b) < INSIDE_FRAC for b in boxes)]


def merge_cross_check(img: np.ndarray, labels: list[dict], dets: list[tuple[list[float], float]],
                      add: bool) -> tuple[list[dict], int, bool]:
    """Compare mask labels with detections of the previous model (cubes the mask missed, e.g. dark red in shade).

    -> (labels, n_added, ambiguous). With add=True, confident unmatched detections become labels (shade-filled
    for green/yellow, marked pseudo). ambiguous=True when an unmatched detection is left that we cannot trust
    either way (add=True: low confidence; add=False: any confidence), so the frame should be skipped.
    """
    extra = unmatched(dets, labels)
    if not add:
        return labels, 0, bool([c for _, c in extra if c >= AMBIGUOUS_CONF])
    sure = [d for d, c in extra if c >= PSEUDO_CONF]
    unsure = [d for d, c in extra if AMBIGUOUS_CONF <= c < PSEUDO_CONF]
    if not sure:
        return labels, 0, bool(unsure)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    cls = ws.hue_class(hsv)
    added = []
    for d in sure:
        color = ws.box_color(img, d)
        box = [float(v) for v in d]
        if color in SHADE_COLORS:
            box = [float(v) for v in ws.fill_shade(hsv, cls, _color_core(cls, color), box, color)]
        added.append(dict(box=box, color=color, enlarged=False, pseudo=True))
    out = labels + added
    still = [d for d in unsure if all(box_iou(d, a["box"]) < MATCH_IOU for a in added)]
    return out, len(added), bool(still)


def _color_core(cls: np.ndarray, color: str) -> np.ndarray:
    """Mask of one hue class, cleaned the same way as wrist_servo.target_blob."""
    m = (cls == ws._HUE_NAMES.index(color)).astype(np.uint8) * 255
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, ws._K), cv2.MORPH_CLOSE, ws._K)


def yolo_line(box: list[float], width: int, height: int, cls_id: int = 0) -> str:
    """[x, y, w, h] in pixels -> one YOLO label line (normalized center and size)."""
    x, y, w, h = box
    return f"{cls_id} {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}"


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian on a downscaled gray image (higher = sharper)."""
    g = cv2.cvtColor(cv2.resize(img, SHARP_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def thumb(img: np.ndarray) -> np.ndarray:
    """Small gray thumbnail for near-duplicate checks."""
    return cv2.cvtColor(cv2.resize(img, THUMB_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


def global_shift(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Whole-image color change: exposure gain, gamma, white balance, saturation, small hue shift."""
    x = img.astype(np.float32) / 255.0
    x = np.power(np.clip(x * rng.uniform(*GAIN_RANGE), 0.0, 1.0), rng.uniform(*GAMMA_RANGE))
    wb = np.array([rng.uniform(*WB_RANGE), 1.0, rng.uniform(*WB_RANGE)], np.float32)     # B, G, R
    x = np.clip(x * wb[None, None, :] * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = np.mod(hsv[..., 0] + rng.uniform(-HUE_SHIFT, HUE_SHIFT), 180.0)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(*SAT_RANGE), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def apply_shade(img: np.ndarray, mask: np.ndarray, v_mul: float, s_mul: float, dh: float) -> np.ndarray:
    """Darken where mask (0..1 float) is high: V x v_mul, S x s_mul, hue + dh, blended by the mask."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = np.mod(hsv[..., 0] + dh * mask, 180.0)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 - (1.0 - s_mul) * mask), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * (1.0 - (1.0 - v_mul) * mask), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def shadow_mask(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Random soft-edged shadow region (polygon, half plane or ellipse), values 0..1."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    kind = int(rng.integers(3))
    if kind == 0:
        n = int(rng.integers(3, 7))
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.3, 0.9) * max(h, w)
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        pts = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], 1).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    elif kind == 1:
        a = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w]
        d = (xx - w / 2) * np.cos(a) + (yy - h / 2) * np.sin(a)
        m[d > rng.uniform(-0.3, 0.3) * max(h, w)] = 255
    else:
        center = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        axes = (int(rng.uniform(0.2, 0.6) * w), int(rng.uniform(0.2, 0.6) * h))
        cv2.ellipse(m, center, axes, float(rng.uniform(0, 180)), 0, 360, 255, -1)
    sigma = rng.uniform(*SHADOW_BLUR_RANGE)
    return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sigma)


def cast_shadow(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random cast shadow over part of the image."""
    mask = shadow_mask(img.shape[:2], rng)
    return apply_shade(img, mask, rng.uniform(*SHADOW_V_RANGE), rng.uniform(*SHADOW_S_RANGE), rng.uniform(*SHADOW_H_RANGE))


def face_shade(img: np.ndarray, boxes: list[list[float]], rng: np.random.Generator) -> np.ndarray:
    """Darken one side band of each cube box (a darker side face, like the 12/10 green/yellow cubes)."""
    h, w = img.shape[:2]
    out = img
    for x, y, bw, bh in boxes:
        m = np.zeros((h, w), np.float32)
        side = int(rng.integers(4))                  # 0 bottom, 1 top, 2 left, 3 right
        f = rng.uniform(*FACE_BAND_RANGE)
        x0, y0, x1, y1 = int(x), int(y), int(x + bw), int(y + bh)
        if side == 0:
            y0 = int(y + bh * (1 - f))
        elif side == 1:
            y1 = int(y + bh * f)
        elif side == 2:
            x1 = int(x + bw * f)
        else:
            x0 = int(x + bw * (1 - f))
        m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), max(2.0, 0.05 * max(bw, bh)))
        out = apply_shade(out, m, rng.uniform(*FACE_V_RANGE), rng.uniform(*FACE_S_RANGE), rng.uniform(*FACE_H_RANGE))
    return out


def augment(img: np.ndarray, boxes: list[list[float]], rng: np.random.Generator) -> np.ndarray:
    """Color-only augmentation for training: global shift, then a cast shadow and/or darker cube faces, light noise."""
    out = global_shift(img, rng) if rng.random() < 0.85 else img.copy()
    if rng.random() < 0.6:
        out = cast_shadow(out, rng)
    if boxes and rng.random() < 0.5:
        out = face_shade(out, boxes, rng)
    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 1.4))
    if rng.random() < 0.3:
        noise = rng.normal(0.0, rng.uniform(2.0, 6.0), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def shade_test_variant(img: np.ndarray, boxes: list[list[float]], rng: np.random.Generator) -> np.ndarray:
    """Held-out evaluation variant: always darker overall with a cast shadow and darker faces."""
    x = img.astype(np.float32) * rng.uniform(0.5, 0.8)
    out = np.clip(x, 0, 255).astype(np.uint8)
    out = cast_shadow(out, rng)
    return face_shade(out, boxes, rng) if boxes else out


def contact_sheet(tiles: list[np.ndarray], cols: int = 4, tile: tuple[int, int] = (320, 240)) -> np.ndarray:
    """Grid image for visual label review."""
    blank = np.zeros((tile[1], tile[0], 3), np.uint8)
    rows = (len(tiles) + cols - 1) // cols
    cells = [cv2.resize(t, tile) for t in tiles] + [blank] * (rows * cols - len(tiles))
    return np.vstack([np.hstack(cells[r * cols:(r + 1) * cols]) for r in range(rows)])


def draw_boxes(img: np.ndarray, labels: list[dict]) -> np.ndarray:
    """Green box = mask label, magenta = box grown by fill_shade, red = added from the cross-check model."""
    vis = img.copy()
    for lab in labels:
        x, y, w, h = [int(round(v)) for v in lab["box"]]
        color = (0, 0, 255) if lab.get("pseudo") else (255, 0, 255) if lab.get("enlarged") else (0, 255, 0)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 3)
    return vis
