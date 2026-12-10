"""Relative white balance for the wrist camera's color decisions (servo.white_balance).

The color names in wrist_servo (hue_class, target_blob, box_color) come from fixed hue edges tuned in each site's
normal light. Under a warm or cool cast those edges move: in the 12/11 classroom replay a 20% warm cast made every
green cube look yellow. The white basket and paper fill a large part of most wrist frames, so we measure the color of
the white pixels in the current frame, compare it with the same measurement in the site's normal light (the
reference, data/wrist_servo.json "wb_ref") and scale the channels back before deciding colors.

- Normal light: the frame matches the reference, the gains stay inside a dead band and the image is returned as is,
  so the tuned hue edges behave exactly as before.
- YOLO keeps seeing the raw frame; only color decisions use the balanced frame.
- Reference: python wrist_servo.py --fit-wb all   (wrist frames of the site's teleop recordings)
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

COARSE_SMAX = 100      # first pass: a 20% cast raises white saturation to about 85
FINE_SMAX = 60         # second pass on the roughly balanced frame: drops wooden desk pixels
V_QUANTILE = 60        # white = brighter part of the frame
CLIP = 252             # skip clipped pixels (one channel at 255 hides the cast)
MIN_FRAC = 0.04        # need at least this share of white pixels, else the frame gives no estimate
MIN_QUADRANTS = 2      # ... spread over at least this many image quadrants (not one bright desk patch)
QUADRANT_FRAC = 0.01   # a quadrant counts when this share of its pixels is white
MIN_WHITE_LEVEL = 60.0 # mean of the white pixels must be at least this (a black or covered frame is no reference)
HISTORY = 25           # WhiteBalancer: median over the last reliable frames of the run (light is constant in a run)
DEADBAND = 0.05        # all gains within 1 +- this -> treat as normal light, return the frame unchanged
GAIN_RANGE = (0.7, 1.4)


def white_ratio(img: np.ndarray, smax: float) -> np.ndarray | None:
    """Mean B, G, R of bright low-saturation pixels divided by their mean (gray = [1, 1, 1]). None if too few."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    m = (hsv[..., 1] < smax) & (v >= np.percentile(v, V_QUANTILE)) & (img.max(2) < CLIP)
    if m.mean() < MIN_FRAC:
        return None
    h, w = m.shape
    quads = [m[:h // 2, :w // 2], m[:h // 2, w // 2:], m[h // 2:, :w // 2], m[h // 2:, w // 2:]]
    if sum(q.mean() >= QUADRANT_FRAC for q in quads) < MIN_QUADRANTS:
        return None
    mu = img[m].reshape(-1, 3).astype(np.float64).mean(0)
    if mu.mean() < MIN_WHITE_LEVEL:
        return None
    return mu / mu.mean()


def _scale(img: np.ndarray, gains: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) * gains.astype(np.float32)[None, None, :], 0, 255).astype(np.uint8)


def white_gains(img: np.ndarray, ref: list[float] | np.ndarray) -> np.ndarray | None:
    """Per-channel gains that bring the frame's white pixels back to the reference ratio (None if no reliable white)."""
    ref = np.asarray(ref, np.float64)
    r1 = white_ratio(img, COARSE_SMAX)
    if r1 is None:
        return None
    g = ref / r1
    r2 = white_ratio(_scale(img, g / g.mean()), FINE_SMAX)
    if r2 is not None:
        g = g * ref / r2
    if not np.all(np.isfinite(g)) or np.any(g <= 0):
        return None
    g = np.clip(g / g.mean(), *GAIN_RANGE)
    return g / g.mean()


def apply_gains(img: np.ndarray, g: np.ndarray | None) -> np.ndarray:
    """Scale the channels unless the gains are unknown or inside the dead band (normal light: frame unchanged)."""
    if g is None or img is None or np.all(np.abs(g - 1.0) < DEADBAND):
        return img
    return _scale(img, g)


def balance(img: np.ndarray, ref: list[float] | np.ndarray | None) -> np.ndarray:
    """Single-frame version (no history): frame for color decisions."""
    return img if ref is None or img is None else apply_gains(img, white_gains(img, ref))


class WhiteBalancer:
    """Run-level white balance for WristServo: each frame with a reliable white reference adds its gains, and the
    frame for color decisions is scaled by the median of the last HISTORY gains. One frame dominated by a desk or a
    cube therefore cannot flip the correction. ref None = off (returns the frame as is)."""

    def __init__(self, ref: list[float] | np.ndarray | None, history: int = HISTORY):
        self.ref = None if ref is None else np.asarray(ref, np.float64)
        self.hist: deque = deque(maxlen=history)

    def gains(self) -> np.ndarray | None:
        if not self.hist:
            return None
        g = np.median(np.array(self.hist), 0)
        return g / g.mean()

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.ref is None or img is None:
            return img
        g = white_gains(img, self.ref)
        if g is not None:
            self.hist.append(g)
        return apply_gains(img, self.gains())


def fit_reference(frames) -> dict:
    """Reference ratio = median white ratio (fine pass) over normal-light frames of one site."""
    rs = [r for r in (white_ratio(f, FINE_SMAX) for f in frames if f is not None and f.size) if r is not None]
    if not rs:
        raise ValueError("흰 바닥·종이가 보이는 프레임이 없습니다")
    rs = np.array(rs)
    return dict(bgr=[round(float(x), 4) for x in np.median(rs, 0)], std=[round(float(x), 4) for x in rs.std(0)], n=len(rs))


def blob_outside_cubes(b: dict, img: np.ndarray, dets: list[dict], color: str, gate: str, box_color) -> bool:
    """YOLO gate (servo.yolo_gate): a color blob whose center lies in no YOLO cube box is taken for a wooden-desk or
    wall patch (12/09 classroom replay). hard: always reject it. soft: reject it only if some YOLO box has the target
    color, so a YOLO miss keeps the blob. Only frames where YOLO itself returned boxes are gated: when YOLO finds
    nothing, WristDetector already falls back to mask boxes (src mask) and rejecting every blob would stop the servo
    on a single missed frame, so hard does not reject there either."""
    yolo = [d for d in dets if d.get("src") == "yolo"]
    if gate not in ("soft", "hard") or not yolo:
        return False
    if any(d["box"][0] <= b["u"] <= d["box"][0] + d["box"][2] and d["box"][1] <= b["v"] <= d["box"][1] + d["box"][3] for d in yolo):
        return False
    return gate == "hard" or any(box_color(img, d["box"]) == color for d in yolo)


def fit_wb(source: str = "all", every: int = 30) -> dict:
    """Reference for servo.white_balance from this site's normal-light wrist frames -> data/wrist_servo.json 'wb_ref'.
    source: all (teleop recordings listed in data/calib_points_episodes.json) | REPO_ID | images (data/calib_wrist)."""
    import json

    import site_paths
    import wrist_servo as ws

    def frames():
        if source == "images":
            for f in sorted(site_paths.D("data/calib_wrist").glob("*.png")):
                yield cv2.imread(str(f))
            return
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        cp = json.load(open(site_paths.P("data/calib_points_episodes.json")))
        for repo in sorted({e["repo"] for e in cp["events"]}) if source == "all" else [source]:
            ds = LeRobotDataset(repo)
            for i in range(0, len(ds), every):
                rgb = ds[i]["observation.images.wrist"].permute(1, 2, 0).numpy()
                yield np.ascontiguousarray((rgb * 255).round().astype(np.uint8)[:, :, ::-1])

    ref = fit_reference(frames())
    d = ws.load_servo()
    d["wb_ref"] = dict(ref, src=str(source))
    ws.save_servo(d)
    print(f"흰 기준(B, G, R) {ref['bgr']}  프레임마다 흩어짐 {ref['std']}  ({ref['n']}장) -> {ws.SERVO_PATH}")
    return ref
