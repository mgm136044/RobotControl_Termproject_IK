"""Offline tests for the relative white balance (wrist_color.py) and the YOLO gate in wrist_servo.pick_det.

  python -m unittest discover -s tests -p 'test_wrist_color.py'
Images are drawn in BGR/HSV; no robot, camera or weights are needed.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("IK_SITE", "classroom")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wrist_color as wc  # noqa: E402
import wrist_servo as ws  # noqa: E402

REF = [0.99, 1.01, 1.0]                 # B, G, R of white in normal light (like the classroom reference)
WHITE = (200, 204, 202)                  # BGR close to REF
WARM = (0.8, 1.0, 1.2)                   # 20% warm cast (B, G, R multipliers)
TARGET = [466.0, 294.0, 310.0]           # classroom servo target (u, v, s)


def white_scene(cast: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """White basket floor with a darker desk band and a green cube, optionally under a color cast."""
    img = np.zeros((480, 640, 3), np.float32)
    img[:] = WHITE
    img[380:, :] = (60, 110, 160)        # wooden desk band (saturated, darker)
    img[150:250, 250:350] = (40, 190, 150)   # green cube
    img *= np.array(cast, np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def white_ratio_of(img: np.ndarray) -> np.ndarray:
    mu = img[20:120, 20:600].reshape(-1, 3).astype(float).mean(0)
    return mu / mu.mean()


def hsv_scene(rects: list[tuple[tuple[int, int, int], tuple[int, int, int, int]]]) -> np.ndarray:
    hsv = np.zeros((480, 640, 3), np.uint8)
    hsv[:] = (0, 0, 235)
    for color, (x, y, w, h) in rects:
        hsv[y:y + h, x:x + w] = color
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class TestWhiteBalance(unittest.TestCase):
    def test_balance_normal_light_returns_same_frame(self):
        img = white_scene()
        self.assertIs(wc.balance(img, REF), img)

    def test_balance_ref_none_returns_same_frame(self):
        img = white_scene(WARM)
        self.assertIs(wc.balance(img, None), img)

    def test_balance_warm_cast_restores_white_ratio(self):
        out = wc.balance(white_scene(WARM), REF)
        np.testing.assert_allclose(white_ratio_of(out), REF, atol=0.02)

    def test_balance_warm_cast_restores_green_hue_class(self):
        green = ws._HUE_NAMES.index("green")
        warm = white_scene(WARM)
        hsv_warm = cv2.cvtColor(warm, cv2.COLOR_BGR2HSV)
        hsv_fix = cv2.cvtColor(wc.balance(warm, REF), cv2.COLOR_BGR2HSV)
        self.assertNotEqual(int(ws.hue_class(hsv_warm)[200, 300]), green)     # the cast pushes green into yellow
        self.assertEqual(int(ws.hue_class(hsv_fix)[200, 300]), green)

    def test_white_ratio_one_quadrant_only_returns_none(self):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = (40, 120, 160)
        img[:200, :280] = WHITE                                   # white only in the top-left quadrant
        self.assertIsNone(wc.white_ratio(img, wc.FINE_SMAX))

    def test_white_gains_no_white_returns_none(self):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = (40, 120, 160)
        self.assertIsNone(wc.white_gains(img, REF))

    def test_white_balancer_off_returns_input(self):
        img = white_scene(WARM)
        self.assertIs(wc.WhiteBalancer(None)(img), img)

    def test_white_balancer_median_ignores_one_odd_frame(self):
        bal = wc.WhiteBalancer(REF)
        for _ in range(3):
            bal(white_scene(WARM))
        out = bal(white_scene((1.2, 1.0, 0.8)))                   # one cool frame does not flip the run estimate
        g = bal.gains()
        self.assertGreater(g[0], 1.1)                             # still correcting warm (boost blue)
        self.assertLess(g[2], 0.95)
        self.assertEqual(out.shape, (480, 640, 3))

    def test_white_balancer_frame_without_white_keeps_history(self):
        bal = wc.WhiteBalancer(REF)
        bal(white_scene(WARM))
        before = bal.gains().copy()
        dark = np.zeros((480, 640, 3), np.uint8)
        bal(dark)
        np.testing.assert_allclose(bal.gains(), before)


class TestYoloGate(unittest.TestCase):
    YELLOW = (26, 200, 220)

    def setUp(self):
        # real yellow cube on the left, a yellow-looking patch (wooden desk) close to the servo target on the right
        self.img = hsv_scene([(self.YELLOW, (100, 250, 90, 90)), (self.YELLOW, (430, 250, 90, 90))])
        self.cube = dict(u=145.0, v=295.0, s=90.0, box=[100.0, 250.0, 90.0, 90.0], score=0.9, src="yolo")

    def test_pick_det_gate_off_takes_patch_near_target(self):
        b = ws.pick_det([self.cube], self.img, TARGET, color="yellow", gate="off")
        self.assertGreater(b["u"], 400)

    def test_pick_det_gate_soft_rejects_patch_outside_cube_boxes(self):
        b = ws.pick_det([self.cube], self.img, TARGET, color="yellow", gate="soft")
        self.assertLess(b["u"], 200)

    def test_pick_det_gate_hard_rejects_patch_outside_cube_boxes(self):
        b = ws.pick_det([self.cube], self.img, TARGET, color="yellow", gate="hard")
        self.assertLess(b["u"], 200)

    def test_blob_outside_cubes_soft_keeps_blob_when_no_box_has_color(self):
        blob = dict(u=470.0, v=295.0)
        red_box = dict(box=[100.0, 250.0, 90.0, 90.0], src="yolo")
        self.assertFalse(wc.blob_outside_cubes(blob, self.img, [red_box], "yellow", "soft", lambda img, b: "red"))
        self.assertTrue(wc.blob_outside_cubes(blob, self.img, [red_box], "yellow", "hard", lambda img, b: "red"))

    def test_blob_outside_cubes_mask_boxes_never_gate(self):
        blob = dict(u=470.0, v=295.0)
        mask_box = dict(box=[100.0, 250.0, 90.0, 90.0], src="mask")
        self.assertFalse(wc.blob_outside_cubes(blob, self.img, [mask_box], "yellow", "hard", ws.box_color))

    def test_blob_inside_a_box_is_kept(self):
        blob = dict(u=145.0, v=295.0)
        self.assertFalse(wc.blob_outside_cubes(blob, self.img, [self.cube], "yellow", "hard", ws.box_color))


if __name__ == "__main__":
    unittest.main()
