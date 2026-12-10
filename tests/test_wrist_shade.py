"""Offline tests for the shade-robust wrist YOLO tools (tools/wrist_shade.py, make_wrist_shade_dataset.py, eval_wrist_yolo.py).

  python -m pytest tests/test_wrist_shade.py -q      (or python -m unittest tests.test_wrist_shade)
No robot, camera, recordings or model weights are needed: images are drawn in HSV.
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
sys.path.insert(0, str(ROOT / "tools"))

import eval_wrist_yolo as ev  # noqa: E402
import make_wrist_shade_dataset as mk  # noqa: E402
import wrist_shade as wsh  # noqa: E402

BG_HSV = (0, 0, 235)                 # white basket
GREEN_TOP = (40, 180, 200)           # lit top face
GREEN_SIDE = (30, 60, 110)           # 12/10: shaded side face, hue down and saturation below the mask threshold
RED_TOP = (178, 200, 180)
RED_SIDE = (178, 190, 120)           # red side faces stay inside the mask
CUBE = (200, 150, 100)               # x, y, size of the top face
SIDE_H = 50


def hsv_image(faces: list[tuple[tuple[int, int, int], tuple[int, int, int, int]]]) -> np.ndarray:
    """Draw rectangles given in HSV on a white background -> BGR image (480x640)."""
    hsv = np.zeros((480, 640, 3), np.uint8)
    hsv[:] = BG_HSV
    for color, (x, y, w, h) in faces:
        hsv[y:y + h, x:x + w] = color
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def cube_with_side(top: tuple[int, int, int], side: tuple[int, int, int]) -> np.ndarray:
    x, y, s = CUBE
    return hsv_image([(top, (x, y, s, s)), (side, (x, y + s, s, SIDE_H))])


class TestLabelBoxes(unittest.TestCase):
    def test_label_boxes_green_shaded_side_with_shade_includes_side_face(self):
        img = cube_with_side(GREEN_TOP, GREEN_SIDE)
        plain = wsh.label_boxes(img, shade=False)
        shaded = wsh.label_boxes(img, shade=True)
        self.assertEqual(len(plain), 1)
        self.assertEqual(len(shaded), 1)
        self.assertEqual(shaded[0]["color"], "green")
        self.assertLess(plain[0]["box"][3], CUBE[2] + 10)                # mask alone stops at the top face
        self.assertGreater(shaded[0]["box"][3], CUBE[2] + SIDE_H - 10)    # fill_shade adds the side face
        self.assertTrue(shaded[0]["enlarged"])

    def test_label_boxes_red_cube_shade_flag_changes_nothing(self):
        img = cube_with_side(RED_TOP, RED_SIDE)
        plain = wsh.label_boxes(img, shade=False)
        shaded = wsh.label_boxes(img, shade=True)
        self.assertEqual([b["box"] for b in plain], [b["box"] for b in shaded])
        self.assertFalse(shaded[0]["enlarged"])
        self.assertGreater(shaded[0]["box"][3], CUBE[2] + SIDE_H - 10)    # red side face was already in the mask

    def test_label_boxes_empty_white_image_returns_no_labels(self):
        self.assertEqual(wsh.label_boxes(hsv_image([])), [])


class TestAugment(unittest.TestCase):
    def setUp(self):
        self.img = cube_with_side(GREEN_TOP, GREEN_SIDE)
        self.boxes = [[200.0, 150.0, 100.0, 150.0]]

    def test_augment_any_seed_keeps_shape_and_dtype(self):
        for seed in range(5):
            out = wsh.augment(self.img, self.boxes, np.random.default_rng(seed))
            self.assertEqual(out.shape, self.img.shape)
            self.assertEqual(out.dtype, np.uint8)

    def test_augment_same_seed_same_output(self):
        a = wsh.augment(self.img, self.boxes, np.random.default_rng(7))
        b = wsh.augment(self.img, self.boxes, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)

    def test_shade_test_variant_always_darker(self):
        for seed in range(5):
            out = wsh.shade_test_variant(self.img, self.boxes, np.random.default_rng(seed))
            self.assertLess(out.mean(), self.img.mean())

    def test_face_shade_darkens_only_near_box(self):
        out = wsh.face_shade(self.img, self.boxes, np.random.default_rng(0))
        far = (slice(0, 60), slice(500, 640))
        np.testing.assert_array_equal(out[far], self.img[far])
        x, y, w, h = [int(v) for v in self.boxes[0]]
        self.assertLess(out[y:y + h, x:x + w].mean(), self.img[y:y + h, x:x + w].mean())

    def test_apply_shade_zero_mask_returns_same_image(self):
        mask = np.zeros(self.img.shape[:2], np.float32)
        out = wsh.apply_shade(self.img, mask, 0.4, 0.7, -5.0)
        self.assertLessEqual(int(np.abs(out.astype(int) - self.img.astype(int)).max()), 2)   # HSV round trip only


class TestCrossCheck(unittest.TestCase):
    def setUp(self):
        self.img = hsv_image([(RED_TOP, (100, 100, 80, 80)), (RED_TOP, (400, 200, 80, 80))])
        self.labels = [dict(box=[100.0, 100.0, 80.0, 80.0], color="red", enlarged=False)]

    def test_merge_cross_check_train_confident_unmatched_detection_becomes_label(self):
        dets = [([100.0, 100.0, 80.0, 80.0], 0.9), ([400.0, 200.0, 80.0, 80.0], 0.8)]
        labels, added, ambiguous = wsh.merge_cross_check(self.img, self.labels, dets, add=True)
        self.assertEqual(added, 1)
        self.assertFalse(ambiguous)
        self.assertEqual(len(labels), 2)
        self.assertTrue(labels[1]["pseudo"])
        self.assertEqual(labels[1]["color"], "red")

    def test_merge_cross_check_train_low_confidence_unmatched_is_ambiguous(self):
        dets = [([400.0, 200.0, 80.0, 80.0], 0.3)]
        labels, added, ambiguous = wsh.merge_cross_check(self.img, self.labels, dets, add=True)
        self.assertEqual(added, 0)
        self.assertTrue(ambiguous)
        self.assertEqual(labels, self.labels)

    def test_merge_cross_check_val_never_adds_and_flags_disagreement(self):
        dets = [([400.0, 200.0, 80.0, 80.0], 0.9)]
        labels, added, ambiguous = wsh.merge_cross_check(self.img, self.labels, dets, add=False)
        self.assertEqual(added, 0)
        self.assertTrue(ambiguous)
        self.assertEqual(labels, self.labels)

    def test_merge_cross_check_detection_inside_label_is_not_extra(self):
        dets = [([110.0, 110.0, 30.0, 30.0], 0.9)]        # part of the same cube (or a merged label)
        _, added, ambiguous = wsh.merge_cross_check(self.img, self.labels, dets, add=True)
        self.assertEqual(added, 0)
        self.assertFalse(ambiguous)

    def test_box_iou_identical_and_disjoint(self):
        self.assertAlmostEqual(wsh.box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(wsh.box_iou([0, 0, 10, 10], [20, 20, 5, 5]), 0.0)


class TestSelectAndFormat(unittest.TestCase):
    @staticmethod
    def rec(index: int, thumb_val: float, sharp: float = 100.0, labels: int = 1, ambiguous: bool = False) -> dict:
        return dict(tag="a", index=index, episode=0, split="train", sharp=sharp, ambiguous=ambiguous, added=0,
                    thumb=np.full((48, 64), thumb_val, np.float32),
                    labels=[dict(box=[0, 0, 10, 10], color="red", enlarged=False)] * labels)

    def test_select_drops_duplicates_ambiguous_and_negatives(self):
        recs = [self.rec(0, 10.0), self.rec(3, 10.5), self.rec(6, 40.0), self.rec(9, 80.0, ambiguous=True),
                self.rec(12, 120.0, labels=0)]
        kept, stats = mk.select(recs, blur_drop=0.0, neg_frac=0.0, rng=np.random.default_rng(0))
        self.assertEqual([r["index"] for r in kept], [0, 6])
        self.assertEqual(stats["duplicate"], 1)
        self.assertEqual(stats["ambiguous"], 1)
        self.assertEqual(stats["negatives_dropped"], 1)

    def test_select_blur_drop_removes_blurriest(self):
        recs = [self.rec(i * 3, float(i * 20), sharp=float(i)) for i in range(10)]
        kept, stats = mk.select(recs, blur_drop=0.2, neg_frac=0.0, rng=np.random.default_rng(0))
        self.assertEqual(stats["blurry"], 2)
        self.assertNotIn(0, [r["index"] for r in kept])

    def test_yolo_line_normalizes_center_and_size(self):
        self.assertEqual(wsh.yolo_line([160.0, 120.0, 320.0, 240.0], 640, 480), "0 0.500000 0.500000 0.500000 0.500000")

    def test_match_greedy_one_to_one_by_confidence(self):
        labels = [dict(box=[0.0, 0.0, 100.0, 100.0]), dict(box=[200.0, 0.0, 100.0, 100.0])]
        dets = [([0.0, 0.0, 100.0, 100.0], 0.5), ([5.0, 5.0, 100.0, 100.0], 0.9), ([400.0, 0.0, 50.0, 50.0], 0.8)]
        self.assertEqual(ev.match(dets, labels), [(0, 1)])


if __name__ == "__main__":
    unittest.main()
