"""오프라인 시험 (로봇·카메라·시리얼 없이). 표준 unittest 만 사용.

  python -m unittest discover -s tests -v
  TEST_H=/경로/H_test.npy python -m unittest discover -s tests -v     # plan-only/전체 루프 시험까지

TEST_H: 픽셀 -> 로봇 xy 호모그래피 (시험용). 실물 보정값이 아니므로 레포에 넣지 않는다.
        없으면 H 가 필요한 시험은 건너뜀.
TEST_YOLO_WEIGHTS: (선택) 학습한 .onnx/.pt 가 있으면 YOLO 검출기 시험도 실행.
"""
from __future__ import annotations

import glob
import math
import os
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("IK_SITE", "classroom")   # 시험 사진·기대값이 강의실(12/08) 기준 -> 강의실 보정 파일로 고정
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import yaml  # noqa: E402

import run  # noqa: E402
from detect import (COLOR_ORDER, detect_instances_px, detect_pixels, instances_to_legacy,  # noqa: E402
                    instances_to_robot, load_colors)
from detector import Detector  # noqa: E402
from kinematics import SO101Kinematics  # noqa: E402
from slots import PAN_AXIS_XY, auto_center, grid_points, make_slots, sheet_frame  # noqa: E402
from synth import cube_patches, empty_basket, paste_cubes, random_scene  # noqa: E402
from tracker import CubeTracker  # noqa: E402
from yolo_detect import decode_onnx_output, refine_in_box  # noqa: E402

PHOTOS = sorted(glob.glob(str(ROOT / "data" / "hsv_imgs" / "*.png")))
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
CCFG = load_colors()
KIN = SO101Kinematics.from_config(CFG)
# 12/08 사진에서 추정한 A4 (로봇 좌표 m, ±3 cm 이상 오차 가능) - 시험 전용
A4_EST = [(0.159, -0.048), (0.159, -0.258), (0.456, -0.258), (0.456, -0.048)]
# 12/08 사진에서 추정한 바구니 바닥 (로봇 좌표 m) - 시험 전용
FLOOR_EST = [(0.100, 0.123), (0.451, 0.132), (0.468, 0.384), (0.093, 0.347)]
TEST_H = os.environ.get("TEST_H")


def _scene(n, colors=None, seed=0, min_dist=34.0):
    img = cv2.imread(PHOTOS[0])
    bg = empty_basket(img, CCFG)
    patches = cube_patches(img, CCFG)
    rng = np.random.default_rng(seed)
    return random_scene(bg, patches, CCFG["floor_roi"], n, rng, colors=colors, min_dist=min_dist), bg, patches


class TestDetectHSV(unittest.TestCase):
    def test_photos_five_instances(self):
        self.assertTrue(PHOTOS)
        for f in PHOTOS:
            ins = detect_instances_px(cv2.imread(f), CCFG)
            self.assertEqual(len(ins), 5, f)
            self.assertEqual(sorted(d["color"] for d in ins), sorted(COLOR_ORDER), f)

    def test_legacy_unchanged_on_photos(self):
        """원래 detect_pixels 결과(색마다 1개)와 instance 결과의 위치가 같다."""
        for f in PHOTOS:
            img = cv2.imread(f)
            leg = detect_pixels(img, CCFG)
            ins = {d["color"]: d for d in detect_instances_px(img, CCFG)}
            for c in COLOR_ORDER:
                self.assertAlmostEqual(leg[c]["u"], ins[c]["u"], delta=0.5)
                self.assertAlmostEqual(leg[c]["v"], ins[c]["v"], delta=0.5)

    def test_floor_roi_rejects_wall_blob(self):
        img = cv2.imread(PHOTOS[0])
        bad = img.copy()
        cv2.rectangle(bad, (20, 100), (40, 125), (40, 140, 230), -1)   # 왼쪽 위 벽 구멍 자리에 주황 덩어리
        with_floor = detect_instances_px(bad, CCFG)
        self.assertEqual(len(with_floor), 5)
        no_floor = dict(CCFG)
        no_floor.pop("floor_roi")
        self.assertEqual(len(detect_instances_px(bad, no_floor)), 6)
        self.assertEqual(len(detect_pixels(bad, CCFG)), 5)

    def test_same_color_multiple(self):
        (img, labels), _, _ = _scene(9, colors=["red"] * 4 + ["blue"] * 3 + ["green"] * 2, seed=3)
        ins = detect_instances_px(img, CCFG)
        self.assertEqual(len(labels), 9)
        self.assertEqual(len(ins), 9)
        cnt = {c: sum(d["color"] == c for d in ins) for c in COLOR_ORDER}
        self.assertEqual((cnt["red"], cnt["blue"], cnt["green"]), (4, 3, 2))
        self.assertEqual(len(instances_to_legacy([{**d, "x": 0, "y": 0, "yaw": 0} for d in ins])), 3)

    def test_touching_same_color_split(self):
        img0 = cv2.imread(PHOTOS[0])
        bg = empty_basket(img0, CCFG)
        patches = cube_patches(img0, CCFG)
        k = [i for i, p in enumerate(patches) if p[0] == "red"][0]
        w = patches[k][2].shape[1]
        img, labels = paste_cubes(bg, patches, [(k, 140, 250, 0.0), (k, 140 + w - 3, 250, 0.0)])
        ins = [d for d in detect_instances_px(img, CCFG) if d["color"] == "red"]
        self.assertEqual(len(ins), 2, [(d["u"], d["v"], d["area"]) for d in ins])
        us = sorted(d["u"] for d in ins)
        self.assertAlmostEqual(us[0], labels[0][5], delta=4)
        self.assertAlmostEqual(us[1], labels[1][5], delta=4)

    def test_random_layouts_recall(self):
        n_tot = n_found = 0
        for seed in range(10):
            (img, labels), _, _ = _scene(9, seed=100 + seed)
            ins = detect_instances_px(img, CCFG)
            for _c, x1, y1, x2, y2, u, v in labels:
                n_tot += 1
                n_found += any(math.hypot(d["u"] - u, d["v"] - v) < 6 for d in ins)
        self.assertGreaterEqual(n_found / n_tot, 0.97, (n_found, n_tot))


class TestYoloHelpers(unittest.TestCase):
    def test_refine_in_box_angle(self):
        img = np.full((120, 120, 3), 235, np.uint8)
        box = cv2.boxPoints(((60, 60), (30, 30), 30.0)).astype(np.int32)
        cv2.fillPoly(img, [box], (40, 40, 200))
        d = refine_in_box(img, (35, 35, 85, 85))
        self.assertEqual(d["angle_src"], "mask")
        self.assertAlmostEqual(d["u"], 60, delta=1.0)
        self.assertAlmostEqual(d["v"], 60, delta=1.0)
        a = d["angle"] % 90
        self.assertLess(min(abs(a - 30), abs(a - 30 + 90), abs(a - 30 - 90)), 3)

    def test_refine_fallback_on_white(self):
        img = np.full((100, 100, 3), 235, np.uint8)
        d = refine_in_box(img, (10, 10, 40, 40))
        self.assertEqual(d["angle_src"], "bbox")
        self.assertEqual((d["u"], d["v"]), (25, 25))

    def test_decode_end2end(self):
        out = np.zeros((1, 300, 6), np.float32)
        out[0, 0] = [10, 20, 40, 50, 0.9, 2]
        out[0, 1] = [100, 100, 130, 130, 0.2, 1]
        r = decode_onnx_output(out, conf=0.35)
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0][5], 2)
        self.assertEqual(r[0][:4], (10.0, 20.0, 40.0, 50.0))

    def test_decode_raw_nms(self):
        A, nc = 100, 5
        out = np.zeros((1, 4 + nc, A), np.float32)
        out[0, :4, 0] = [50, 50, 20, 20]
        out[0, 4 + 3, 0] = 0.9
        out[0, :4, 1] = [51, 50, 20, 20]      # 겹치는 중복 -> NMS 로 제거
        out[0, 4 + 3, 1] = 0.8
        out[0, :4, 2] = [200, 100, 20, 20]
        out[0, 4 + 0, 2] = 0.7
        r = decode_onnx_output(out, conf=0.35, iou=0.5)
        self.assertEqual(len(r), 2)
        self.assertEqual(sorted(x[5] for x in r), [0, 3])


class FakeYolo:
    def __init__(self, n):
        self.n = n
        self.backend_desc = "fake"

    def detect_px(self, img):
        ins = detect_instances_px(img, CCFG)[: self.n]
        return [{**d, "src": "yolo", "score": 0.9,
                 "xyxy": [d["u"] - 15, d["v"] - 15, d["u"] + 15, d["v"] + 15]} for d in ins]


class TestDetectorSelect(unittest.TestCase):
    def test_default_is_hsv(self):
        det = Detector(CFG, CCFG, verbose=False)
        self.assertEqual(det.backend, "hsv")
        ins, used = det.detect_px(cv2.imread(PHOTOS[0]))
        self.assertEqual((len(ins), used), (5, "hsv"))

    def test_missing_weights_fallback(self):
        cfg = {"detector": {"backend": "yolo", "yolo": {"weights": "models/__없는_가중치__.onnx"}}}
        det = Detector(cfg, CCFG, verbose=False)
        self.assertEqual((det.requested, det.backend), ("yolo", "hsv"))
        self.assertEqual(len(det.detect_px(cv2.imread(PHOTOS[0]))[0]), 5)

    def test_count_fallback_and_hybrid(self):
        det = Detector({"detector": {"backend": "hsv"}}, CCFG, verbose=False)
        det.yolo, det.backend = FakeYolo(3), "yolo"
        img = cv2.imread(PHOTOS[0])
        ins, used = det.detect_px(img, expect=5)
        self.assertEqual((len(ins), used), (5, "hsv(fallback:count)"))
        ins, used = det.detect_px(img, expect=3)
        self.assertEqual((len(ins), used), (3, "yolo"))
        det.backend = "hybrid"
        ins, used = det.detect_px(img)
        self.assertEqual(len(ins), 5)
        self.assertTrue(used.startswith("hybrid"))

    @unittest.skipUnless(os.environ.get("TEST_YOLO_WEIGHTS"), "TEST_YOLO_WEIGHTS 없음")
    def test_real_yolo_weights(self):
        cfg = {"detector": {"backend": "yolo", "yolo": {"weights": os.environ["TEST_YOLO_WEIGHTS"]}}}
        det = Detector(cfg, CCFG, verbose=False)
        self.assertEqual(det.backend, "yolo")
        ins, used = det.detect_px(cv2.imread(PHOTOS[0]), expect=5)
        self.assertEqual(used, "yolo")
        self.assertEqual(len(ins), 5)


class TestSlots(unittest.TestCase):
    def test_grid_9_pitch(self):
        pts = grid_points((0.24, -0.13), 0, 3, 3, 0.05)
        self.assertEqual(len(pts), 9)
        d = sorted(math.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(pts) for b in pts[i + 1:])
        self.assertAlmostEqual(d[0], 0.05, places=6)

    def test_auto_center_inside_a4_and_reachable(self):
        c, yaw = auto_center(A4_EST, 3, 3, 0.05, 0.03)
        pts = grid_points(c, yaw, 3, 3, 0.05)
        cen, ex, ey, hl, hs = sheet_frame(A4_EST)
        for p in pts:
            v = np.asarray(p) - cen
            self.assertLessEqual(abs(v @ ex), hl - 0.03 + 1e-9)
            self.assertLessEqual(abs(v @ ey), hs - 0.03 + 1e-9)
            r = KIN.ik_down(p[0], p[1], CFG["motion"]["z_release"], 0.0, max_tilt_deg=45)
            self.assertTrue(r.ok, (p, r.msg))
        # 팬 축 쪽으로 붙었는지: 격자 중심이 A4 중심보다 팬 축에 가까움
        self.assertLess(math.dist(c, PAN_AXIS_XY), math.dist(cen, PAN_AXIS_XY))

    def test_auto_center_rotated_sheet(self):
        t = math.radians(20)
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        a4 = [tuple(R @ (np.asarray(p) - [0.3, -0.15]) + [0.3, -0.15]) for p in A4_EST]
        c, yaw = auto_center(a4[::-1], 3, 3, 0.05, 0.03)
        self.assertAlmostEqual(abs(((yaw - 20) + 90) % 180 - 90), 0, delta=1e-6)

    def test_config_slots(self):
        s = make_slots(CFG)
        self.assertEqual(len(s), 9)
        self.assertEqual(len(set(s)), 9)
        ys = [p[1] for p in s]
        self.assertGreaterEqual(ys[0], max(ys) - 1e-9)       # 바구니 쪽(+y) 자리부터
        cfg2 = dict(CFG, place_grid={"use": False})
        self.assertEqual(make_slots(cfg2), [tuple(p) for p in CFG["place_slots"]])


class TestRoll(unittest.TestCase):
    def test_default_path_matches_min_abs_roll(self):
        r = KIN.ik_down(0.25, 0.2, 0.02, 10.0)
        self.assertTrue(r.ok)
        self.assertLessEqual(abs(r.q[4]), math.pi / 4 + 0.05)

    def test_no_roll_flip_during_descent(self):
        """집기 하강(나르는 높이 -> 접근 -> 집기) 동안 손목 roll 이 45도 이상 바뀌지 않음 (Mover 와 같은 방식)."""
        mv = run.Mover(None, KIN, CFG)
        flips, n = 0, 0
        for x in np.arange(0.12, 0.40, 0.04):
            for y in np.arange(0.10, 0.38, 0.04):
                for yaw in (-44, -30, 0, 15, 40, 44):
                    try:
                        over, down, _ = run.plan_pick(mv, mv.q, x, y, yaw)   # 병합본: (큐브 위로, 내려가기, 올라가기) 경로
                        qc, qg = over[-1], down[-1]
                    except run.ReachError:
                        continue
                    n += 1
                    flips += abs(math.degrees(qc[4] - qg[4])) > 45
        self.assertGreater(n, 50)
        self.assertEqual(flips, 0)

    def test_red_case_from_photo(self):
        mv = run.Mover(None, KIN, CFG)
        over, down, _ = run.plan_pick(mv, mv.q, 0.294, 0.287, -1.2)   # 병합본: (큐브 위로, 내려가기, 올라가기) 경로
        qc, qg = over[-1], down[-1]
        self.assertLess(abs(math.degrees(qc[4] - qg[4])), 15)

    @unittest.skip("12/09: 집게 방향 규칙이 바뀜 (카메라 쪽 위 > 옆 큐브 없는 쪽 > 먼 큐브는 수평). 벽과 나란히 잡는 규칙은 더 이상 최우선이 아님. "
                   "텔레옵 10에피에서도 로봇 쪽 벽 근처는 집게가 벽에 수직이었음 -> 규칙을 다시 정한 뒤 테스트를 새로 쓸 것")
    def test_wall_aware_roll(self):
        cfg = dict(CFG, geometry={"basket_corners_xy": FLOOR_EST})
        mv = run.Mover(None, KIN, cfg)
        F = np.asarray(FLOOR_EST)
        c = F.mean(0)
        checked = 0
        for i in range(4):
            a, b = F[i], F[(i + 1) % 4]
            d = (b - a) / np.linalg.norm(b - a)
            nrm = np.array([-d[1], d[0]])
            if np.dot(c - a, nrm) < 0:
                nrm = -nrm
            wall_yaw = math.degrees(math.atan2(d[1], d[0]))
            for s in np.linspace(0.15, 0.85, 6):
                p = a + (b - a) * s + nrm * 0.0135
                wn = mv.wall_normal(*p)
                self.assertIsNotNone(wn)
                try:
                    over, down, _ = run.plan_pick(mv, mv.q, p[0], p[1], wall_yaw)   # 병합본: (큐브 위로, 내려가기, 올라가기) 경로
                    qc, qg = over[-1], down[-1]
                except run.ReachError:
                    continue
                jaw = KIN.fk(qg)[:3, 0][:2]
                cosv = abs(jaw @ nrm) / np.linalg.norm(jaw)
                self.assertLess(cosv, 0.35, (i, p, cosv))
                checked += 1
        self.assertGreaterEqual(checked, 10)
        self.assertIsNone(mv.wall_normal(*c))              # 가운데는 벽 규칙 미적용


class TestTracker(unittest.TestCase):
    @staticmethod
    def _d(x, y, c="red"):
        return dict(x=x, y=y, yaw=0.0, color=c)

    def test_match_keeps_tries(self):
        t = CubeTracker()
        t.update([self._d(0.2, 0.2), self._d(0.3, 0.2)])
        a = t.next_target((0.2, 0.2))
        a.tries = 1
        t.update([self._d(0.205, 0.2), self._d(0.3, 0.2)])
        self.assertEqual(next(x for x in t.tracks if x.id == a.id).tries, 1)

    def test_drop_one_trusted_drop_two_kept(self):
        t = CubeTracker()
        t.update([self._d(0.1 * i, 0.2) for i in range(1, 6)])
        t.update([self._d(0.1 * i, 0.2) for i in range(1, 5)])      # 1개 사라짐 -> 믿음
        self.assertEqual(len(t.tracks), 4)
        t.update([self._d(0.1, 0.2), self._d(0.2, 0.2)])            # 2개 한꺼번에 사라짐 -> 이전 유지
        self.assertEqual(len(t.tracks), 4)
        self.assertEqual(sum(x.missed > 0 for x in t.tracks), 2)
        t.update([self._d(0.1, 0.2), self._d(0.2, 0.2)])            # 또 안 보이면 삭제
        self.assertEqual(len(t.tracks), 2)

    def test_retries_and_unreachable(self):
        t = CubeTracker(max_retries=1)
        t.update([self._d(0.2, 0.2), self._d(0.4, 0.2)])
        a = t.next_target((0.2, 0.2))
        a.tries = 2
        b = t.next_target((0.2, 0.2))
        self.assertNotEqual(a.id, b.id)
        b.unreachable = True
        self.assertIsNone(t.next_target((0.2, 0.2)))


@unittest.skipUnless(TEST_H, "TEST_H 없음")
class TestPlanOnly(unittest.TestCase):
    def setUp(self):
        self.H = np.load(TEST_H)

    def test_plan_only_photo(self):
        self.skipTest("개체 단위 루프(run_instances)는 safe-motion 병합본에 아직 옮기지 않음")
        det = Detector(CFG, CCFG, verbose=False)
        plan = run.plan_only(CFG, KIN, self.H, CCFG, PHOTOS[0], det, "instance")
        self.assertEqual(len(plan), 5)
        self.assertTrue(all(r["ok"] for r in plan))
        self.assertEqual(len({tuple(r["slot"]) for r in plan}), 5)

    def test_plan_only_legacy(self):
        self.skipTest("개체 단위 루프(run_instances)는 safe-motion 병합본에 아직 옮기지 않음")
        dets = run.plan_only(CFG, KIN, self.H, CCFG, PHOTOS[0], Detector(CFG, CCFG, verbose=False), "legacy")
        self.assertEqual(sorted(dets), sorted(COLOR_ORDER))

    def test_full_loop_9_cubes_fake_robot(self):
        """가짜 로봇/카메라로 instance 루프 끝까지: 9개(같은 색 여러 개) -> 9개 모두 다른 자리에 놓고 끝나는지."""
        self.skipTest("개체 단위 루프(run_instances)는 safe-motion 병합본에 아직 옮기지 않음")
        (img, labels), bg, patches = _scene(9, colors=["red", "red", "orange", "yellow", "green", "blue",
                                                       "blue", "green", "yellow"], seed=7, min_dist=40)
        Hinv = np.linalg.inv(self.H)
        world = {"labels": list(labels)}
        by = {c: i for i, (c, _, _) in enumerate(patches)}

        def render():
            pl = [(by[c], u, v, 0.0) for c, *_r, u, v in world["labels"]]
            return paste_cubes(bg, patches, pl)[0]

        class Cam:
            def read(self, flush=3):
                return render()

        class Rob:
            def read(self):
                return {"gripper": 20.0}

            def gripper(self, v, wait=0.0):
                return 20.0

            def move(self, *a, **k):
                return {}

        placed = []

        def fake_pick(mv, x, y, yaw, hover=False):
            mv.ik(x, y, CFG["motion"]["z_grasp"], yaw)           # 도달 확인만
            p = Hinv @ [x, y, 1.0]
            u, v = p[0] / p[2], p[1] / p[2]
            k = min(range(len(world["labels"])), key=lambda i: math.hypot(world["labels"][i][5] - u,
                                                                          world["labels"][i][6] - v))
            if math.hypot(world["labels"][k][5] - u, world["labels"][k][6] - v) > 12:
                return False, 0.0
            world["labels"].pop(k)
            return True, 20.0

        def fake_place(mv, slot):
            placed.append(tuple(slot))

        class Log:
            run_id = "test"

            def log(self, **k):
                pass

        class Args:
            one, hover, n = None, False, 9

        orig = run.pick, run.place
        run.pick, run.place = fake_pick, fake_place
        cfg = dict(CFG, logging={"save_images": False}, kinematics=dict(CFG["kinematics"], max_tilt_deg=70))
        mv = run.Mover(None, KIN, cfg)
        mv.robot = Rob()
        mv.goto_motor = lambda *a, **k: None
        try:
            run.run_instances(Args, cfg, Cam(), self.H, CCFG, Detector(cfg, CCFG, verbose=False), mv, Log())
        finally:
            run.pick, run.place = orig
        reach_left = len(world["labels"])
        self.assertEqual(len(placed) + reach_left, 9)
        self.assertEqual(len(set(placed)), len(placed))
        self.assertGreaterEqual(len(placed), 7)          # 일부는 도달 범위 밖일 수 있음 (추정 배치)


if __name__ == "__main__":
    unittest.main()
