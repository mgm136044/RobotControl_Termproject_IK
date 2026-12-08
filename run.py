"""큐브 옮기기 메인 (5개 / 9개 / 바구니가 빌 때까지).

  python run.py                     # 본 실행 (config task.n_cubes 개, 기본 5)
  python run.py --n 9               # 9개 (0 = 바구니가 빌 때까지)
  python run.py --one red           # 큐브 1개만 (정확도 테스트)
  python run.py --hover             # 집지 않고 각 큐브 바로 위에 멈춰서 위치 확인
  python run.py --plan-only [--image a.jpg] [--H H.npy]   # 로봇 없이 검출 + IK 계획만 출력
  python run.py --legacy            # 원래 방식(색마다 1개, 5개) 으로 실행 (config task.mode: legacy 와 같음)

작업 방식 (config task.mode)
  instance (기본): 큐브 '개체' 단위로 검출·추적 -> 같은 색 여러 개, 9개 가능. 놓을 자리는 place_grid(3x3)
  legacy         : 원래 코드 그대로 (색 이름으로 완료 기록, place_slots 5개)
검출기 (config detector.backend): hsv(기본) | yolo | hybrid  -> detector.py
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from detect import (COLOR_ORDER, detect, detect_pixels, draw, draw_instances, instances_to_legacy,
                    instances_to_robot, load_colors)
from detector import Detector
from kinematics import ARM_JOINTS, SO101Kinematics
from slots import make_slots
from tracker import CubeTracker

HERE = Path(__file__).resolve().parent


class ReachError(Exception):
    pass


# ---------------------------------------------------------------- 이동
class Mover:
    def __init__(self, robot, kin: SO101Kinematics, cfg):
        self.robot, self.kin, self.cfg = robot, kin, cfg
        self.m = cfg["motion"]
        self.max_tilt = cfg["kinematics"].get("max_tilt_deg", 40)            # 집기/놓기 근처
        self.max_tilt_air = cfg["kinematics"].get("max_tilt_transit_deg", 70)  # 공중 이동
        self.q = kin.motor_to_q(robot.read()) if robot else np.zeros(5)

    def wall_normal(self, x, y):
        """벽 가까운 큐브면 그 벽의 안쪽 법선 (집게 방향 선택용). 설정/바구니 구석이 없으면 None."""
        k = self.cfg.get("kinematics", {})
        floor = (self.cfg.get("geometry") or {}).get("basket_corners_xy") or []
        if not k.get("wall_aware_roll") or len(floor) < 3:
            return None
        return self.kin.nearest_wall_normal(x, y, floor, k.get("wall_near_m", 0.04))

    def ik(self, x, y, z, yaw=None, seed=None, roll_ref=None, wall_normal=None):
        fine = z <= self.m["z_approach"] + 1e-3
        r = self.kin.ik_down(x, y, z, yaw, q_seed=self.q if seed is None else seed,
                             max_tilt_deg=self.max_tilt if fine else self.max_tilt_air,
                             roll_ref=roll_ref, wall_normal=wall_normal)
        if not r.ok:
            raise ReachError(r.msg)
        if r.msg and fine:
            print("   ", r.msg)
        return r.q

    def goto_q(self, q, grip=None, tol=None, settle=0.0):
        goal = self.kin.q_to_motor(q)
        if grip is not None:
            goal["gripper"] = grip
        self.robot.move(goal, tol=tol or self.m["tol_transit"], timeout=self.m["move_timeout"],
                        settle=settle, joints=ARM_JOINTS)
        self.q = np.asarray(q)

    def goto_motor(self, motor: dict, tol=None):
        self.robot.move(motor, tol=tol or self.m["tol_transit"], timeout=self.m["move_timeout"] + 2,
                        joints=[k for k in motor if k != "gripper"])
        self.q = self.kin.motor_to_q(self.robot.read())

    def linear(self, p0, p1, yaw, steps, tol_end, grip=None):
        """Cartesian 직선 (수직 하강/상승용). 중간점은 느슨하게, 끝점은 tol_end.
        손목 roll 은 시작 자세의 roll 에 가장 가까운 후보로 유지 (하강 중 90도 뒤집힘 방지)."""
        qs, seed = [], self.q
        ref = float(self.q[4])
        for i in range(1, steps + 1):
            p = np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * i / steps
            seed = self.ik(*p, yaw=yaw, seed=seed, roll_ref=ref)
            qs.append(seed)
        for i, q in enumerate(qs):
            last = i == len(qs) - 1
            self.goto_q(q, grip=grip, tol=tol_end if last else max(self.m["tol_transit"], 8.0))


# ---------------------------------------------------------------- 로그
class TrialLog:
    FIELDS = ["run_id", "time", "color", "x", "y", "yaw", "attempt", "success", "elapsed_s", "note"]

    def __init__(self, path):
        self.path = HERE / path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        self.f = open(self.path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if new:
            self.w.writeheader()
        self.run_id = time.strftime("%m%d_%H%M%S")

    def log(self, **kw):
        kw.setdefault("time", time.strftime("%H:%M:%S"))
        self.w.writerow({"run_id": self.run_id, **kw})
        self.f.flush()


# ---------------------------------------------------------------- 메인 로직
def shoot(cam, H, ccfg, cfg, tag, img=None, det: Detector | None = None):
    """legacy 모드 촬영 -> {color: (x, y, yaw)}. HSV 면 원래 detect() 그대로, YOLO/hybrid 면 색마다 1개로 변환."""
    img = cam.read() if img is None else img
    if det is None or det.backend == "hsv":
        dets = detect(img, H, ccfg)
        vis = None
    else:
        insts = instances_to_robot(H, det.detect_px(img, expect=len(COLOR_ORDER))[0])
        dets = instances_to_legacy(insts)
        vis = draw_instances(img, insts, ccfg)
    if cfg["logging"].get("save_images"):
        d = HERE / "logs" / "img"
        d.mkdir(parents=True, exist_ok=True)
        if vis is None:
            vis = draw(img, detect_pixels(img, ccfg), ccfg.get("roi"), dets)
        cv2.imwrite(str(d / f"{tag}.jpg"), vis)
    return dets


def shoot_instances(cam, H, det: Detector, ccfg, cfg, tag, expect=None, img=None):
    """instance 모드 촬영 -> ([dict(color, x, y, yaw, u, v, ...)], 사용한 검출 경로)."""
    img = cam.read() if img is None else img
    px, used = det.detect_px(img, expect=expect)
    insts = instances_to_robot(H, px)
    if cfg["logging"].get("save_images"):
        d = HERE / "logs" / "img"
        d.mkdir(parents=True, exist_ok=True)
        vis = draw_instances(img, insts, ccfg)
        cv2.putText(vis, f"{used} {len(insts)}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(str(d / f"{tag}.jpg"), vis)
    return insts, used


def plan_pick(mv: Mover, x, y, yaw):
    """집기에 필요한 자세를 미리 계산 (실패 시 ReachError).
    벽 가까운 큐브는 집게 닫힘 방향이 벽과 평행한 roll 을 고르고, 집는 자세는 그 roll 을 유지."""
    m = mv.m
    q_carry = mv.ik(x, y, m["z_carry"], yaw, wall_normal=mv.wall_normal(x, y))
    q_grasp = mv.ik(x, y, m["z_grasp"], yaw, seed=q_carry, roll_ref=float(q_carry[4]))
    return q_carry, q_grasp


def close_gripper_settle(robot, m):
    """그리퍼를 닫고 값이 멈출 때까지 읽음 (grasp_check: settle). 반환: 마지막 그리퍼 값."""
    robot.write({"gripper": m["gripper_close"]})
    t0 = time.perf_counter()
    prev = robot.read()["gripper"]
    while True:
        time.sleep(0.03)
        g = robot.read()["gripper"]
        el = time.perf_counter() - t0
        if (el >= m.get("gripper_settle_min", 0.10) and abs(g - prev) < m.get("gripper_settle_eps", 0.5)) \
                or el >= m.get("gripper_settle_max", 0.60):
            return g
        prev = g


def pick(mv: Mover, x, y, yaw, hover=False):
    m = mv.m
    q_carry, _ = plan_pick(mv, x, y, yaw)
    mv.goto_q(q_carry, grip=m["gripper_open"])                         # 큐브 위 (손목 회전 동시에)
    z_top = m["z_carry"]
    if not m.get("skip_approach"):
        mv.linear((x, y, m["z_carry"]), (x, y, m["z_approach"]), yaw, 2, m["tol_transit"])
        z_top = m["z_approach"]
    if hover:
        mv.linear((x, y, z_top), (x, y, m["z_grasp"] + 0.01), yaw, 2, m["tol_fine"])
        time.sleep(1.5)
        mv.linear((x, y, m["z_grasp"] + 0.01), (x, y, m["z_carry"]), yaw, 1, m["tol_transit"])
        return True, 0.0
    mv.linear((x, y, z_top), (x, y, m["z_grasp"]), yaw, 3 if z_top > 0.08 else 2, m["tol_fine"])
    if m.get("grasp_check", "fixed") == "settle":
        g = close_gripper_settle(mv.robot, m)
    else:
        g = mv.robot.gripper(m["gripper_close"], wait=m["gripper_close_wait"])
    ok = g > m["grasp_min"]
    mv.linear((x, y, m["z_grasp"]), (x, y, m["z_carry"]), yaw, 2, m["tol_transit"],
              grip=m["gripper_close"])
    if ok:   # 들어올린 뒤 다시 확인 (미끄러짐)
        g2 = mv.robot.read()["gripper"]
        ok = g2 > m["grasp_min"]
        g = min(g, g2)
    return ok, g


def place(mv: Mover, slot):
    m = mv.m
    x, y = slot
    yaw = mv.cfg.get("place_yaw")
    mv.goto_q(mv.ik(x, y, m["z_carry"], yaw))
    mv.linear((x, y, m["z_carry"]), (x, y, m["z_release"]), yaw, 2, m["tol_transit"])
    mv.robot.gripper(m["gripper_open"], wait=m["gripper_open_wait"])
    mv.linear((x, y, m["z_release"]), (x, y, m["z_carry"]), yaw, 1, m["tol_transit"])


def order_nearest(dets, start_xy):
    """현재 위치에서 가까운 순(탐욕)."""
    left, cur, out = dict(dets), start_xy, []
    while left:
        c = min(left, key=lambda k: math.hypot(left[k][0] - cur[0], left[k][1] - cur[1]))
        out.append(c)
        cur = left.pop(c)[:2]
    return out


def plan_only(cfg, kin, H, ccfg, image, det: Detector | None = None, mode="legacy", n_goal=None):
    if image:
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(image)
    else:
        from camera import Camera
        cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"])
        img = cam.read()
        cam.release()
    mv = Mover(None, kin, cfg)
    m = cfg["motion"]
    if mode == "instance":
        return plan_only_instances(cfg, mv, H, ccfg, img, det or Detector(cfg, ccfg), n_goal)
    dets = detect(img, H, ccfg) if det is None or det.backend == "hsv" else \
        instances_to_legacy(instances_to_robot(H, det.detect_px(img, expect=len(COLOR_ORDER))[0]))
    for c in order_nearest(dets, (0.2, 0.0)):
        x, y, yaw = dets[c]
        x, y = x + m["dx"], y + m["dy"]
        try:
            qc, qg = plan_pick(mv, x, y, yaw)
            print(f"{c:7s} ({x:.3f},{y:.3f}) yaw={yaw:5.1f}  grasp motor: "
                  + " ".join(f"{v:6.1f}" for v in kin.q_to_motor(qg).values()))
        except ReachError as e:
            print(f"{c:7s} ({x:.3f},{y:.3f}) {e}")
    print("미검출:", [c for c in COLOR_ORDER if c not in dets])
    return dets


def plan_only_instances(cfg, mv: Mover, H, ccfg, img, det: Detector, n_goal=None):
    """instance 모드 계획: 검출 -> 가까운 순 -> 집기 IK -> 놓을 자리 IK. 반환: 계획 목록(dict)."""
    m, kin = cfg["motion"], mv.kin
    px, used = det.detect_px(img, expect=n_goal or None)
    insts = instances_to_robot(H, px)
    print(f"검출기 {used}: {len(insts)}개 ({det.last_ms:.1f} ms)")
    slots = make_slots(cfg)
    tr = CubeTracker(match_dist=cfg.get("task", {}).get("match_dist", 0.02), max_retries=m["max_retries"])
    tr.update(insts)
    plan, cur, slot_i = [], (0.2, 0.0), 0
    while True:
        t = tr.next_target(cur)
        if t is None:
            break
        x, y = t.x + m["dx"], t.y + m["dy"]
        row = dict(id=t.id, color=t.color, x=x, y=y, yaw=t.yaw, ok=False)
        try:
            qc, qg = plan_pick(mv, x, y, t.yaw)
            row.update(ok=True, grasp_motor=kin.q_to_motor(qg), carry_motor=kin.q_to_motor(qc))
            s = slots[slot_i] if slot_i < len(slots) else None
            if s is not None:
                mv.ik(s[0], s[1], m["z_carry"], cfg.get("place_yaw"), seed=qc)
                mv.ik(s[0], s[1], m["z_release"], cfg.get("place_yaw"), seed=qc)
                row["slot"] = s
                slot_i += 1
                cur = s
            print(f"#{t.id:<2d} {t.color:7s} ({x:.3f},{y:.3f}) yaw={t.yaw:5.1f}  grasp motor: "
                  + " ".join(f"{v:6.1f}" for v in row["grasp_motor"].values())
                  + (f"  -> 자리 ({s[0]:.3f},{s[1]:.3f})" if s else "  -> 놓을 자리 없음"))
        except ReachError as e:
            row["err"] = str(e)
            print(f"#{t.id:<2d} {t.color:7s} ({x:.3f},{y:.3f}) {e}")
        plan.append(row)
        tr.remove(t)
    n_ok = sum(r["ok"] for r in plan)
    print(f"계획: {len(plan)}개 중 도달 {n_ok}개, 놓을 자리 {len(slots)}곳")
    return plan


def run_legacy(args, cfg, cam, H, ccfg, det, mv: Mover, log: TrialLog):
    """원래 run.py 의 본 실행 루프 (색 이름으로 완료 기록, 5개, place_slots)."""
    m = cfg["motion"]
    home = cfg["home_pose"]
    slots = [tuple(s) for s in cfg["place_slots"]]
    n_target = 1 if args.one else 5
    t0 = time.perf_counter()
    dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_0", det=det)
    if args.one:
        dets = {k: v for k, v in dets.items() if k == args.one}
    print(f"[{time.perf_counter() - t0:5.2f}s] 검출: " +
          ", ".join(f"{c}({v[0]:.3f},{v[1]:.3f},{v[2]:.0f}d)" for c, v in dets.items()))
    done, tries, slot_i, shots = [], {c: 0 for c in COLOR_ORDER}, 0, 1
    cur_xy = (0.2, 0.0)
    while len(done) < n_target and slot_i < len(slots):
        todo = {c: v for c, v in dets.items() if c not in done and tries[c] <= m["max_retries"]}
        if not todo:
            if shots > 4:
                print("더 이상 찾을 큐브 없음")
                break
            mv.goto_motor(home)                         # 못 찾은 큐브가 있으면 다시 촬영
            dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}", det=det)
            shots += 1
            if args.one:
                dets = {k: v for k, v in dets.items() if k == args.one}
            if not {c for c in dets if c not in done and tries[c] <= m["max_retries"]}:
                print("재촬영해도 남은 큐브 없음")
                break
            continue
        c = order_nearest(todo, cur_xy)[0]
        x, y, yaw = todo[c]
        x, y = x + m["dx"], y + m["dy"]
        tries[c] += 1
        tc = time.perf_counter()
        try:
            ok, g = pick(mv, x, y, yaw, hover=args.hover)
        except ReachError as e:
            print(f"  {c}: {e}")
            log.log(color=c, x=f"{x:.4f}", y=f"{y:.4f}", yaw=f"{yaw:.1f}", attempt=tries[c],
                    success=0, elapsed_s=0, note="unreachable")
            tries[c] = 99
            continue
        if args.hover:
            done.append(c)
            continue
        if ok:
            place(mv, slots[slot_i])
            slot_i += 1
            done.append(c)
            cur_xy = slots[slot_i - 1]
        dt = time.perf_counter() - tc
        print(f"[{time.perf_counter() - t0:5.2f}s] {c}: {'성공' if ok else '실패'} "
              f"(그리퍼 {g:.1f}, {dt:.2f}s, 시도 {tries[c]})")
        log.log(color=c, x=f"{x:.4f}", y=f"{y:.4f}", yaw=f"{yaw:.1f}", attempt=tries[c],
                success=int(ok), elapsed_s=f"{dt:.2f}", note="" if ok else f"grip={g:.1f}")
        if not ok:
            mv.robot.gripper(m["gripper_open"])
            mv.goto_motor(home)                         # 팔 치우고 재촬영
            dets = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}", det=det)
            shots += 1
        elif m.get("reshoot_after_place") and len(done) < n_target:
            new = shoot(cam, H, ccfg, cfg, f"{log.run_id}_{shots}", det=det)
            shots += 1
            dets.update({k: v for k, v in new.items() if k not in done})
    total = time.perf_counter() - t0
    mv.goto_motor(home)
    print(f"\n===== 완료 {len(done)}/{n_target}  전체 {total:.2f}s =====")
    log.log(color="TOTAL", attempt=sum(min(t, m['max_retries'] + 1) for t in tries.values()),
            success=len(done), elapsed_s=f"{total:.2f}")


def run_instances(args, cfg, cam, H, ccfg, det: Detector, mv: Mover, log: TrialLog):
    """개체 단위 실행: 같은 색 여러 개, 목표 개수(5/9/0=빌 때까지), 3x3 자리, 놓을 때마다 재촬영(기본)."""
    m, task = cfg["motion"], cfg.get("task", {}) or {}
    home = cfg["home_pose"]
    slots = make_slots(cfg)
    n_goal = 1 if args.one else int(args.n if args.n is not None else task.get("n_cubes", 5))
    goal = n_goal if n_goal > 0 else len(slots)
    if goal > len(slots) and not args.hover:
        print(f"[주의] 목표 {goal}개 > 놓을 자리 {len(slots)}곳 -> {len(slots)}개까지만")
        goal = len(slots)
    reshoot = task.get("reshoot", "every")
    tracker = CubeTracker(match_dist=task.get("match_dist", 0.02), max_retries=m["max_retries"])
    state = dict(shots=0)

    def look(expect=None):
        insts, used = shoot_instances(cam, H, det, ccfg, cfg, f"{log.run_id}_{state['shots']}", expect=expect)
        state["shots"] += 1
        if args.one:
            insts = [d for d in insts if d["color"] == args.one]
        trusted = tracker.update(insts)
        return insts, used, trusted

    t0 = time.perf_counter()
    insts, used, _ = look(expect=n_goal or None)
    print(f"[{time.perf_counter() - t0:5.2f}s] 검출({used}) {len(insts)}개: " +
          ", ".join(f"{d['color']}({d['x']:.3f},{d['y']:.3f},{d['yaw']:.0f}d)" for d in insts))
    placed, slot_i, empty_shots, attempts = 0, 0, 0, 0
    cur_xy = (0.2, 0.0)
    while placed < goal:
        tr = tracker.next_target(cur_xy)
        if tr is None:
            # 남은 게 도달 불가 큐브뿐이면 1번만 다시 찍어 보고 끝냄 (홈 왕복 시간 절약)
            limit = 1 if any(t.unreachable for t in tracker.tracks) else task.get("max_empty_shots", 3)
            if args.hover or empty_shots >= limit:
                print("더 이상 찾을 큐브 없음")
                break
            mv.goto_motor(home)                         # 팔 치우고 다시 촬영
            look(expect=(goal - placed) if n_goal > 0 else None)
            empty_shots += 1
            continue
        empty_shots = 0
        x, y, yaw = tr.x + m["dx"], tr.y + m["dy"], tr.yaw
        tr.tries += 1
        attempts += 1
        tc = time.perf_counter()
        note = f"track={tr.id} det={tr.det.get('src', '?')}"
        try:
            ok, g = pick(mv, x, y, yaw, hover=args.hover)
        except ReachError as e:
            print(f"  #{tr.id} {tr.color}: {e}")
            log.log(color=tr.color, x=f"{x:.4f}", y=f"{y:.4f}", yaw=f"{yaw:.1f}", attempt=tr.tries,
                    success=0, elapsed_s=0, note=f"unreachable {note}")
            tr.unreachable = True
            continue
        if args.hover:
            tr.tries = 99                               # 다시 가지 않음
            placed += 1
            continue
        if ok:
            place(mv, slots[slot_i])
            cur_xy = slots[slot_i]
            slot_i += 1
            placed += 1
            tracker.remove(tr)
        dt = time.perf_counter() - tc
        print(f"[{time.perf_counter() - t0:5.2f}s] #{tr.id} {tr.color}: {'성공' if ok else '실패'} "
              f"(그리퍼 {g:.1f}, {dt:.2f}s, 시도 {tr.tries})  완료 {placed}/{goal}")
        log.log(color=tr.color, x=f"{x:.4f}", y=f"{y:.4f}", yaw=f"{yaw:.1f}", attempt=tr.tries,
                success=int(ok), elapsed_s=f"{dt:.2f}", note=note if ok else f"grip={g:.1f} {note}")
        if not ok:
            mv.robot.gripper(m["gripper_open"])
            mv.goto_motor(home)                         # 팔 치우고 재촬영
            look()
        elif placed < goal and reshoot == "every":
            # 놓은 직후(팔은 A4 위) 재촬영: 집을 때 밀린 큐브 위치를 갱신. 2개 이상 한꺼번에 사라지면 이전 목록 유지
            look(expect=len(tracker.tracks))
    total = time.perf_counter() - t0
    mv.goto_motor(home)
    print(f"\n===== 완료 {placed}/{goal}  전체 {total:.2f}s  (촬영 {state['shots']}회, 집기 시도 {attempts}회) =====")
    log.log(color="TOTAL", attempt=attempts, success=placed, elapsed_s=f"{total:.2f}",
            note=f"mode=instance shots={state['shots']} det={det.backend}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", metavar="COLOR")
    ap.add_argument("--hover", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--n", type=int, help="옮길 개수 (config task.n_cubes 대신). 0 = 빌 때까지")
    ap.add_argument("--legacy", action="store_true", help="원래 방식(색마다 1개, 5개)")
    ap.add_argument("--H", default=str(HERE / "H.npy"), help="호모그래피 파일 (기본 H.npy)")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    kin = SO101Kinematics.from_config(cfg)
    H = np.load(args.H)
    ccfg = load_colors()
    m = cfg["motion"]
    mode = "legacy" if args.legacy else (cfg.get("task", {}) or {}).get("mode", "legacy")
    det = Detector(cfg, ccfg)
    print(f"[run] 모드 {mode}, 검출기 {det.backend}" + (f" (요청 {det.requested})" if det.requested != det.backend else ""))
    if args.plan_only:
        plan_only(cfg, kin, H, ccfg, args.image, det, mode, args.n)
        return

    from camera import Camera
    from robot_io import Robot
    cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"],
                 exposure=cfg["camera"].get("exposure"))
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
    log = TrialLog(cfg["logging"]["trials_csv"])
    robot.set_motion_params(acceleration=m.get("acceleration"), velocity=m.get("velocity"))
    robot.torque(True)
    mv = Mover(robot, kin, cfg)
    home = cfg["home_pose"]

    try:
        mv.goto_motor(home)
        input(">>> Enter 를 누르면 시작 (타이머 시작)")
        if mode == "instance":
            run_instances(args, cfg, cam, H, ccfg, det, mv, log)
        else:
            run_legacy(args, cfg, cam, H, ccfg, det, mv, log)
    except KeyboardInterrupt:
        print("\n중단")
    finally:
        try:
            input(">>> Enter 를 누르면 토크 OFF 후 종료 (팔이 떨어지니 손으로 받치세요)")
        except (EOFError, KeyboardInterrupt):
            pass
        robot.disconnect()
        cam.release()


if __name__ == "__main__":
    main()
