"""로봇이 스스로 움직여서 하는 좌표 변환 보정 (사람이 팔을 잡아 주지 않음).

  python calib_auto.py --dry      # 로봇·카메라 없이 계획만 확인 (자리 목록, 도달 여부)
  python calib_auto.py            # 실제 실행

준비: 바구니를 책상에서 치운다(벽 위치를 모르는 상태라 부딪힐 수 있음). 로봇 주변 40cm 를 비운다. 초록 큐브 1개.

순서
  1) 집는 높이 맞추기: 첫 자리에서 집게를 벌리고 5mm 씩 내려가며, 사람이 보고 '큐브 옆면 가운데를 잡을 높이'에서 ok.
  2) 큐브 받기: 사람이 초록 큐브를 집게 사이에 놓고 Enter -> 집음.
  3) 자리마다: 큐브를 내려놓고 -> 팔을 옆으로 치우고 -> 위 카메라로 큐브를 찍고 -> 돌아와 다시 집는다.
     (내려놓은 순간의 팔 위치 <-> 위 카메라의 큐브 화소) 가 한 점. 집게를 벌린 채 큐브 위에 있을 때 손목 화면도 저장.
  4) 좌표 변환 H.npy 계산·저장, 점별 오차 출력.

안전: 이동은 run.Mover 를 그대로 쓴다(느린 속도, 명령-실제 차이가 크면 정지). 오류·Ctrl+C 때는 토크를 켠 채 끝나므로
      주변을 정리한 뒤 python run.py --rest 로 내린다.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time

import cv2
import numpy as np
import yaml

import site_paths
from detect import color_mask, load_colors
from kinematics import ARM_JOINTS, SO101Kinematics
from run import Abort, Mover, ReachError

CUBE = "green"            # 책상·종이와 헷갈리지 않는 색
Z_CARRY = 0.12            # 옮길 때 높이 (바구니가 없으므로 낮게)
GRIP_H = 0.008            # 큐브를 잡을 때 집게 끝이 책상에서 떠 있는 높이 (m)
PLACE_CLEAR = 0.003       # 내려놓을 때: 집은 높이보다 이만큼 위에서 놓음 (m)
OPEN = 45.0               # 놓을 때·다시 집으러 갈 때 집게 벌림
VIEW_PAN = 70.0           # 찍을 때 팔을 돌려 치우는 각도 (도)
PRESS = tuple(round(0.015 - 0.005 * i, 3) for i in range(11))  # 책상 높이를 잴 때 내려가는 명령 높이 +15 ~ -35mm (닿으면 거기서 멈춤)
JAW_OPEN = 1.5           # 닫은 집게 값이 이만큼 넘게 커지면 집게 끝이 책상에 눌려 벌어진 것 = 닿음 (팔은 안 멈추고 집게만 밀림, 12/09 실측)
STALL = 0.008            # 실제 높이가 명령보다 이만큼 넘게 위에 남으면 책상에 닿은 것 (허공에서는 2~4mm 차이, 12/09 실측)
_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class FakeRobot:
    """--dry 용: 보낸 목표를 그대로 현재 위치로 돌려준다."""

    def __init__(self, pose):
        self.p = {k: float(v) for k, v in pose.items()}

    def read(self):
        return dict(self.p)

    def write(self, goal):
        self.p.update({k: float(v) for k, v in goal.items()})

    def gripper(self, value, wait=0.0):
        self.p["gripper"] = float(value)
        return 9.0 if value < 5 else float(value)

    def hold_on_exit(self):
        pass

    def disconnect(self):
        pass


def make_grid(kin, cfg, max_tilt=8.0, z=0.03):
    """책상 위 보정 자리 (로봇 좌표 m). 집는 높이에서 집게가 거의 수직인 곳만 (기울여 놓으면 큐브가 눕으면서 밀려 다시 못 집음, 12/09).
    가까운 줄부터 지그재그."""
    out = []
    xs = (0.17, 0.22, 0.27, 0.32)
    ys = (-0.21, -0.13, -0.05, 0.04, 0.12, 0.20, 0.28)
    seed = kin.motor_to_q(cfg["home_pose"])
    for i, y in enumerate(ys):
        row = []
        for x in xs:
            lo = kin.ik_down(x, y, z, None, q_seed=seed, max_tilt_deg=max_tilt)
            hi = kin.ik_down(x, y, Z_CARRY, None, q_seed=seed, max_tilt_deg=70)
            if lo.ok and hi.ok:
                row.append((x, y))
        out += row if i % 2 == 0 else row[::-1]
    return out


def find_cube(img, ccfg):
    """위 카메라 화면에서 초록 큐브 -> (u, v, 면적, 후보 수). 없으면 None."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    r = ccfg["colors"][CUBE]
    m = color_mask(hsv, r["lo"], r["hi"])
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, _K), cv2.MORPH_CLOSE, _K)
    cs = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if 250 <= cv2.contourArea(c) <= 2500]
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    M = cv2.moments(c)
    return M["m10"] / M["m00"], M["m01"] / M["m00"], float(cv2.contourArea(c)), len(cs)


class Rig:
    def __init__(self, mv: Mover, robot, kin, cfg, dry):
        self.mv, self.robot, self.kin, self.cfg, self.dry = mv, robot, kin, cfg, dry

    def tool(self):
        """관절 실측값으로 계산한 집게 끝 (명령이 아니라 실제 자세)."""
        return self.kin.fk_motor(self.robot.read())

    def go(self, x, y, z, tol=None, step=0.02):
        self.mv.follow(self.mv.line(self.mv.q, (x, y, z), step=step), tol=tol)

    def lift(self):
        p = self.mv.tool(self.mv.q)
        if p[2] < Z_CARRY - 0.005:
            self.go(p[0], p[1], Z_CARRY)

    def over(self, x, y):
        self.lift()
        self.go(x, y, Z_CARRY, step=0.03)

    def probe(self, x, y):
        """집게를 닫은 채 책상을 살짝 눌러 그 자리의 책상 높이(FK z)를 잰다. 못 재면 None."""
        mv = self.mv
        self.over(x, y)
        self.go(x, y, 0.03)
        v0 = mv.vmax
        mv.vmax = min(v0, 15.0)                       # 닿는 구간은 아주 천천히
        z_desk = None
        try:
            log, gap_prev, g0 = [], None, None
            for z_cmd in PRESS:
                self.go(x, y, z_cmd, step=0.005)
                time.sleep(0.0 if self.dry else 0.5)
                now = self.robot.read()
                z_act = float(self.kin.fk_motor(now)[2, 3])
                if self.dry:
                    z_act = 0.0
                cmd = self.kin.q_to_motor(mv.q)
                lag = max(ARM_JOINTS, key=lambda j: abs(now[j] - cmd[j]))
                g = float(now["gripper"])
                g0 = g if g0 is None else g0
                load = ""
                try:
                    L = self.robot.bus.sync_read("Present_Load", normalize=False)
                    load = " 부하 " + "/".join(str(int(L[j])) for j in ("shoulder_lift", "elbow_flex", "wrist_flex", "gripper"))
                except Exception:  # noqa: BLE001
                    pass
                log.append(f"{z_cmd * 1000:+.0f}->{z_act * 1000:+.1f} 집게 {g:.1f}{load}")
                gap = z_act - z_cmd
                if self.dry or g - g0 > JAW_OPEN or gap > STALL or (gap_prev is not None and gap - gap_prev > 0.0035):
                    z_desk = z_act
                    break
                gap_prev = gap
            print("      명령 z -> 실제 z mm, 집게 값, 부하(어깨/팔꿈치/손목/집게):\n        " + "\n        ".join(log))
        finally:
            mv.vmax = v0
        self.go(x, y, 0.03)
        return z_desk

    def settle_z(self, x, y, z_goal):
        """집게 끝의 '실제' 높이가 z_goal 이 되도록 (처짐만큼 명령을 고쳐서) 내려간다. 실제 자세(4x4) 반환."""
        fine = self.mv.m["tol_fine"]
        self.go(x, y, max(z_goal, 0.0) + 0.02)
        z_cmd = z_goal
        for _ in range(3):
            self.go(x, y, z_cmd, tol=fine, step=0.005)
            time.sleep(0.0 if self.dry else 0.3)
            T = self.tool()
            e = z_goal - float(T[2, 3])
            if abs(e) < 0.002:
                break
            z_cmd = float(np.clip(z_cmd + e, z_goal - 0.012, z_goal + 0.012))
        return T

    def view(self, y):
        """찍을 때 팔을 큐브 반대쪽으로 돌려 치운 자세로."""
        pose = dict(self.cfg["home_pose"])
        pose["shoulder_pan"] = VIEW_PAN if y >= 0 else -VIEW_PAN      # +pan = 로봇 오른쪽(-y)
        pose.pop("gripper", None)
        self.mv.follow([self.kin.motor_to_q(pose)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="로봇·카메라 없이 흐름과 도달 여부만 확인")
    ap.add_argument("--probe-only", action="store_true", help="책상 높이만 재고 끝냄 (큐브 없이 하는 예행연습)")
    ap.add_argument("--max-points", type=int, default=0, help="자리 수 제한 (0 = 전부)")
    ap.add_argument("--z-grip", type=float, default=None, help="집는 높이(집게 끝 실제 높이, m)를 직접 지정 -> 높이 맞추기 단계를 건너뜀")
    ap.add_argument("--max-tilt", type=float, default=8.0, help="집는 높이에서 집게 기울기가 이보다 큰 자리는 빼기 (도)")
    ap.add_argument("--y-max", type=float, default=9.0, help="이 값보다 왼쪽(+y)인 자리는 빼기 (m)")
    ap.add_argument("--vmax", type=float, default=50.0, help="관절 속도 상한 (도/s)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(site_paths.P("config.yaml")))
    ccfg = load_colors()
    kin = SO101Kinematics.from_config(cfg)
    m = cfg["motion"]
    grid = [p for p in make_grid(kin, cfg, args.max_tilt) if p[1] <= args.y_max]
    if args.max_points:
        grid = grid[:: max(1, len(grid) // args.max_points)][: args.max_points]
    print(f"보정 자리 {len(grid)}곳: " + " ".join(f"({x:.2f},{y:+.2f})" for x, y in grid))

    cam = wcam = None
    if args.dry:
        robot = FakeRobot(cfg["rest_pose"])
    else:
        from camera import Camera
        from robot_io import Robot
        cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"], exposure=cfg["camera"].get("exposure"))
        try:
            wcam = Camera(cfg["camera"].get("wrist_index", "/dev/cam_wrist"), 640, 480)
        except Exception as e:  # noqa: BLE001
            print(f"손목 카메라 없음 -> 손목 화면은 저장하지 않음 ({e})")
        input(">>> 바구니를 치웠고, 초록 큐브를 손에 들었고, 로봇 주변 40cm 가 비어 있으면 Enter (멈추려면 언제든 Ctrl+C)")
        while not args.probe_only and find_cube(cam.read(flush=5), ccfg) is not None:
            input(">>> 화면에 초록색이 보입니다. 초록 큐브를 화면 밖으로 치우고 Enter")
        robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
        robot.set_motion_params(acceleration=m.get("acceleration"), velocity=m.get("velocity"))
        robot.torque(True)

    mv = Mover(robot, kin, cfg, None, slow=True)
    mv.vmax, mv.amax = (5000.0, 1e5) if args.dry else (args.vmax, 3 * args.vmax)
    mv.bias_max = min(mv.bias_max, 3.0)               # 큐브가 책상에 닿은 채로 세게 누르지 않게
    rig = Rig(mv, robot, kin, cfg, args.dry)
    wait = (lambda s: None) if args.dry else time.sleep
    aborted, finished = False, False
    points, desk = [], {}
    t_start = time.time()
    try:
        mv.goto_motor(cfg["home_pose"], grip=m["gripper_close"], check=False)
        g_empty = robot.read()["gripper"]
        print(f"빈손으로 닫은 집게 값 {g_empty:.1f}")

        # ---- (선택) 책상 높이를 집게로 눌러 재 보기. 12/09: 팔이 멈추지 않아 판정이 안 됨 -> 기본 흐름에서는 쓰지 않음
        if args.probe_only:
            print("\n[예행연습] 책상 높이 재기 (집게를 닫고 살짝 누름)")
        for i, (x, y) in enumerate(grid if args.probe_only else []):
            try:
                z = rig.probe(x, y)
            except ReachError as e:
                print(f"  {i + 1:2d}/{len(grid)} ({x:.2f},{y:+.2f}) 건너뜀: {e}")
                continue
            if z is None:
                print(f"  {i + 1:2d}/{len(grid)} ({x:.2f},{y:+.2f}) 책상에 닿지 않음 -> 이 자리는 쓰지 않음")
                continue
            if z > 0.02:
                print(f"  {i + 1:2d}/{len(grid)} ({x:.2f},{y:+.2f}) 높이 {z * 1000:+.0f}mm: 책상 위에 뭔가 있음 -> 이 자리는 쓰지 않음")
                continue
            desk[(x, y)] = z
            print(f"  {i + 1:2d}/{len(grid)} ({x:.2f},{y:+.2f}) 책상 높이 {z * 1000:+.1f}mm")
        if desk:
            zs = np.array(list(desk.values())) * 1000
            print(f"  책상 높이: 평균 {zs.mean():+.1f}mm, 범위 {zs.min():+.1f} ~ {zs.max():+.1f}mm ({len(desk)}곳)")
            if not args.dry:
                json.dump([dict(x=x, y=y, z=z) for (x, y), z in desk.items()], open(site_paths.P("data/desk_height.json"), "w"), indent=1)
        todo = list(grid)
        if args.probe_only:
            rig.lift()
            mv.goto_motor(cfg["home_pose"], check=False)
            mv.goto_motor(cfg["rest_pose"], check=False)
            finished = True
            return

        # ---- 2) 큐브 받기
        x0, y0 = min(todo, key=lambda p: abs(p[0] - 0.22) + abs(p[1] + 0.05))
        print(f"\n[1/2] 집는 높이 맞추기 + 큐브 받기: ({x0:.2f},{y0:+.2f}) 에서 집게를 벌리고 내려갑니다")
        rig.over(x0, y0)
        robot.write({"gripper": OPEN})
        skip_z = args.dry or args.z_grip is not None
        z = 0.06
        rig.go(x0, y0, z, tol=m["tol_fine"])
        if args.z_grip is not None:
            rig.settle_z(x0, y0, args.z_grip)
            z = float(mv.tool(mv.q)[2])
        if not skip_z:
            print("  집게 끝이 책상에서 1cm쯤 떠서, 책상에 놓인 큐브의 옆면 가운데를 잡을 높이가 되도록 맞춥니다.\n"
                  f"  ({CUBE} 큐브를 집게 사이에 대 보면서 맞추면 됩니다. 손은 움직일 때 빼 주세요)")
        while not skip_z:
            print(f"  지금 집게 끝 높이(팔 계산값) {rig.tool()[2, 3] * 1000:+.0f}mm")
            a = input("  >>> Enter = 5mm 내림 | u = 5mm 올림 | 숫자 = 그만큼 이동(mm, 음수는 내림) | ok = 이 높이로 결정 : ").strip().lower()
            if a == "ok":
                break
            try:
                dz = -0.005 if a == "" else 0.005 if a == "u" else float(a) / 1000.0
            except ValueError:
                continue
            z_new = float(np.clip(z + np.clip(dz, -0.02, 0.02), -0.07, 0.10))
            try:
                rig.go(x0, y0, z_new, tol=m["tol_fine"], step=0.005)
                z = z_new
            except ReachError as e:
                print(f"  더 못 감: {e}")
        z_grip = 0.02 if args.dry else float(rig.tool()[2, 3])      # 실제 자세로 계산한 높이
        print(f"집는 높이 결정: 집게 끝 {z_grip * 1000:+.1f}mm (명령 {z * 1000:+.0f}mm). 강의실 설정의 z_grasp 는 +25mm")
        if not args.dry:
            json.dump(dict(z_grip=z_grip, z_cmd=z, at=[x0, y0], time=time.strftime("%Y-%m-%d %H:%M")),
                      open(site_paths.P("data/desk_height.json"), "w"), indent=1)
            input(f"  >>> {CUBE} 큐브를 책상 위, 두 집게 사이 정중앙에 놓고 손을 뺀 뒤 Enter (집게가 닫힙니다)")
        g_hold = robot.gripper(m["gripper_close"], wait=0.0 if args.dry else 0.6)
        print(f"큐브를 잡은 집게 값 {g_hold:.1f} (빈손 {g_empty:.1f})")
        if g_hold < g_empty + 2.0:
            raise Abort("큐브가 잡히지 않았습니다 (집게 값이 빈손과 같음)")
        g_min = (g_hold + g_empty) / 2

        # ---- 3) 자리마다 놓고 찍고 다시 집기
        z_put = z_grip + PLACE_CLEAR
        print(f"\n[2/2] {len(todo)}곳에 놓고 찍기 (놓는 높이 {z_put * 1000:+.1f}mm)")
        wdir = site_paths.D("data/calib_wrist")
        idir = site_paths.D("data/calib_top")
        todo = [(x0, y0)] + [p for p in todo if p != (x0, y0)]
        for i, (x, y) in enumerate(todo):
            rig.over(x, y)
            T = rig.settle_z(x, y, z_put)
            q_put = mv.q.copy()
            robot.gripper(OPEN, wait=0.0 if args.dry else 0.5)
            T = rig.tool()                             # 놓은 순간의 실제 자세
            motor = robot.read()
            rec = dict(label=f"auto{i}", xyz=T[:3, 3].tolist(), motor=motor, tilt_z=float(T[2, 2]),
                       z_grip=z_grip, target=[x, y])
            if wcam is not None:
                wp = wdir / f"{time.strftime('%m%d_%H%M%S')}_auto{i}.png"
                cv2.imwrite(str(wp), wcam.read())
                rec["wrist_img"] = wp.name
            rig.lift()
            q_over = mv.q.copy()
            uv = None
            for side in (y, -y if y != 0 else -1.0):   # 가려서 안 보이면 반대쪽으로 치우고 다시
                rig.view(side)
                if args.dry:
                    uv = (320.0 - 900 * y, 480.0 - 900 * x)
                    break
                wait(0.4)
                got = [find_cube(cam.read(flush=4), ccfg) for _ in range(3)]
                got = [g for g in got if g is not None]
                if len(got) >= 2:
                    uv = tuple(np.median(np.array([g[:2] for g in got]), 0))
                    if max(g[3] for g in got) > 1:
                        print("    [주의] 초록 후보가 여러 개 보임 -> 가장 큰 것을 씀")
                    cv2.imwrite(str(idir / f"auto{i}.png"), cam.read())
                    break
            if uv is not None:
                rec["uv"] = [float(uv[0]), float(uv[1])]
                points.append(rec)
                if not args.dry:
                    json.dump(points, open(site_paths.P("data/calib_points.json"), "w"), indent=1)
                print(f"  {i + 1:2d}/{len(todo)} 놓은 자리 ({T[0, 3]:.3f},{T[1, 3]:+.3f}) 높이 {T[2, 3] * 1000:+.0f}mm "
                      f"기울기 {math.degrees(math.acos(min(1.0, -T[2, 2]))):.0f}도 -> 화소 ({uv[0]:.1f},{uv[1]:.1f})")
            else:
                print(f"  {i + 1:2d}/{len(todo)} ({x:.2f},{y:+.2f}) 큐브가 화면에서 안 보임 -> 이 점은 버림")
            mv.follow([q_over])                         # 큐브 위로 돌아와 다시 집기
            robot.write({"gripper": OPEN})
            mv.follow(mv.line(mv.q, mv.tool(q_put), step=0.01), tol=m["tol_fine"])
            g = robot.gripper(m["gripper_close"], wait=0.0 if args.dry else 0.6)
            if g < g_min and i < len(todo) - 1:        # 못 집음 -> 처음 자리로 가서 사람에게 다시 받는다
                print(f"    다시 집지 못함 (집게 값 {g:.1f}, 기준 {g_min:.1f}) -> ({x0:.2f},{y0:+.2f}) 에서 다시 받습니다")
                robot.gripper(OPEN, wait=0.3)
                rig.over(x0, y0)
                rig.settle_z(x0, y0, z_grip)
                input(f"  >>> {CUBE} 큐브를 집어다가 두 집게 사이 정중앙(책상 위)에 놓고 손을 뺀 뒤 Enter (집게가 닫힙니다)")
                g = robot.gripper(m["gripper_close"], wait=0.6)
                if g < g_min:
                    raise Abort(f"큐브가 잡히지 않았습니다 (집게 값 {g:.1f})")
        # 큐브를 마지막 자리에 내려놓고 끝
        robot.gripper(OPEN, wait=0.0 if args.dry else 0.5)
        rig.lift()
        mv.goto_motor(cfg["home_pose"], check=False)
        mv.goto_motor(cfg["rest_pose"], check=False)
        finished = True
    except Abort as e:
        aborted = True
        print(f"\n[정지] {e}")
    except KeyboardInterrupt:
        aborted = True
        mv.halt()
        print("\n[정지] Ctrl+C")
    except Exception:
        aborted = True
        mv.halt()
        raise
    finally:
        if aborted:
            robot.hold_on_exit()
            print("토크를 켠 채 종료합니다 (팔은 그 자리에 고정). 주변을 정리한 뒤:  python run.py --rest")
        robot.disconnect()
        for c in (cam, wcam):
            if c is not None:
                c.release()
        print(f"걸린 시간 {time.time() - t_start:.0f}s, 최대 추종 오차 {mv.max_track:.1f}도")
        solve(points, write=not args.dry)


def solve(points, write=True):
    """모은 점으로 좌표 변환을 계산. 4점 이상이면 저장."""
    pts = [p for p in points if "uv" in p]
    if len(pts) < 6:
        print(f"점이 {len(pts)}개뿐이라 좌표 변환을 저장하지 않습니다 (6개 이상 필요).")
        return None
    uv = np.array([p["uv"] for p in pts], np.float64)
    xy = np.array([p["xyz"][:2] for p in pts], np.float64)
    H, _ = cv2.findHomography(uv, xy, 0)
    err = np.linalg.norm(cv2.perspectiveTransform(uv.reshape(-1, 1, 2), H).reshape(-1, 2) - xy, axis=1) * 1000
    loo = []                                            # 한 점씩 빼고 맞춘 뒤 그 점을 예측 (처음 보는 자리의 오차)
    for i in range(len(pts)):
        k = [j for j in range(len(pts)) if j != i]
        Hi, _ = cv2.findHomography(uv[k], xy[k], 0)
        loo.append(float(np.linalg.norm(cv2.perspectiveTransform(uv[i].reshape(1, 1, 2), Hi).reshape(2) - xy[i]) * 1000))
    for p, e, l in zip(pts, err, loo):
        print(f"  {p['label']:7s} ({p['xyz'][0]:.3f},{p['xyz'][1]:+.3f}) 맞춤 오차 {e:4.1f}mm  빼고 예측 {l:4.1f}mm" + ("  <-- 큼" if l > 10 else ""))
    print(f"좌표 변환: {len(pts)}점, 맞춤 오차 평균 {err.mean():.1f}mm 최대 {err.max():.1f}mm / 빼고 예측 평균 {np.mean(loo):.1f}mm 최대 {np.max(loo):.1f}mm")
    if write:
        Hp = site_paths.P("H.npy")
        if Hp.exists():
            shutil.copy(Hp, site_paths.P("H_prev.npy"))
        np.save(Hp, H)
        print(f"저장: {Hp}")
    return H


if __name__ == "__main__":
    main()
