"""픽셀(u,v) -> 로봇(x,y) 호모그래피 보정 + 티칭 도구.

[보정]  python calib_homography.py [--append]
  1) 바구니에 큐브 5개를 흩어 놓고, 팔은 카메라를 가리지 않게 치운다 (토크 OFF 상태).
  2) 'c' : 촬영 -> 색 검출로 큐브 픽셀 위치 기록 (못 잡은 큐브는 이미지에서 직접 클릭해 추가)
  3) 화면에 나오는 색 순서대로, 그리퍼를 손으로 그 큐브를 '집는 자세'(집게 사이 정중앙, 수직)로
     맞추고 SPACE -> 관절값 기록 -> FK 로 (x,y,z) 계산.   'n' : 이 점 건너뛰기
  4) 큐브 위치를 바꿔 2~3 반복 (총 8~15점, 바구니 구석까지 골고루)
  5) 'h' : H 계산 -> H.npy 저장, 점별 오차(mm) 출력, z_grasp 추천값 출력
  'u' : 마지막 점 삭제     'q' : 종료
  ※ 큐브 윗면을 보고 큐브 중심을 집는 자세로 보정하므로 높이(시차) 오차가 자동 보정된다.

[바구니 벽 측정]  python calib_homography.py --teach-basket
  토크 OFF. 그리퍼를 닫아 수직으로 세우고, 집게 끝을 바구니 테두리 윗면 꼭짓점 4곳에 둘레를 따라
  차례로 대며 Enter -> data/basket_rim.json (run.py 벽 충돌 검사가 사용). 바구니를 옮기면 다시 측정.

[티칭]  python calib_homography.py --teach
  토크 OFF, Enter 마다 모터 deg 와 FK (x,y,z) 출력 -> home_pose, place_slots, basket_corners 측정용
  'q' + Enter 종료. 결과는 logs/teach.txt 에 누적 저장.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import site_paths
from detect import COLOR_ORDER, DRAW_BGR, detect_pixels, draw, load_colors
from kinematics import ARM_JOINTS, SO101Kinematics

HERE = Path(__file__).resolve().parent
PTS_PATH = site_paths.P("data/calib_points.json")


def load_cfg():
    with open(site_paths.P("config.yaml")) as f:
        return yaml.safe_load(f)


def teach(cfg):
    from robot_io import Robot
    kin = SO101Kinematics.from_config(cfg)
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
    robot.torque(False)
    (HERE / "logs").mkdir(exist_ok=True)
    print("토크 OFF. 팔을 손으로 옮기고 Enter (q+Enter 종료)")
    try:
        while True:
            if input().strip().lower() == "q":
                break
            m = robot.read()
            T = kin.fk_motor(m)
            p = T[:3, 3]
            line = ("motor: {" + ", ".join(f"{k}: {m[k]:.1f}" for k in ARM_JOINTS + ['gripper']) + "}"
                    f"\n  FK xyz = [{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}]  접근방향 z성분 {T[2, 2]:+.2f}")
            print(line)
            with open(site_paths.P("logs/teach.txt"), "a") as f:
                f.write(time.strftime("%H:%M:%S ") + line + "\n")
    finally:
        robot.disconnect()


def teach_basket(cfg):
    from robot_io import Robot
    kin = SO101Kinematics.from_config(cfg)
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
    robot.torque(False)
    print("토크 OFF. 그리퍼를 닫고 수직으로 세워, 집게 끝을 바구니 테두리 윗면에 대고 Enter.")
    print("팔이 닿는 테두리만 한 방향으로 따라가며 2곳 이상 (꺾이는 모서리는 꼭 포함).")
    print("  예: A4 쪽 벽의 닿는 가장 먼 곳 -> 로봇 쪽 오른쪽 모서리 -> 로봇 쪽 왼쪽 모서리 -> 왼쪽 벽의 닿는 가장 먼 곳")
    print("  d+Enter 끝내기 (4곳을 다 돌아 닫힌 테두리면 c+Enter),  q+Enter 취소")
    pts, closed = [], False
    try:
        while True:
            k = input(f"점 {len(pts) + 1} > ").strip().lower()
            if k == "q":
                return
            if k in ("d", "c"):
                if len(pts) < 2:
                    print("  2곳 이상 필요")
                    continue
                closed = k == "c"
                break
            T = kin.fk_motor(robot.read())
            p = T[:3, 3]
            pts.append(p.tolist())
            print(f"  xyz = ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})" + ("  [주의] 그리퍼가 수직이 아님" if T[2, 2] > -0.9 else ""))
    finally:
        robot.disconnect()
    top = float(np.mean([p[2] for p in pts]))
    out = site_paths.P("data/basket_rim.json")
    out.parent.mkdir(exist_ok=True)
    json.dump({"rim_xy": [p[:2] for p in pts], "wall_top_z": top, "points_xyz": pts, "closed": closed,
               "measured": time.strftime("%Y-%m-%d %H:%M")}, open(out, "w"), indent=1)
    print(f"저장: {out.relative_to(HERE)}  벽 윗면 z 평균 {top:.3f} (편차 {np.ptp([p[2] for p in pts]) * 100:.1f}cm)")


def compute_H(points):
    uv = np.array([p["uv"] for p in points], np.float64)
    xy = np.array([p["xyz"][:2] for p in points], np.float64)
    H, _ = cv2.findHomography(uv, xy, 0)
    pred = cv2.perspectiveTransform(uv.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(pred - xy, axis=1) * 1000
    return H, err


def calibrate(cfg, append):
    from camera import Camera
    from robot_io import Robot
    kin = SO101Kinematics.from_config(cfg)
    ccfg = load_colors() if site_paths.P("colors.json").exists() else None
    cam = Camera(cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"],
                 exposure=cfg["camera"].get("exposure"))
    robot = Robot(cfg["robot"]["port"], cfg["robot"]["id"])
    robot.torque(False)
    wcam = None                  # 손목 카메라가 있으면 '집는 자세' 순간의 손목 화면도 저장 (추종 목표를 맞추는 자료)
    try:
        wcam = Camera(cfg["camera"].get("wrist_index", "/dev/cam_wrist"), 640, 480)
    except Exception as e:  # noqa: BLE001
        print(f"[calib] 손목 카메라 없음 -> 손목 화면은 저장하지 않음 ({e})")

    points = json.load(open(PTS_PATH)) if append and PTS_PATH.exists() else []
    pending = []                 # [(label, (u,v))]  촬영 후 아직 관절 기록 안 된 점
    shot = None
    win = "calib_homography"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_mouse(ev, x, y, _f, _p):
        if ev == cv2.EVENT_LBUTTONDOWN and shot is not None:
            pending.append((f"click{len(points) + len(pending)}", (float(x), float(y))))
            print(f"클릭 점 추가 ({x},{y})")

    cv2.setMouseCallback(win, on_mouse)
    print(__doc__)
    try:
        while True:
            frame = cam.read(flush=1)
            base = shot if shot is not None else frame
            vis = base.copy()
            if ccfg and ccfg.get("roi"):
                cv2.polylines(vis, [np.array(ccfg["roi"], np.int32)], True, (255, 255, 255), 1)
            for p in points:
                cv2.drawMarker(vis, tuple(int(a) for a in p["uv"]), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
            for i, (lab, (u, v)) in enumerate(pending):
                col = DRAW_BGR.get(lab, (255, 0, 255))
                cv2.circle(vis, (int(u), int(v)), 9 if i == 0 else 5, col, 2)
            if pending:
                msg = f"[{len(points)} pts] move gripper onto '{pending[0][0]}' -> SPACE (n=skip)"
            else:
                msg = f"[{len(points)} pts] c=shoot  h=compute H  u=undo  q=quit"
            cv2.putText(vis, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vis, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            # 오른쪽 아래에 실시간 화면(작게)
            small = cv2.resize(frame, (frame.shape[1] // 4, frame.shape[0] // 4))
            vis[-small.shape[0]:, -small.shape[1]:] = small
            cv2.imshow(win, vis)
            k = cv2.waitKey(30) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("c"):
                shot = cam.read()
                pending.clear()
                if ccfg:
                    px = detect_pixels(shot, ccfg)
                    pending.extend((c, (px[c]["u"], px[c]["v"])) for c in COLOR_ORDER if c in px)
                    print("검출:", [c for c, _ in pending], "- 빠진 큐브는 클릭으로 추가")
                else:
                    print("colors.json 없음 -> 큐브 윗면 중심을 클릭하세요")
            elif k == ord(" ") and pending:
                m = robot.read()
                T = kin.fk_motor(m)
                lab, uv = pending.pop(0)
                points.append({"label": lab, "uv": list(uv), "xyz": T[:3, 3].tolist(),
                               "motor": m, "tilt_z": float(T[2, 2])})
                print(f"기록 {len(points)}: {lab} uv=({uv[0]:.0f},{uv[1]:.0f}) "
                      f"xyz=({T[0, 3]:.4f},{T[1, 3]:.4f},{T[2, 3]:.4f})"
                      + ("  [주의] 그리퍼가 수직이 아님" if T[2, 2] > -0.9 else ""))
                if wcam is not None:
                    try:
                        wp = site_paths.D("data/calib_wrist") / f"{time.strftime('%m%d_%H%M%S')}_{lab}.png"
                        wp.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(wp), wcam.read())
                        points[-1]["wrist_img"] = wp.name
                    except Exception as e:  # noqa: BLE001
                        print(f"  손목 화면 저장 실패(무시): {e}")
                PTS_PATH.parent.mkdir(parents=True, exist_ok=True)
                json.dump(points, open(PTS_PATH, "w"), indent=1)
                if not pending:
                    shot = None
            elif k == ord("n") and pending:
                pending.pop(0)
                if not pending:
                    shot = None
            elif k == ord("u") and points:
                print("삭제:", points.pop()["label"])
                json.dump(points, open(PTS_PATH, "w"), indent=1)
            elif k == ord("h"):
                if len(points) < 4:
                    print("점이 4개 이상 필요")
                    continue
                H, err = compute_H(points)
                np.save(site_paths.P("H.npy"), H)
                for p, e in zip(points, err):
                    print(f"  {p['label']:8s} 오차 {e:5.1f} mm" + ("  <-- 큼, 'u' 로 지우고 재측정 고려" if e > 8 else ""))
                zs = [p["xyz"][2] for p in points]
                print(f"H.npy 저장. 평균 오차 {err.mean():.1f}mm, 최대 {err.max():.1f}mm")
                print(f"z 평균 {np.mean(zs):.4f} (표준편차 {np.std(zs) * 1000:.1f}mm) "
                      f"-> config.yaml motion.z_grasp 에 넣으세요")
    finally:
        cam.release()
        if wcam is not None:
            wcam.release()
        robot.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teach", action="store_true")
    ap.add_argument("--teach-basket", action="store_true", help="바구니 테두리 4꼭짓점 측정 -> data/basket_rim.json")
    ap.add_argument("--append", action="store_true", help="기존 data/calib_points.json 에 이어서 기록")
    ap.add_argument("--recompute", action="store_true", help="저장된 점으로 H 만 다시 계산")
    a = ap.parse_args()
    cfg = load_cfg()
    if a.teach_basket:
        teach_basket(cfg)
    elif a.teach:
        teach(cfg)
    elif a.recompute:
        pts = json.load(open(PTS_PATH))
        H, err = compute_H(pts)
        np.save(site_paths.P("H.npy"), H)
        print(f"H.npy 저장 ({len(pts)}점) 평균 오차 {err.mean():.1f}mm 최대 {err.max():.1f}mm")
    else:
        calibrate(cfg, a.append)
