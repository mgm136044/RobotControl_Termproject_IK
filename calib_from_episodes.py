"""녹화한 LeRobot 에피소드(텔레오퍼레이션)로 호모그래피·집기 높이·그리퍼 값 보정.

사람이 리더 팔로 큐브를 집은 순간의 팔로워 관절값(FK -> 로봇 x,y,z)과, 그 직전 탑뷰 화면에서
그 큐브의 위치(u,v)를 짝지어 H 를 구한다. A4 에 놓은 순간(놓은 큐브의 화면 위치 <-> 놓을 때 FK)도
보조 점으로 써서 바구니 밖까지 H 가 틀어지지 않게 한다.

  python calib_from_episodes.py mgm136044/term-cube5_20261208_145348            # 결과만 출력
  python calib_from_episodes.py mgm136044/term-cube5_20261208_145348 --write    # H.npy, data/calib_points_episodes.json 저장

전제
- 에피소드를 찍을 때와 카메라 위치가 같아야 한다 (colors.json 의 roi 도 그 화면 기준).
- 큐브 위치가 에피소드마다 다양할수록 정확하다. 같은 자리만 반복하면 그 자리 근처만 맞는다.
- 사람이 집는 위치는 큐브 중심에서 1cm 안팎 흩어지므로, 점이 많을수록 평균이 정확해진다.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import site_paths
from detect import COLOR_ORDER, detect_pixels, load_colors
from kinematics import ARM_JOINTS, SO101Kinematics

HERE = Path(__file__).resolve().parent

# 팔로워 그리퍼 값(0 닫힘 ~ 100 열림)으로 집기/놓기 판정. 12/08 데이터: 큐브 잡음 8~9, 빈손 닫힘 1~3
HOLD_BAND = (5.5, 13.5)
OPEN_MIN = 15.0
MIN_HOLD_FRAMES = 10
OUTLIER_MM = 25.0


def load_episodes(repo_id, cam_key):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(repo_id)
    files = sorted(glob.glob(str(Path(ds.root) / "data" / "*" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_values("index").reset_index(drop=True)
    state = np.stack(df["observation.state"].values).astype(float)

    def frame(i):
        t = ds[int(i)][cam_key]
        return np.ascontiguousarray((t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[:, :, ::-1])

    return df, state, frame


def paper_roi(img, basket_roi):
    """바구니 오른쪽의 흰 종이(A4) 영역 (볼록 껍질, 위에 놓인 큐브 포함)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 50) & (hsv[..., 2] > 140)).astype(np.uint8) * 255
    m[:, : int(max(p[0] for p in basket_roi)) + 40] = 0
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2).tolist()


def hold_runs(g):
    hold = (g >= HOLD_BAND[0]) & (g <= HOLD_BAND[1])
    runs, a = [], None
    for k, h in enumerate(np.append(hold, False)):
        if h and a is None:
            a = k
        elif not h and a is not None:
            if k - a >= MIN_HOLD_FRAMES and g[max(0, a - 45):a].max(initial=0) >= OPEN_MIN:
                runs.append((a, k))
            a = None
    return runs


def extract(df, state, frame, kin, ccfg):
    """에피소드별 집기/놓기 이벤트 -> 대응점."""
    def fk(i):
        return kin.fk_motor(dict(zip(ARM_JOINTS, state[i, :5])))

    events = []
    for ep, d in df.groupby("episode_index"):
        idx = d.index.values
        g = state[idx, 5]
        runs = hold_runs(g)
        prev = detect_pixels(frame(idx[0]), ccfg)              # 휴식 자세: 바구니가 다 보임
        ep_ev = []
        for a, b in runs:
            rel = idx[min(b, len(idx) - 1)]                      # 놓는 순간: 팔이 A4 위라 바구니가 보임
            cur = detect_pixels(frame(rel), ccfg)
            gone = [c for c in prev if c not in cur]
            T, Tr = fk(idx[a]), fk(rel)
            ep_ev.append(dict(ep=int(ep), t=round(a / 30, 1), color=gone[0] if len(gone) == 1 else None,
                              uv=[prev[gone[0]]["u"], prev[gone[0]]["v"]] if len(gone) == 1 else None,
                              grasp=T[:3, 3].tolist(), tilt=float(np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1)))),
                              release=Tr[:3, 3].tolist(), grip_hold=float(np.median(g[a:b])),
                              grip_open=float(g[max(0, a - 30):a].max()), next_frame=None,
                              index=int(idx[a]), rel_index=int(rel), joints=state[idx[a], :6].tolist(),
                              R=T[:3, :3].tolist()))
            prev = cur
        # 놓은 큐브의 화면 위치: 다음 집기 순간(팔이 바구니 안) 또는 마지막 프레임에서 찾는다
        for k, e in enumerate(ep_ev):
            fi = idx[runs[k + 1][0]] if k + 1 < len(ep_ev) else idx[-1]
            img = frame(fi)
            proi = paper_roi(img, ccfg["roi"])
            e["uv_paper"] = None
            if e["color"] and proi and e["release"][2] < 0.03:   # 높이서 떨어뜨린 건 굴러서 제외
                px = detect_pixels(img, dict(ccfg, roi=proi, floor_roi=None), [e["color"]])
                if e["color"] in px:
                    e["uv_paper"] = [px[e["color"]]["u"], px[e["color"]]["v"]]
        events += ep_ev
    return events


def proj(H, uv):
    return cv2.perspectiveTransform(np.float64(uv).reshape(-1, 1, 2), H).reshape(-1, 2)


def fit_robust(ub, xb, ua, xa):
    kb, ka = np.ones(len(ub), bool), np.ones(len(ua), bool)
    for _ in range(5):
        H = cv2.findHomography(np.vstack([ub[kb], ua[ka]]), np.vstack([xb[kb], xa[ka]]), 0)[0]
        nb = np.linalg.norm(proj(H, ub) - xb, axis=1) * 1000 < OUTLIER_MM
        na = (np.linalg.norm(proj(H, ua) - xa, axis=1) * 1000 < OUTLIER_MM) if len(ua) else ka
        if (nb == kb).all() and (na == ka).all():
            break
        kb, ka = nb, na
    return H, kb, ka


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", nargs="+", help="LeRobot 데이터셋 repo_id (여러 개 가능)")
    ap.add_argument("--cam", default="observation.images.overhead")
    ap.add_argument("--write", action="store_true", help="H.npy, data/calib_points_episodes.json 저장")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(site_paths.P("config.yaml")))
    kin = SO101Kinematics.from_config(cfg)
    ccfg = load_colors()
    events = []
    for rid in args.repo_id:
        df, state, frame = load_episodes(rid, args.cam)
        ev = extract(df, state, frame, kin, ccfg)
        for e in ev:
            e["repo"] = rid
        events += ev
        print(f"{rid}: 에피소드 {df.episode_index.nunique()}개, 집기 {len(ev)}회")

    bad = [e for e in events if e["color"] is None]
    B = [e for e in events if e["color"]]
    A = [e for e in B if e["uv_paper"]]
    if bad:
        print(f"  어떤 큐브를 집었는지 못 정한 집기 {len(bad)}회는 제외")
    ub = np.float64([e["uv"] for e in B]); xb = np.float64([e["grasp"][:2] for e in B])
    ua = np.float64([e["uv_paper"] for e in A]).reshape(-1, 2); xa = np.float64([e["release"][:2] for e in A]).reshape(-1, 2)
    H, kb, ka = fit_robust(ub, xb, ua, xa)
    eb = np.linalg.norm(proj(H, ub) - xb, axis=1) * 1000

    # 처음 보는 자리 예측 오차: 같은 색(=같은 자리 근처) 점을 빼고 맞춘 뒤 그 점을 예측
    cols = np.array([e["color"] for e in B])
    loco = []
    for c in COLOR_ORDER:
        m = (cols != c) & kb
        if (~m & kb).any() and m.sum() >= 4:
            H2 = cv2.findHomography(np.vstack([ub[m], ua[ka]]), np.vstack([xb[m], xa[ka]]), 0)[0]
            loco += list(np.linalg.norm(proj(H2, ub[(cols == c) & kb]) - xb[(cols == c) & kb], axis=1) * 1000)

    print(f"\n대응점: 바구니 {kb.sum()}/{len(ub)}, A4 {ka.sum()}/{len(ua)}  (오차 {OUTLIER_MM:.0f}mm 넘는 점 제외)")
    for e, keep, er in zip(B, kb, eb):
        if not keep:
            print(f"  제외: ep{e['ep']} {e['t']}s {e['color']} ({er:.0f}mm 어긋남 - 집기 전에 큐브가 밀렸을 가능성)")
    print(f"바구니 점 평균 오차 {eb[kb].mean():.1f}mm (최대 {eb[kb].max():.1f})"
          + (f", 처음 보는 자리 예측 {np.mean(loco):.1f}mm (최대 {np.max(loco):.1f})" if loco else ""))

    z = np.array([e["grasp"][2] for e in B])[kb]
    tilt = np.array([e["tilt"] for e in B])[kb]
    hold = np.array([e["grip_hold"] for e in B])
    opn = np.array([e["grip_open"] for e in B])
    rel_z = np.array([e["release"][2] for e in B])
    print("\n[config.yaml 참고값]")
    print(f"  집을 때 툴 z: 중앙값 {np.median(z):.3f}, 수직(기울기<20도)만 {np.median(z[tilt < 20]) if (tilt < 20).any() else float('nan'):.3f}, "
          f"최저 {z.min():.3f}  -> motion.z_grasp")
    print(f"  집을 때 기울기: 중앙값 {np.median(tilt):.0f}도, 최대 {tilt.max():.0f}도  -> kinematics.max_tilt_deg 이상")
    print(f"  큐브 잡은 그리퍼 값: {np.median(hold):.1f} (범위 {hold.min():.1f}~{hold.max():.1f})  -> grasp_min 은 이 값과 빈손 닫힘(1~3)의 중간")
    print(f"  집기 직전 벌린 값: 중앙값 {np.median(opn):.0f} (범위 {opn.min():.0f}~{opn.max():.0f})  -> gripper_open")
    print(f"  놓을 때 툴 z: 중앙값 {np.median(rel_z):.3f} (범위 {rel_z.min():.3f}~{rel_z.max():.3f})  -> z_release")

    if args.write:
        Hp = site_paths.P("H.npy")
        if Hp.exists():
            shutil.copy(Hp, site_paths.P("H_prev.npy"))
            print("\n기존 H.npy -> H_prev.npy")
        np.save(Hp, H)
        out = site_paths.P("data/calib_points_episodes.json")
        out.parent.mkdir(exist_ok=True)
        json.dump(dict(repo_ids=args.repo_id, roi=ccfg["roi"], events=events,
                       kept_basket=kb.tolist(), kept_paper=ka.tolist()), open(out, "w"), indent=1)
        print(f"저장: {Hp.name}, {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
