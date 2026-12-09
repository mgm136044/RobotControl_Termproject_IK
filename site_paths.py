"""장소(site)별 보정 파일 경로. 강의실 값과 연구실 값이 섞이지 않게 파일을 따로 둔다.

  python site_paths.py            # 지금 장소와 보정 파일 상태 출력

장소를 정하는 순서
  1) 환경변수 IK_SITE            (예: IK_SITE=classroom python run.py --plan-only)
  2) 레포 루트의 .site 파일       (한 줄, 예: lab.  깃에 올리지 않음 = PC 마다 따로)
  3) 둘 다 없으면 classroom

파일 위치
  classroom : 레포 루트 (기존 위치 그대로. .site 가 없는 PC 는 예전과 완전히 같게 동작)
  그 밖     : sites/<장소>/ 아래 같은 상대 경로 (예: sites/lab/colors.json, sites/lab/data/wrist_servo.json)

다른 장소의 파일로 대신 읽는 일은 없다. 없으면 없는 대로 오류가 나므로 그 장소에서 보정을 먼저 해야 한다.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE_FILE = HERE / ".site"
ROOT_SITE = "classroom"          # 레포 루트의 보정 파일 = 강의실 값

# 장소마다 따로 두는 파일 (레포 루트 기준 상대 경로) : 설명
SITE_FILES = {
    "config.yaml": "설정 (포트·카메라·자세·놓는 자리·속도)",
    "colors.json": "색 범위 (calib_hsv.py)",
    "H.npy": "좌표 변환 (calib_from_episodes.py --write / calib_homography.py)",
    "H_prev.npy": "직전 좌표 변환 (자동 백업)",
    "data/wrist_servo.json": "추종 목표·관계 M (wrist_servo.py --fit-target / --calib / --refit)",
    "data/servo_steps.jsonl": "추종 걸음 기록 (--refit 의 원자료)",
    "data/servo_offsets.jsonl": "추종 출발 위치 기록",
    "data/calib_points_episodes.json": "좌표 변환에 쓴 집기 순간 (--fit-target 의 원자료)",
    "data/calib_points.json": "손으로 찍은 보정 점 (calib_homography.py)",
    "data/basket_rim.json": "바구니 테두리 측정값 (--teach-basket)",
    "data/desk_height.json": "자리별 책상 높이 (calib_auto.py 가 집게로 눌러서 잰 값)",
    "logs/trials.csv": "실행 기록",
    "logs/teach.txt": "--teach 로 읽은 자세 기록",
}

# 장소마다 따로 두는 폴더
SITE_DIRS = {
    "data/hsv_imgs": "색 보정·검증용 위 카메라 사진 (calib_hsv.py 의 c 키)",
    "data/calib_top": "자동 보정 때 큐브를 놓고 찍은 위 카메라 사진 (calib_auto.py)",
    "data/calib_wrist": "손으로 집는 자세를 잡은 순간의 손목 카메라 사진 (calib_homography.py, 추종 목표용)",
}

_announced = False


def site_name() -> str:
    name = os.environ.get("IK_SITE", "").strip()
    if not name and SITE_FILE.exists():
        name = SITE_FILE.read_text().strip()
    name = name or ROOT_SITE
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise RuntimeError(f"장소 이름이 잘못됨: {name!r} (영문·숫자·_·- 만. IK_SITE 또는 .site 확인)")
    return name


def site_dir() -> Path:
    name = site_name()
    return HERE if name == ROOT_SITE else HERE / "sites" / name


def P(rel: str) -> Path:
    """장소별 파일의 실제 경로. rel 은 SITE_FILES 에 있는 것만 받는다 (오타로 엉뚱한 파일을 만들지 않게)."""
    global _announced
    if rel not in SITE_FILES:
        raise KeyError(f"장소별 파일이 아님: {rel} (site_paths.SITE_FILES 참고)")
    d = site_dir()
    if d != HERE:
        if not _announced:
            _announced = True
            print(f"[장소] {site_name()} -> 보정 파일은 {d.relative_to(HERE)}/ 에서 읽고 씀", file=sys.stderr)
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
    return d / rel


def D(rel: str) -> Path:
    """장소별 폴더의 실제 경로 (SITE_DIRS 에 있는 것만)."""
    if rel not in SITE_DIRS:
        raise KeyError(f"장소별 폴더가 아님: {rel} (site_paths.SITE_DIRS 참고)")
    d = site_dir() / rel
    if site_dir() != HERE:
        d.mkdir(parents=True, exist_ok=True)
    return d


def status() -> None:
    import time
    name, d = site_name(), site_dir()
    src = "IK_SITE" if os.environ.get("IK_SITE", "").strip() else (".site" if SITE_FILE.exists() else "기본값")
    print(f"장소: {name}  ({src})   위치: {d}")
    for rel, what in SITE_FILES.items():
        p = d / rel
        when = time.strftime("%m/%d %H:%M", time.localtime(p.stat().st_mtime)) if p.exists() else "없음      "
        print(f"  {when}  {rel:34s} {what}")
    others = sorted(x.name for x in (HERE / "sites").glob("*") if x.is_dir()) if (HERE / "sites").is_dir() else []
    print("있는 장소:", ", ".join([ROOT_SITE] + others))


if __name__ == "__main__":
    status()
