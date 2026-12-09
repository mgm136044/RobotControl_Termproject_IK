"""로봇 없이 카메라 두 대의 화면만 실시간 창(live.py)에 보내기. run.py 가 돌지 않을 때 쓴다.

  python tools/live_feed.py &     # 카메라 읽기 시작 (Ctrl+C 또는 kill 로 종료)
  python live.py                  # 실시간 창

run.py 도 같은 카메라를 열기 때문에, run.py 를 돌리기 전에 이 스크립트를 먼저 끝내야 한다.
"""
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import site_paths  # noqa: E402
from camera import Camera  # noqa: E402

cfg = yaml.safe_load(open(site_paths.P("config.yaml")))["camera"]
cams = []
for name, key, default in (("top", "index", 0), ("wrist", "wrist_index", "/dev/cam_wrist")):
    try:
        c = Camera(cfg.get(key, default), cfg["width"], cfg["height"], exposure=cfg.get("exposure") if name == "top" else None)
        c.start_stream(publish=name)
        cams.append(c)
    except Exception as e:  # noqa: BLE001
        print(f"[live_feed] {name} 카메라 열기 실패: {e}")
if not cams:
    raise SystemExit(1)
print("[live_feed] 보내는 중. 끝내려면 Ctrl+C")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass
for c in cams:
    c.release()
