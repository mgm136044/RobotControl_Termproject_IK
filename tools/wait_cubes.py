"""바구니에 큐브 5개가 놓이고 8초 동안 가만히 있을 때까지 기다린다 (연속 시험용: 손을 뺀 뒤 다음 실행 시작).
  python tools/wait_cubes.py [최대 대기 초=170]   -> READY 출력 후 종료코드 0, 시간 초과면 1"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import run  # noqa: E402
import site_paths  # noqa: E402
from detect import detect_pixels, load_colors  # noqa: E402

cfg = yaml.safe_load(open(site_paths.P("config.yaml")))
c0, H = load_colors(), np.load(site_paths.P("H.npy"))
cap = cv2.VideoCapture(cfg["camera"]["index"], cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(3, 640)
cap.set(4, 480)
t0, ref, since, cur = time.time(), None, None, {}
limit = float(sys.argv[1]) if len(sys.argv) > 1 else 170
while time.time() - t0 < limit:
    for _ in range(4):
        cap.grab()
    ok, im = cap.read()
    try:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            _, c = run.find_basket(im, H, cfg, c0, None)
        cur = {k: (v["u"], v["v"]) for k, v in detect_pixels(im, c).items()}
    except Exception:  # noqa: BLE001
        cur = {}
    if len(cur) == 5 and ref is not None and set(ref) == set(cur) and max(np.hypot(cur[k][0] - ref[k][0], cur[k][1] - ref[k][1]) for k in cur) < 4:
        if time.time() - since > 8:
            print("READY")
            cap.release()
            sys.exit(0)
    else:
        ref, since = (cur if len(cur) == 5 else None), time.time()
    time.sleep(0.3)
print("TIMEOUT", sorted(cur))
cap.release()
sys.exit(1)
