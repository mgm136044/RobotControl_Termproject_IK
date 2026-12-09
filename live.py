"""실행 상황 실시간 창 (연속 갱신, GPU YOLO).

  python live.py          # 창 띄우기 (run.py 와 따로 실행. q 종료)

구조
- run.py 의 카메라 읽기 스레드가 두 카메라의 최신 프레임을 공유 메모리(/dev/shm/ik_live/*.raw)에 계속 쓴다 (약 30fps, 부담 거의 없음).
- 이 창(별도 프로세스)이 그 프레임을 읽어 직접 검출하고 그린다. run.py 의 제어 주기를 방해하지 않는다.
    위 카메라 : 색 검출 + 좌표 변환(H.npy) -> 큐브마다 로봇 좌표(cm)
    손목 카메라: YOLO(GPU, models/wrist_yolo.pt) 상자·색·점수, 추종 대상(굵은 초록), 목표 자리(빨강), 화살표
- 단계·추종 걸음·큐브별 결과는 run.py 가 status.json 으로 알려 준다.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

import site_paths

HERE = Path(__file__).resolve().parent
DIR = Path("/dev/shm/ik_live") if Path("/dev/shm").is_dir() else HERE / "logs" / "live"
SHAPE = (480, 640, 3)


class FramePub:
    """프레임을 공유 메모리에 쓰는 쪽 (camera.Camera.start_stream 이 사용)."""

    def __init__(self, name):
        DIR.mkdir(parents=True, exist_ok=True)
        self.mm = np.memmap(DIR / f"{name}.raw", dtype=np.uint8, mode="w+", shape=(SHAPE[0] * SHAPE[1] * SHAPE[2] + 16,))
        self.n = 0

    def put(self, img):
        if img.shape != SHAPE:
            img = cv2.resize(img, (SHAPE[1], SHAPE[0]))
        self.n += 1
        self.mm[16:] = img.reshape(-1)
        self.mm[:16] = np.frombuffer(np.array([self.n, time.time()], np.float64).tobytes(), np.uint8)


class FrameSub:
    def __init__(self, name):
        self.path, self.mm = DIR / f"{name}.raw", None

    def get(self):
        """-> (프레임 또는 None, 번호, 찍힌 뒤 지난 시간 s)"""
        try:
            if self.mm is None:
                self.mm = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(SHAPE[0] * SHAPE[1] * SHAPE[2] + 16,))
            n, t = np.frombuffer(bytes(self.mm[:16]), np.float64)
            return np.array(self.mm[16:]).reshape(SHAPE), int(n), time.time() - t
        except Exception:  # noqa: BLE001
            self.mm = None
            return None, -1, 1e9


class Live:
    """run.py 쪽 상태 기록기. 실패해도 실행에 영향을 주지 않는다."""

    def __init__(self):
        DIR.mkdir(parents=True, exist_ok=True)
        self.state = dict(status="start", cube="", lines=[], results=[], t=time.time(), target=None)
        self._flush()

    def _flush(self):
        try:
            self.state["t"] = time.time()
            tmp = DIR / ".status.tmp"
            tmp.write_text(json.dumps(self.state))
            os.replace(tmp, DIR / "status.json")
        except Exception:  # noqa: BLE001
            pass

    def top(self, img):       # 예전 방식(사진 넘기기)과의 호환용: 지금은 공유 메모리로 연속 전송
        pass

    def wrist(self, img):
        pass

    def status(self, status=None, cube=None, line=None, result=None, target=None, roi=None, floor_roi=None):
        if roi is not None:
            self.state["roi"], self.state["floor_roi"] = roi, floor_roi
        if status is not None:
            self.state["status"] = status
        if cube is not None:
            self.state["cube"] = cube
        if target is not None:
            self.state["target"] = target
        if line:
            self.state["lines"] = (self.state["lines"] + [line])[-7:]
        if result:
            self.state["results"] = (self.state["results"] + [result])[-8:]
        self._flush()


class Recorder:
    """실행 영상 저장: 위 카메라 | 손목 카메라 를 나란히, 아래에 경과 시간·단계·결과 자막. run.py 가 시작/종료한다."""

    def __init__(self, cams, fps=15):
        import threading
        d = HERE / "logs" / "video"
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"run_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        self.cams, self.fps, self.t0, self._run = [c for c in cams if c is not None], fps, None, True
        self.vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640 * len(self.cams), 480 + 56))
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def start_clock(self):
        self.t0 = time.time()

    def _loop(self):
        nxt = time.time()
        while self._run:
            try:
                tiles = [cv2.resize(c._latest, (640, 480)) if getattr(c, "_latest", None) is not None else np.zeros(SHAPE, np.uint8) for c in self.cams]
                st = get().state
                bar = np.full((56, 640 * len(tiles), 3), 25, np.uint8)
                el = f"{time.time() - self.t0:5.1f}s" if self.t0 else "  --  "
                _txt(bar, f"{el}  {st.get('status', '')}  [{st.get('cube', '')}]", (8, 22), 0.6, (0, 255, 255), 2)
                _txt(bar, "  ".join(st.get("results", [])[-6:]), (8, 46), 0.5)
                self.vw.write(np.vstack([np.hstack(tiles), bar]))
            except Exception:  # noqa: BLE001
                pass
            nxt += 1.0 / self.fps
            time.sleep(max(0.0, nxt - time.time()))

    def stop(self):
        self._run = False
        self.th.join(timeout=1.0)
        self.vw.release()
        return self.path


LIVE: Live | None = None


def get() -> Live:
    global LIVE
    if LIVE is None:
        LIVE = Live()
    return LIVE


def _txt(img, s, org, scale=0.55, col=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th)


BGR = dict(red=(60, 60, 255), orange=(0, 140, 255), yellow=(0, 230, 255), green=(80, 220, 80), blue=(255, 140, 40))


def viewer():
    import torch
    from detect import detect_pixels, load_colors
    from wrist_servo import WristDetector, box_color, load_servo
    dev = "GPU " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    det = WristDetector(verbose=False)
    ccfg = load_colors()
    H = np.load(site_paths.P("H.npy")) if site_paths.P("H.npy").exists() else None
    tgt0 = ((load_servo().get("target") or {}).get(det.name) or {})
    top, wrist = FrameSub("top"), FrameSub("wrist")
    win = "IK live: top | wrist (q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 700)
    fps, t_prev, n_prev, st, st_t = 0.0, time.time(), -1, {}, 0.0
    while True:
        now = time.time()
        if now - st_t > 0.1:
            try:
                st = json.loads((DIR / "status.json").read_text())
            except Exception:  # noqa: BLE001
                st = st or dict(status="(waiting for run.py)", cube="", lines=[], results=[], t=0)
            st_t = now
        cube = st.get("cube") or None
        # ---- 위 카메라
        a, _, age_a = top.get()
        a = np.zeros(SHAPE, np.uint8) if a is None else a.copy()
        if age_a < 2:
            try:
                cc = dict(ccfg, roi=st["roi"], floor_roi=st["floor_roi"]) if st.get("roi") else ccfg
                px = detect_pixels(a, cc)
                for c, d in px.items():
                    u, v = int(d["u"]), int(d["v"])
                    cv2.circle(a, (u, v), 14, BGR.get(c, (255, 255, 255)), 3 if c == cube else 2)
                    lab = c
                    if H is not None:
                        x, y = cv2.perspectiveTransform(np.float64([[[d["u"], d["v"]]]]), H)[0, 0]
                        lab += f" ({x * 100:.1f},{y * 100:.1f})cm"
                    _txt(a, lab + ("  <- NOW" if c == cube else ""), (u + 16, v + 5), 0.5, BGR.get(c, (255, 255, 255)), 1)
                cv2.polylines(a, [np.int32(cc["roi"])], True, (0, 0, 255), 2)
                if cc.get("floor_roi"):
                    cv2.polylines(a, [np.int32(cc["floor_roi"])], True, (0, 255, 0), 1)
            except Exception:  # noqa: BLE001
                pass
        _txt(a, "TOP camera" + ("" if age_a < 2 else "  (no live feed - run.py not running)"), (8, 470), 0.6, (0, 255, 255), 2)
        # ---- 손목 카메라
        w, n, age_w = wrist.get()
        w = np.zeros(SHAPE, np.uint8) if w is None else w.copy()
        if age_w < 2:
            raw = w.copy()
            dets = det.detect(raw)
            t = st.get("target") or ([tgt0.get("u"), tgt0.get("v"), tgt0.get("s")] if tgt0 else None)
            track = None
            for k in dets:
                k["color"] = box_color(raw, k["box"])
            same = [k for k in dets if k["color"] == cube]
            if same and t:
                track = min(same, key=lambda k: np.hypot(k["u"] - t[0], k["v"] - t[1]))
            for k in dets:
                x, y, bw, bh = [int(v) for v in k["box"]]
                col = (0, 255, 0) if k is track else BGR.get(k["color"], (200, 200, 200))
                cv2.rectangle(w, (x, y), (x + bw, y + bh), col, 4 if k is track else 2)
                _txt(w, f"{k['color']} {k.get('score', 1):.2f}" + (" TRACK" if k is track else ""), (x + 4, max(y - 6, 16)), 0.55, col, 2)
            if t and t[0]:
                tu, tv, ts = [int(v) for v in t]
                cv2.drawMarker(w, (tu, tv), (0, 0, 255), cv2.MARKER_CROSS, 36, 2)
                cv2.rectangle(w, (tu - ts // 2, tv - ts // 2), (tu + ts // 2, tv + ts // 2), (0, 0, 255), 1)
                _txt(w, "grasp target", (tu - ts // 2 + 4, tv - ts // 2 + 18), 0.5, (0, 0, 255), 1)
                if track is not None:
                    cv2.arrowedLine(w, (int(track["u"]), int(track["v"])), (tu, tv), (0, 255, 255), 2, tipLength=0.15)
                    _txt(w, f"err u {track['u'] - tu:+.0f} v {track['v'] - tv:+.0f} px  size {track['s']:.0f}/{ts}", (8, 24), 0.6, (0, 255, 255), 2)
        if n != n_prev and n >= 0:
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3) if fps else 1 / max(now - t_prev, 1e-3)
            t_prev, n_prev = now, n
        _txt(w, f"WRIST camera  YOLO[{det.name}] on {dev}  {fps:.0f} fps" + ("" if age_w < 2 else "  (no live feed)"), (8, 470), 0.55, (0, 255, 255), 2)
        # ---- 상태
        panel = np.full((220, 1280, 3), 30, np.uint8)
        age = now - st.get("t", 0)
        _txt(panel, f"STATE: {st.get('status')}   CUBE: {st.get('cube')}   (status {age:.1f}s ago)", (10, 28), 0.75, (0, 255, 0) if age < 3 else (0, 165, 255), 2)
        for i, ln in enumerate(st.get("lines", [])[-7:]):
            _txt(panel, ln, (10, 58 + i * 23), 0.5)
        for i, r in enumerate(st.get("results", [])[-8:]):
            _txt(panel, r, (860, 58 + i * 20), 0.5, (0, 220, 0) if "OK" in r else (80, 80, 255))
        cv2.imshow(win, np.vstack([np.hstack([a, w]), panel]))
        k = cv2.waitKey(15) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    viewer()
