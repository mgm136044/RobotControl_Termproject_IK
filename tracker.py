"""남은 큐브 목록 관리 (개체 단위, 같은 색 여러 개 가능).

촬영할 때마다 update(검출 목록) 으로 갱신한다.
  - 새 검출을 기존 항목과 거리(match_dist, 기본 2 cm)로 짝지음 -> 시도 횟수(tries)·도달불가 표시 유지
  - 짝 없는 새 검출 -> 새 항목
  - 짝 없는 기존 항목 -> '믿을 만한 촬영'이면 삭제, 아니면 1회 더 유지(stale)
    믿을 만한 촬영 = 새 검출 수 >= (기존 남은 수 - drop_tol).  기본 drop_tol=1:
    한 개가 사라진 건 그대로 믿고(밀려 나갔거나 다음 촬영에 다시 잡힘), 2개 이상 한꺼번에 줄면
    가림/조명 순간 문제로 보고 이전 항목을 남긴다.
다음 목표: 현재 팔 위치에서 가까운 순 (fresh 우선, tries <= max_retries, 도달불가 제외).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Track:
    id: int
    x: float
    y: float
    yaw: float
    color: str
    tries: int = 0
    missed: int = 0
    unreachable: bool = False
    det: dict = field(default_factory=dict, repr=False)


class CubeTracker:
    def __init__(self, match_dist=0.02, max_retries=2, drop_tol=1):
        self.match_dist, self.max_retries, self.drop_tol = match_dist, max_retries, drop_tol
        self.tracks: list[Track] = []
        self._next = 0

    def active(self):
        return [t for t in self.tracks if not t.unreachable and t.tries <= self.max_retries]

    def update(self, dets: list[dict]):
        n_old = len(self.tracks)
        trusted = len(dets) >= n_old - self.drop_tol
        pairs = sorted(((math.hypot(t.x - d["x"], t.y - d["y"]), i, j)
                        for i, t in enumerate(self.tracks) for j, d in enumerate(dets)), key=lambda p: p[0])
        used_t, used_d = set(), set()
        for dist, i, j in pairs:
            if dist > self.match_dist:
                break
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            t, d = self.tracks[i], dets[j]
            t.x, t.y, t.yaw, t.color, t.missed, t.det = d["x"], d["y"], d["yaw"], d.get("color", "?"), 0, d
        keep = []
        for i, t in enumerate(self.tracks):
            if i in used_t:
                keep.append(t)
            else:
                t.missed += 1
                if not trusted and t.missed < 2:
                    keep.append(t)
        for j, d in enumerate(dets):
            if j not in used_d:
                keep.append(Track(self._next, d["x"], d["y"], d["yaw"], d.get("color", "?"), det=d))
                self._next += 1
        self.tracks = keep
        return trusted

    def next_target(self, cur_xy):
        act = self.active()
        if not act:
            return None
        return min(act, key=lambda t: (t.missed > 0, math.hypot(t.x - cur_xy[0], t.y - cur_xy[1])))

    def remove(self, track: Track):
        self.tracks = [t for t in self.tracks if t.id != track.id]
