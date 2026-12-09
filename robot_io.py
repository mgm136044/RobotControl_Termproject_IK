"""LeRobot SO-101 follower 얇은 래퍼 (버전 차이 흡수).

- 관절값은 LeRobot use_degrees=True 기준 deg, 그리퍼는 0(닫힘)~100(열림).
- 카메라는 여기서 열지 않음 (OpenCV 로 따로 연다: camera.py)
"""
from __future__ import annotations

import time

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_JOINTS = ARM_JOINTS + ["gripper"]


# LeRobot 버전별 모듈 위치
#   최신(0.6.0 에서 확인): lerobot.robots.so_follower  (SO101Follower = SOFollower, SO101FollowerConfig = SOFollowerRobotConfig)
#   예전 버전            : lerobot.robots.so101_follower
#   더 예전 버전         : lerobot.common.robots.so101_follower
FOLLOWER_MODULES = ("lerobot.robots.so_follower", "lerobot.robots.so101_follower",
                    "lerobot.common.robots.so101_follower")


def _import_follower():
    errs = []
    for mod in FOLLOWER_MODULES:
        try:
            m = __import__(mod, fromlist=["SO101Follower", "SO101FollowerConfig"])
            return m.SO101Follower, m.SO101FollowerConfig
        except Exception as e:  # noqa: BLE001
            errs.append(f"{mod}: {e}")
    raise ImportError("LeRobot SO101Follower import 실패\n" + "\n".join(errs))


class Robot:
    def __init__(self, port: str, robot_id: str = "follower1", calibrate: bool = False, configure: bool = True):
        """configure=False: 통신만 연결 (토크·설정을 건드리지 않음. 팔이 토크로 버티고 있을 때 --rest 용).
        robot_id: lerobot-calibrate 때 쓴 --robot.id. 캘리브레이션 파일
          ~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json  (0.6.0 기준 경로) 이 있어야 함"""
        if not port:
            raise RuntimeError("config.yaml robot.port 가 비어 있음. 맥: lerobot-find-port 또는 ls /dev/tty.usbmodem* , "
                               "리눅스: ls /dev/serial/by-id/ 또는 ls /dev/ttyACM* 로 확인해서 넣으세요")
        Follower, Cfg = _import_follower()
        try:
            cfg = Cfg(port=port, id=robot_id, use_degrees=True, cameras={})
        except TypeError as e:
            raise RuntimeError(
                "이 LeRobot 버전의 SO101FollowerConfig 에 use_degrees 옵션이 없습니다. "
                "lerobot >= 0.3 으로 업데이트하세요.") from e
        self.robot = Follower(cfg)
        if configure:
            for k in range(4):                         # 설정 중 통신 오류(no status packet)가 가끔 남 -> 다시 연결 (12/09 두 번 연속 발생)
                try:
                    self.robot.connect(calibrate=calibrate)    # LeRobot 설정 (잠깐 토크 OFF 후 다시 ON)
                    break
                except ConnectionError as e:
                    if k == 3:
                        raise
                    print(f"[robot] 연결 중 통신 오류 -> 다시 시도 ({k + 1}/3): {str(e)[:80]}")
                    try:
                        self.robot.bus.disconnect(disable_torque=False)
                    except Exception:  # noqa: BLE001
                        pass
                    import time as _t
                    _t.sleep(0.5)
                    self.robot = Follower(cfg)
        else:
            self.robot.bus.connect()
        self.bus = self.robot.bus
        self._last_goal = None

    # ---------------------------------------------------------------- 설정
    def set_motion_params(self, acceleration: int | None = None, velocity: int | None = None,
                          p_coef: int | None = None, gripper_acceleration: int | None = None):
        """STS3215: Acceleration 0~254 (0=제한없음/최대), Goal_Velocity 0=최대.
        gripper_acceleration: 그리퍼만 따로 (없으면 acceleration 과 같음)."""
        for m in ALL_JOINTS:
            acc = gripper_acceleration if m == "gripper" and gripper_acceleration is not None else acceleration
            for reg, val in (("Acceleration", acc), ("Goal_Velocity", velocity),
                             ("P_Coefficient", p_coef)):
                if val is None:
                    continue
                try:
                    self.bus.write(reg, m, int(val), normalize=False, num_retry=5)
                except TypeError:
                    self.bus.write(reg, m, int(val))
                except Exception as e:  # noqa: BLE001
                    print(f"[robot] {reg} 설정 실패({m}): {e}")

    def torque(self, on: bool):
        # 가끔 응답 패킷이 한 번 빠진다(12/08, 12/09 실측) -> 재시도
        (self.bus.enable_torque if on else self.bus.disable_torque)(num_retry=5)

    def safe_torque_on(self):
        """목표 위치를 현재 위치로 맞춘 뒤 토크 ON (예전 목표로 튀지 않게)."""
        cur = self.read()
        self.bus.sync_write("Goal_Position", cur)
        self.bus.enable_torque(num_retry=5)

    def hold_on_exit(self):
        """종료할 때 토크를 끄지 않음 -> 팔이 그 자리에 고정 (충돌·Ctrl+C 정지 후 떨어지지 않게)."""
        self.robot.config.disable_torque_on_disconnect = False

    # ---------------------------------------------------------------- 읽기/쓰기
    def read(self) -> dict:
        return {k: float(v) for k, v in self.bus.sync_read("Present_Position").items()}

    def write(self, goal: dict):
        self.bus.sync_write("Goal_Position", {k: float(v) for k, v in goal.items()})
        self._last_goal = {**(self._last_goal or {}), **goal}

    def move(self, goal: dict, tol: float = 2.0, timeout: float = 3.0, settle: float = 0.0,
             joints=None) -> dict:
        """목표 전송 후 도달(최대오차 < tol deg)할 때까지 대기. 현재값 반환."""
        self.write(goal)
        joints = joints or [k for k in goal if k != "gripper"]
        t0 = time.perf_counter()
        cur = self.read()
        while time.perf_counter() - t0 < timeout:
            cur = self.read()
            err = max((abs(cur[k] - goal[k]) for k in joints), default=0.0)
            if err < tol:
                break
        else:
            print(f"[robot] 도달 시간초과: " +
                  ", ".join(f"{k}:{cur[k] - goal[k]:+.1f}" for k in joints))
        if settle > 0:
            time.sleep(settle)
        return cur

    def gripper(self, value: float, wait: float = 0.0) -> float:
        self.write({"gripper": value})
        if wait > 0:
            time.sleep(wait)
        return self.read()["gripper"]

    def disconnect(self):
        try:
            self.robot.disconnect()
        except Exception as e:  # noqa: BLE001
            print("[robot] disconnect:", e)
