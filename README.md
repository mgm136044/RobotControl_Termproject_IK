# SO-101 큐브 옮기기 (색인식 + 호모그래피 + IK)

기본값은 학습 모델 없이 동작합니다: OpenCV HSV 색 분할 → 호모그래피로 로봇 좌표 변환 → 직접 구현한 IK(numpy) → LeRobot으로 모터 제어.

> `yolo-detector` 브랜치에서 추가된 것: 큐브 개체 단위 검출(같은 색 여러 개, 9개), A4 3×3 놓는 자리, 선택형 YOLO 검출기(`detector.backend: hsv | yolo | hybrid`, 기본 hsv), LeRobot 0.6.0/맥 대응, 바구니 바닥 ROI, 손목 roll 수정. 바뀐 점 요약은 [`CHANGES_yolo.md`](CHANGES_yolo.md), 사용법은 아래 [7](#7-yolo-detector-브랜치-사용법)–[9](#9-오프라인-시험)절을 보세요.

> **12/09 현황**: 실물 5개 완주 최고 40.6초 (마지막 15회 중 10회 완주, 완주 중앙값 44.6초). 경과와 원인 분석은 [docs/보고서_1209.md](docs/보고서_1209.md), 실행·점검 요령은 [docs/정리_1209.md](docs/정리_1209.md).

## 파일
| 파일 | 역할 |
|---|---|
| `kinematics.py` | URDF 파싱, FK/IK. 수직 자세가 안 되면 자동으로 최소한만 기울임. 작업 범위 밖이면 경고 |
| `robot_io.py` | LeRobot SO101Follower 래퍼 (deg 단위, 도달 대기, 가속도 설정) |
| `camera.py` | OpenCV 카메라 (최신 프레임만 사용) |
| `detect.py` | 이미지 → `{색: (x, y, yaw)}`(legacy) / 큐브 개체 목록(`detect_instances`, 같은 색 여러 개) |
| `detector.py` | 검출기 선택 `hsv` / `yolo` / `hybrid`, YOLO 실패 시 HSV 자동 대체 |
| `yolo_detect.py` | YOLO 추론(ONNX Runtime 또는 PyTorch) + 박스 안 마스크로 큐브 각도 계산 |
| `tracker.py` | 남은 큐브 목록 관리(재촬영 결과와 짝짓기, 재시도 횟수) |
| `slots.py` | A4 위 3×3 놓는 자리 생성 + 도달 확인(`python slots.py`) |
| `tools/` | YOLO 데이터 수집·자동 라벨·증강·학습·비교 스크립트 (8절) |
| `tests/test_offline.py` | 로봇 없이 돌리는 시험 (9절) |
| `calib_hsv.py` | 색 범위·바구니 ROI 보정 → `colors.json`, 일괄 검증 |
| `calib_homography.py` | 픽셀→로봇 호모그래피 보정 → `H.npy`, 티칭 도구(`--teach`) |
| `calib_from_episodes.py` | 녹화한 LeRobot 텔레옵 에피소드로 `H.npy` 보정 + z·그리퍼 참고값 출력 |
| `run.py` | 메인 실행, `logs/trials.csv` 기록. 경로 스트리밍, 충돌 정지, `--rest` |
| `live.py` | 실행 상황 실시간 창: 위 카메라 검출, 손목 카메라 YOLO 상자·추종 대상·목표, 단계와 큐브별 결과 |
| `wrist_servo.py` | 손목 카메라 추종: 큐브가 '사람이 잡던 순간'의 화면 위치·크기가 되도록 고쳐 가며 접근. `--fit-target`, `--calib`, `--refit` |
| `basket_vision.py` | 위 카메라 화면에서 바구니 테두리를 찾아 벽 위치와 큐브 인식 영역을 매 실행마다 갱신 |
| `walls.py` | 바구니 벽과 팔 전체(링크·그리퍼·들고 있는 큐브)의 충돌 검사 |
| `config.yaml` | 높이, 놓는 자리, 보정값, 속도 |
| `urdf/so101_new_calib.urdf` | TheRobotStudio SO-ARM100 저장소의 SO-101 URDF (LeRobot 새 캘리브레이션 기준) |
| `data/hsv_imgs/` | 12/08 실물 탑뷰 사진 7장 (색 범위 검증용) |

## 0. 로봇 PC 준비
```bash
pip show lerobot              # 버전 확인. use_degrees 옵션이 있는 0.3 이상 필요 (0.6.0 에서 import 확인)
pip install -r requirements.txt
# (선택) 연구실 로봇 PC 에서 돌린 환경을 판까지 그대로: pip install -r requirements-lock.txt  (Python 3.12, CUDA 12.6 용 torch)
# 리눅스
ls /dev/ttyACM*               # 로봇 포트 -> config.yaml robot.port
v4l2-ctl --list-devices       # 위 카메라 번호 -> config.yaml camera.index
# 맥
lerobot-find-port             # USB 를 뽑았다 꽂으라고 안내함 -> /dev/tty.usbmodem... 를 robot.port 에
lerobot-find-cameras opencv   # 위 카메라 번호 -> camera.index
```
- `robot.port`는 기본값이 비어 있습니다(`null`). 확인한 값을 넣지 않으면 연결할 때 안내 문구를 띄우고 멈춥니다.
- `config.yaml`의 `robot.id`는 `lerobot-calibrate`를 실행할 때 쓴 `--robot.id`와 같아야 합니다. 이 값으로 기존 캘리브레이션 파일을 찾습니다.
- 위 카메라는 단단히 고정합니다. 카메라가 움직이면 4번 단계(호모그래피)를 다시 해야 합니다.

## 1. 관절 방향 확인 (가장 먼저, 5분)
URDF에서 **모든 관절이 0°인 자세**는 "윗팔은 거의 수직으로 서고, 아랫팔·손목·그리퍼는 정면을 향해 수평"인 Γ 모양입니다. 그리퍼 끝은 베이스 앞 39cm, 높이 23cm에 옵니다.
```bash
python calib_homography.py --teach      # 토크 OFF. 팔을 손으로 움직이고 Enter를 누르면 모터 deg와 FK xyz 출력
```
1. 팔을 위의 Γ 자세로 맞췄을 때 각 관절이 0° 근처로 나오는지 봅니다. 크게 벗어나면 `joint_offset_deg`에 그 값을 넣습니다.
2. 관절을 하나씩 움직였을 때 FK xyz가 실제 그리퍼 이동과 같은 방향으로 바뀌는지 봅니다. 반대로 바뀌면 그 관절의 `joint_sign`을 `-1`로 바꿉니다.
   - URDF 기준으로 shoulder_lift, elbow_flex, wrist_flex가 +이면 앞쪽·아래로 숙입니다. shoulder_pan이 +이면 로봇 오른쪽(-y)으로 돕니다.
3. 그리퍼를 수직으로 세워 책상에 대고, 베이스에서 자로 잰 거리와 FK x, y를 비교합니다. 1cm 이내면 됩니다.
4. 같은 도구로 다음 값을 재서 `config.yaml`에 넣습니다.
   - `home_pose`: 위 카메라를 가리지 않는 자세
   - `place_slots` 5개: A4 위에서 큐브끼리 4cm 이상 떨어지게
   - `basket_corners_xy`: 바구니 안쪽 네 구석
```bash
python kinematics.py --reach           # 바구니 구석과 놓는 자리에 팔이 닿는지 확인
```

## 2. 색 보정
```bash
python calib_hsv.py --cam 0
```
- `r`을 누르고 바구니 안쪽 네 모서리를 클릭해 ROI를 정합니다. 책상(나무색)이 주황·노랑과 비슷하고 로봇 몸체(보라)가 파랑과 비슷하므로 **ROI는 필수**입니다.
- `f`를 누르고 바구니 **바닥** 네 구석(벽이 시작되는 선)을 클릭해 바닥 ROI(`floor_roi`)를 정합니다. 덩어리 중심이 바닥 밖(벽 구멍으로 보이는 책상, 손잡이 구멍)이면 버립니다. 같은 색이 여러 개일 때 특히 필요합니다. 지금 `colors.json`의 `floor_roi`는 12/08 사진에서 잡은 값이므로 평가 자리에서 다시 찍어야 합니다. `g`는 바닥 ROI 삭제입니다.
- `1`~`5`로 색을 고르고 큐브를 클릭하면 범위가 자동으로 잡힙니다. 트랙바로 미세 조정한 뒤 `s`로 저장합니다.
- 큐브 배치를 바꿔 가며 `c`로 10장 이상 저장하고 일괄 검증합니다.
```bash
python calib_hsv.py --check "data/hsv_imgs/*" --show
```
- 현재 `colors.json`은 12/08 사진 30장에서 30/30장 모두 5색이 검출된 값입니다(평가장 조명에서 다시 확인 필요). 측정한 H값은 빨강 0~1, 주황 18, 노랑 27, 초록 40, 파랑 105입니다. **주황과 노랑의 차이가 H 9밖에 안 되므로** 조명이 바뀌면 이 경계를 가장 먼저 확인합니다.

## 3. 그리퍼 값
`--teach`로 그리퍼 값을 읽어서 정합니다.
- `gripper_open`: 큐브(2.5cm)보다 조금 넓게 벌린 값
- `grasp_min`: 큐브를 잡고 닫았을 때 값과 빈손으로 닫았을 때 값의 중간

## 4. 호모그래피 보정
```bash
python calib_homography.py
```
1. 큐브 5개를 바구니에 흩어 놓고 팔을 치운 뒤 `c`를 누릅니다. 자동으로 검출합니다.
2. 화면에 표시된 색 순서대로 그리퍼를 손으로 그 큐브를 **집는 자세**(집게 사이 정중앙, 수직)로 맞추고 `SPACE`를 누릅니다.
3. 큐브 위치를 바꿔 반복합니다. 총 10~15점을 모으되, **바구니 구석과 가장자리까지** 골고루 찍습니다.
4. `h`를 누르면 `H.npy`가 저장되고 점별 오차가 나옵니다. 출력된 **z 평균을 `motion.z_grasp`**에 넣습니다.
   - 큐브 윗면을 보고 큐브 중심을 집는 자세로 보정하므로 카메라 시차가 자동으로 보정됩니다.

### 4-1. 녹화 에피소드로 보정 (로봇 없이)
```bash
python calib_from_episodes.py mgm136044/term-cube5_20261208_145348 --write   # 여러 repo_id 를 이어 써도 됨
```
- 사람이 큐브를 집은 순간의 관절값(FK)과 직전 탑뷰 화면의 큐브 위치를 짝지어 `H.npy`를 만듭니다. A4에 놓은 순간도 보조 점으로 씁니다.
- 카메라가 녹화 때와 같은 위치여야 합니다. 큐브 위치가 에피소드마다 다양할수록 정확해집니다.
- 12/08 첫 세션 5개(큐브 배치가 매번 같음): 맞춘 점 평균 7mm, 처음 보는 자리 예측 8mm(최대 18mm). 바구니 가운데만 검증됨.

### 4-2. 바구니 벽 측정 (바구니를 놓거나 옮길 때마다)
```bash
python calib_homography.py --teach-basket
```
- 토크 OFF 상태에서 그리퍼를 닫아 수직으로 세우고, 집게 끝을 바구니 테두리 윗면 꼭짓점 4곳에 둘레를 따라 차례로 대며 Enter를 누릅니다.
- `data/basket_rim.json`에 테두리 위치와 벽 높이가 저장되고, `run.py`의 벽 충돌 검사가 이 값을 씁니다.
- 측정하지 않으면 `config.yaml`의 추정값을 쓰되 여유를 2cm 더 잡습니다. 그만큼 벽 근처 큐브를 더 많이 건너뜁니다.
- **바구니는 테이프로 고정합니다.** 12/08 첫 실행에서 팔이 벽을 쳐서 바구니가 밀렸고, 그 뒤 집기가 모두 빗나갔습니다.

## 5. 테스트 순서
```bash
python run.py --plan-only               # 로봇은 움직이지 않음. 검출, IK, 벽 충돌 검사 결과만 출력
python run.py --hover --slow --stop-on-fail      # 각 큐브 1cm 위에 멈춤. 위치 오차를 눈으로 확인
python run.py --one red --slow --stop-on-fail    # 1개만 실제로 집어서 옮기기 -> 10회 반복
python run.py --slow                    # 5개 전체 (느리게)
python run.py                           # 5개 전체
python run.py --rest                    # 언제든: 천천히 수직 상승 -> home -> 휴식 자세 -> 토크 OFF
```
- `--slow`: 속도와 가속을 1/3로 줄입니다. `--stop-on-fail`: 집기 실패나 건너뛴 큐브가 생기면 재시도 없이 마무리합니다.
- **충돌 정지:** 명령한 각도와 실제 각도가 크게 벌어지면 그 자리에 멈춥니다. 이때와 `Ctrl+C` 때는 **토크를 켠 채 종료**하므로 팔이 떨어지지 않습니다. 주변을 정리한 뒤 `python run.py --rest`로 내립니다.
- 정상 종료 때는 휴식 자세(`rest_pose`)로 내린 뒤 토크를 끕니다.
- 실행이 끝나면 `최대 추종 오차`가 출력됩니다. 정상 주행에서 이 값이 정지 기준(`track_abort_deg + track_abort_gain × 속도`)에 가까우면 기준을 올립니다.
- 10회 동안의 평균 오차(실제 큐브 중심 − 그리퍼가 내려간 위치)를 `dx`, `dy`에 넣습니다.
- 매 시도는 `logs/trials.csv`에, 촬영 이미지는 `logs/img/`에 저장됩니다.

### 5-1. 실시간 화면
```bash
python live.py          # 따로 띄워 두면 run.py 를 돌릴 때마다 갱신됨 (q 종료)
```
- 왼쪽: 위 카메라의 검출 결과. 오른쪽: 손목 카메라의 YOLO 상자(색 판별·점수), 추종 대상(초록 굵은 상자), 목표 위치(빨간 십자와 상자), 큐브에서 목표로 가는 화살표.
- 아래: 현재 단계, 추종 걸음별 화면 오차와 남은 이동량, 큐브별 결과(OK / FAIL / SKIP).
- `run.py`의 카메라 읽기 스레드가 두 카메라의 최신 프레임을 공유 메모리(`/dev/shm/ik_live/`)에 계속 쓰고, 이 창(별도 프로세스)이 읽어서 직접 검출하고 그립니다. 손목 YOLO는 GPU로 돌며 약 30fps로 갱신됩니다. `run.py`가 돌지 않을 때는 마지막 화면에서 멈춥니다.

### 5-2. 텔레옵 녹화로 한꺼번에 다시 보정 (카메라·바구니·A4 를 옮겼을 때)
큐브를 에피소드마다 다르게 흩어 놓고 10 에피소드쯤 녹화한 뒤:
```bash
python calib_from_episodes.py <repo_id> --write        # 1) 좌표 변환 H.npy (집은 순간의 팔 위치 <-> 위 카메라 화소)
python wrist_servo.py --fit-target all                  # 2) 추종 목표 (닫는 순간 손목 화면의 큐브 자리·크기, 기울기별)
python tools/make_wrist_dataset.py <repo_id> --out datasets/wrist --prefix b --val-ep 9    # 3) 손목 YOLO 사진·자동 라벨
python tools/relabel_wrist.py                           #    (라벨 규칙을 고쳤을 때 라벨만 다시)
#    학습: ultralytics yolo11n, 40 에폭 -> models/wrist_yolo.pt
python run.py --plan-only                               # 4) 지금 장면으로 계획 확인
```
- 12/09 실측: 카메라를 다시 맞춘 뒤에도 예전 변환은 평균 4.4cm 틀려 있었고(추종이 매번 3~4cm 를 고치느라 느렸고 벽 근처 큐브는 건너뜀), 10 에피소드로 다시 맞춰 약 7mm 가 됨. **배치를 건드렸으면 반드시 1) 을 다시 할 것.**
- 사람은 벽에서 0.3~2.7cm 까지 붙어 집고 벽 위를 1.3~2cm 여유로 넘었다 -> `geometry.wall_clear_xy 0.02`, `wall_clear_z 0.01`.

### 5-3. 손목 YOLO 그늘 강화판 (12/10 밤 연구실 학습)
그늘에서 색이 틀어진 큐브(어두워진 빨강, 옆면이 어두운 초록·노랑)를 덜 놓치도록 색 증강으로 더 학습한 모델이 허깅페이스 `mgm136044/term-cube5-wrist-yolo`(비공개)에 `wrist_yolo_v3_shade.pt`로 있습니다. 강의실에서 바꿔 쓰는 법:
```bash
mv models/wrist_yolo.pt models/wrist_yolo_v2_1209.pt                      # 1) 지금 모델 보관 (되돌리기: 반대로 옮김)
hf download mgm136044/term-cube5-wrist-yolo wrist_yolo_v3_shade.pt --local-dir models
cp models/wrist_yolo_v3_shade.pt models/wrist_yolo.pt                      # 2) 같은 이름으로 둠
python wrist_servo.py --fit-target all                                      # 3) 추종 목표를 새 상자 기준으로 다시 (data/wrist_servo.json)
python live.py                                                              # 4) 손목 화면의 상자 확인
```
- `config.yaml`의 `servo.weights`만 바꾸면 안 됩니다. 실행(`run.py`)은 그 값을 쓰지만 `--fit-target`, `--calib`, `live.py`는 `models/wrist_yolo.pt`를 그대로 읽어 서로 다른 모델을 쓰게 됩니다.
- 새 모델은 초록·노랑의 그늘진 옆면까지 상자에 넣습니다(`servo.shade_fill: true`와 같은 기준). 그래서 3)을 하지 않으면 초록·노랑에서 목표 크기와 측정 크기의 기준이 어긋납니다.
- 데이터·학습 다시 만들기: `tools/make_wrist_shade_dataset.py`(15에피소드 좋은 프레임 + 위 카메라 30장 + 색·그늘 증강), 비교: `tools/eval_wrist_yolo.py`.

### 5-4. 조명 색이 바뀌어도 추종 색 판별 유지 (12/11, `servo.white_balance`, `servo.yolo_gate`)
- `white_balance: true`: 색을 정하기 전에 손목 화면의 흰 바닥·종이 색을 이 장소의 평소 값(`data/wrist_servo.json`의 `wb_ref`)과 비교해 조명 색을 되돌립니다. 한 실행 동안의 중앙값을 쓰고, 평소 조명이면 화면을 그대로 씁니다. YOLO는 원래 화면을 봅니다.
- `yolo_gate: soft`: YOLO 상자 밖에 있는 색 덩어리(나무 책상 조각 등)는 같은 색 YOLO 상자가 있으면 버립니다.
- 기준을 다시 잴 때(카메라·조명 설정을 바꿨을 때): `python wrist_servo.py --fit-wb all`(텔레옵 녹화) 또는 `--fit-wb images`(`data/calib_wrist` 사진).
- 끄기: `white_balance: false`, `yolo_gate: off` 이면 12/10과 같은 동작.
- 확인(로봇 없이): `IK_SITE=classroom python tools/eval_wrist_yolo.py eval --set datasets/wrist_class_runs_test:test --conditions orig,warm20,cool20,shade --variants base,wb+soft --model new=models/wrist_yolo_v3_shade.pt`

## 6. 속도 튜닝 (정확도 확보 후)
| 설정 | 효과 |
|---|---|
| `vmax_deg_s` ↑ (현재 90, 텔레옵 최대 약 180) | 모든 이동이 빨라짐. 충돌 정지 기준도 속도에 맞춰 늘어남 |
| `amax_deg_s2` ↑ | 출발·정지가 빨라짐. 너무 크면 큐브를 떨어뜨림 |
| `tol_transit` ↑ | 허공 구간에서 완전히 멈추기 전에 다음 동작으로 넘어감 |
| `z_carry` ↓ | 벽 9cm + 큐브를 넘는 최소 높이까지 |
| `gripper_close_wait` ↓ | 집기 대기 시간 |

## 주의
- 작업 범위: URDF로 계산하면 반경 약 30cm까지는 수직으로 집을 수 있고, 약 40cm까지는 기울여서 집을 수 있습니다. 12/08 사진으로 추정하면 **바구니 먼 끝(위쪽)은 로봇에서 50cm 이상이라 닿지 않을 수 있습니다.** `--reach`로 확인하세요. 닿지 않는 큐브는 경고를 띄우고 건너뜁니다.
- `rest_pose`가 없으면 프로그램이 끝날 때 토크가 꺼지므로 팔을 손으로 받쳐야 합니다.

## 7. yolo-detector 브랜치 사용법

### 7-1. 12/10 (HSV 기본, 5개)
1. `config.yaml`
   - `robot.port`: 0절 방법으로 확인한 값. `robot.id`: 이 팔을 캘리브레이션할 때 쓴 id (우리 맥 로봇 PC 기존 파일 이름은 `follower1`)
   - `detector.backend: hsv` (기본값 그대로)
   - `task.mode: instance`, `task.n_cubes: 5` (원래 방식으로 돌리려면 `task.mode: legacy` 또는 `python run.py --legacy`)
   - `place_grid.a4_corners_xy`: `--teach`로 A4 네 꼭짓점을 재서 넣으면 3×3 자리가 A4 안에서 팔에 가장 가까운 곳으로 자동 배치됩니다. 비워 두면 `center_xy`(12/08 사진 추정값)를 씁니다.
   - `geometry.basket_corners_xy`: 바구니 **바닥** 네 구석. 넣으면 벽에 붙은 큐브를 집을 때 집게 닫힘 방향이 벽과 평행하게 바뀌고(`kinematics.wall_aware_roll`), 바구니 쪽 자리부터 채웁니다.
2. 2절(색 보정)에서 `f`로 바닥 ROI를 다시 잡습니다.
3. 확인 순서
```bash
python slots.py                               # 놓는 자리 9곳 좌표와 도달 여부
python run.py --plan-only                     # 검출 개수, 큐브별 집기 자세, 배정된 자리
python run.py --hover                         # 큐브 위 1cm 에 멈춤
python run.py --one red                       # 1개
python run.py                                 # 전체 (task.n_cubes 개)
```
- 놓을 때마다 다시 찍습니다(`task.reshoot: every`). 비용은 1회 약 0.13~0.19 s(프레임 읽기 0.12~0.16 s + 검출 2.5 ms, 추정 포함)이고, 9개면 약 1~1.5 s가 더 듭니다. 대신 옆 큐브가 밀렸을 때 헛집기(1회 약 3~5 s, 추정)를 막습니다. 목록만 쓰려면 `on_fail`.
- 재촬영에서 큐브가 2개 이상 한꺼번에 사라지면(팔에 가림, 조명 순간 변화) 이전 목록을 한 번 더 유지합니다(`tracker.py`).

### 7-2. 9개 / 빌 때까지
- `task.n_cubes: 9` 또는 `python run.py --n 9`. `0`이면 놓을 자리 수(9)까지 바구니가 빌 때까지 반복합니다.
- 같은 색이 여러 개여도 개체마다 따로 추적합니다. 같은 색 큐브가 붙어 있으면 면적(`colors.json` `cube_area_px`, 12/08 사진 기준 600 px)으로 개수를 추정해 나눕니다. 평가 자리 카메라 높이가 다르면 `python detect.py 사진 --instances`로 면적을 보고 고칩니다.

### 7-3. YOLO 켜기 (12/15, 현장 데이터로 학습한 뒤에만)
```yaml
detector:
  backend: yolo          # 또는 hybrid (YOLO + YOLO 가 놓친 자리의 HSV)
  yolo:
    weights: models/cubes_yolo.onnx
    runtime: auto        # .onnx -> onnxruntime, .pt -> PyTorch
    onnx_provider: coreml
```
- 로봇 PC 파이썬 환경에 `onnxruntime`이 있어야 합니다(`.onnx` 추론은 ultralytics 없이 됨). 없거나 가중치 파일이 없으면 시작할 때 "HSV 로 대체"를 출력하고 HSV로 돕니다.
- 프레임마다 YOLO 검출 수가 기대보다 적고 HSV가 더 많이 찾으면 그 프레임은 HSV 결과를 씁니다.
- 큐브 각도는 OBB 모델이 아니라 **검출 박스 안 채도 마스크 + minAreaRect**로 계산합니다. 큐브는 90° 대칭이라 OBB 각도 회귀가 0°/90° 경계에서 불안정하고 회전 박스 라벨이 따로 필요합니다. 흰 바구니 위라 마스크가 깨끗하고, 집기에 필요한 정밀도(±10° 정도)는 충분합니다.
- 이 맥(M4)에서 잰 nano 모델 추론 시간(640×480): ONNX+CoreML 약 5 ms, PyTorch MPS 약 9 ms, ONNX CPU 약 11 ms, PyTorch CPU 약 26 ms. 큐브당 동작 2~3 s에 비하면 어느 것이든 무시할 수준입니다.

## 8. YOLO 데이터 준비·학습 (실행 순서)
학습은 로봇 PC의 lerobot 환경을 건드리지 않도록 별도 가상환경에서 하는 것을 권장합니다(`pip install -r requirements.txt -r requirements-yolo.txt`).
```bash
# 1) 평가 자리에서 위 카메라 사진 모으기 (SPACE 저장, a 자동저장). 로봇은 안 씀
python tools/collect_photos.py --cam 0 --out datasets/raw/1215_site
# 2) HSV 로 자동 라벨 + 검수 시트 (사진당 기대 개수와 다르면 CHECK 표시)
python tools/autolabel_hsv.py --images "datasets/raw/1215_site/*.png" --out datasets/cubes --expect 9
#    -> datasets/cubes/preview/sheet_*.jpg 를 보고 틀린 라벨은 지우거나 라벨 도구(CVAT, Label Studio 등)로 고침
# 3) 학습용 증강 추가 (색 변화 사본 + 큐브 오려 붙인 합성 배치). val 은 그대로
python tools/make_train_aug.py --data datasets/cubes --jitter 3 --synth 200
# 4) 학습 -> ONNX 내보내기 -> 추론 시간 측정 -> models/cubes_yolo.onnx 로 복사
python tools/train_yolo.py --data datasets/cubes/cubes.yaml --model yolo26n.pt --epochs 60
# 5) HSV 와 비교 (조명 변화 사본 포함)
python tools/eval_detectors.py --images "datasets/cubes/images/val/*.png" --weights models/cubes_yolo.onnx
```
- 사진 수 목표: 배치 30가지 이상 × 조명 2~3가지, 합계 150~300장. 벽에 붙은 큐브, 구석, 돌아간 큐브, 붙어 있는 큐브, 같은 색 여러 개, 팔이 일부 가린 장면을 꼭 넣습니다.
- 자동 라벨은 HSV가 맞게 찾은 것만 라벨이 됩니다. HSV가 놓친 큐브는 라벨에서도 빠지므로 검수 시트에서 CHECK 표시된 사진은 반드시 확인합니다. HSV가 잘 되는 조명에서 찍고, 조명 변화는 3)의 증강으로 보충하는 것이 가장 빠릅니다.
- 학습 시간: 이 맥(M4, MPS)에서 사진 246장(원본 24 + 증강) 40 epoch에 약 8분이 걸렸습니다(시험 학습 실측, epoch당 약 12초). 300장 60 epoch면 대략 15분 안팎으로 예상합니다. `--time-hours`를 주면 ultralytics가 `--epochs` 대신 그 시간을 다 씁니다.
- 가중치, `runs/`, `datasets/`, `models/`는 `.gitignore`로 레포에 들어가지 않습니다.

## 9. 오프라인 시험
```bash
python -m unittest discover -s tests -v
TEST_H=/레포밖/H_test.npy python -m unittest discover -s tests -v        # plan-only, 9개 가짜 로봇 루프까지
TEST_YOLO_WEIGHTS=models/cubes_yolo.onnx python -m unittest discover -s tests -v   # 학습한 YOLO 가 있을 때
```
- 로봇·카메라·시리얼 포트를 쓰지 않습니다. `TEST_H`는 시험용 호모그래피라 레포에 넣지 않습니다.
