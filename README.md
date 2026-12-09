# SO-101 큐브 옮기기 (색인식 + 호모그래피 + IK)

학습 모델 없이 동작합니다: OpenCV HSV 색 분할 → 호모그래피로 로봇 좌표 변환 → 직접 구현한 IK(numpy) → LeRobot으로 모터 제어.

## 파일
| 파일 | 역할 |
|---|---|
| `kinematics.py` | URDF 파싱, FK/IK. 수직 자세가 안 되면 자동으로 최소한만 기울임. 작업 범위 밖이면 경고 |
| `robot_io.py` | LeRobot SO101Follower 래퍼 (deg 단위, 도달 대기, 가속도 설정) |
| `camera.py` | OpenCV 카메라 (최신 프레임만 사용) |
| `detect.py` | 이미지 → `{색: (x, y, yaw)}` |
| `calib_hsv.py` | 색 범위·바구니 ROI 보정 → `colors.json`, 일괄 검증 |
| `calib_homography.py` | 픽셀→로봇 호모그래피 보정 → `H.npy`, 티칭 도구(`--teach`) |
| `calib_from_episodes.py` | 녹화한 LeRobot 텔레옵 에피소드로 `H.npy` 보정 + z·그리퍼 참고값 출력 |
| `run.py` | 메인 실행, `logs/trials.csv` 기록. 경로 스트리밍, 충돌 정지, `--rest` |
| `walls.py` | 바구니 벽과 팔 전체(링크·그리퍼·들고 있는 큐브)의 충돌 검사 |
| `config.yaml` | 높이, 놓는 자리, 보정값, 속도 |
| `urdf/so101_new_calib.urdf` | TheRobotStudio SO-ARM100 저장소의 SO-101 URDF (LeRobot 새 캘리브레이션 기준) |
| `data/hsv_imgs/` | 12/08 실물 탑뷰 사진 7장 (색 범위 검증용) |

## 0. 로봇 PC 준비
```bash
pip show lerobot              # 버전 확인. use_degrees 옵션이 있는 0.3 이상 필요
pip install -r requirements.txt
ls /dev/ttyACM*               # 로봇 포트 -> config.yaml robot.port
v4l2-ctl --list-devices       # 위 카메라 번호 -> config.yaml camera.index
```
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
