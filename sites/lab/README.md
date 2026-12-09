# 연구실(lab) 보정 파일

이 폴더의 파일은 연구실 배치(카메라·조명·로봇 위치)에서 잰 값만 넣는다. 강의실 값은 레포 루트에 있고 서로 대신 쓰이지 않는다.
어느 쪽을 쓰는지는 레포 루트의 `.site` 파일(이 PC: `lab`) 또는 환경변수 `IK_SITE` 로 정한다. 상태 확인: `python site_paths.py`

| 파일 | 만드는 법 |
|---|---|
| `config.yaml` | 강의실 설정을 복사해 만든 연구실 설정. 포트·로봇 id·카메라는 이 PC 값. `[연구실 미측정]` 표시가 붙은 자세·놓는 자리는 다시 잴 것 |
| `colors.json` | `python calib_hsv.py` (색 범위, 바구니 ROI) |
| `H.npy`, `data/calib_points_episodes.json` | 텔레옵 10 에피소드 녹화 뒤 `python calib_from_episodes.py <repo_id> --write` |
| `data/wrist_servo.json` | `python wrist_servo.py --fit-target all` → 실행하며 걸음이 쌓이면 `python wrist_servo.py --refit` (처음에는 `--calib`) |
| `data/servo_steps.jsonl`, `data/servo_offsets.jsonl` | 실행하면 자동으로 쌓임 |
| `data/basket_rim.json` | `python calib_homography.py --teach-basket` (`geometry.rim_from_camera: true` 면 없어도 됨) |
| `logs/trials.csv` | 실행하면 자동으로 쌓임 |

강의실 값으로 잠깐 돌려 보기(예: 강의실 사진으로 계획 확인): `IK_SITE=classroom python run.py --plan-only --image data/hsv_imgs/top_000.png`

## 장치 이름 (udev)
`udev/70-ik-lab.rules` 를 `/etc/udev/rules.d/` 에 넣으면 `/dev/cam_top`(USB 포트 1-14), `/dev/cam_wrist`(1-9)가 생기고 모터 보드를 sudo 없이 쓸 수 있다. 설치 명령은 파일 첫머리에 있다.

## 로봇 캘리브레이션
연구실 보드(시리얼 5AE6055026)는 강의실 팔로워(5AE6085961)와 다르다. `lerobot-calibrate --robot.type=so101_follower --robot.port=<포트> --robot.id=lab_follower` 로 따로 캘리브레이션한다.

## 로봇이 스스로 하는 보정 (리더 팔·텔레옵 없이)
바구니를 치운 빈 책상에서 한다. 초록 큐브 1개가 필요하다.
```bash
python calib_auto.py --dry                         # 로봇 없이 자리 목록·흐름 확인
python calib_auto.py --probe-only --max-points 6   # 예행연습: 큐브 없이 책상 높이만 6곳
python calib_auto.py                               # 책상 높이 -> 큐브 받기 -> 자리마다 놓고 찍기 -> H.npy
python wrist_servo.py --fit-target-images --color green   # 같은 때 저장한 손목 사진으로 추종 목표
python wrist_servo.py --calib --color green        # 추종 관계(M): 큐브 위에서 조금씩 움직이며 잼 (바구니 없이)
```
바구니 벽 위치(`geometry.basket_corners_xy`)는 연구실에서 아직 모르므로 비워 두었다. 바구니를 놓은 뒤에는
`run.py` 가 화면에서 테두리를 찾았다고 출력하는지 먼저 확인할 것(못 찾으면 벽 충돌 검사 없이 움직인다).

## 실행 순서 (12/09 저녁 기준, 5/5 확인)
1. `python tools/place_guide.py` : 위 카메라 화면에 바구니(흰 선)·A4(하늘색)·놓는 자리(노란 원)를 겹쳐 보여 줌. 맞춰 놓고 q.
2. `python run.py --plan-only` : 팔을 움직이지 않고 큐브 5개 인식과 집기 계획 확인.
3. `python run.py --hover --slow` : 집지 않고 큐브 위에서 손목 카메라 추종만 (한 바퀴).
4. `python run.py --one yellow --slow` -> `python run.py --slow` -> `python run.py`.
   실시간 창은 `python live.py` (따로 실행).

## 연구실에서만 켜는 것 (config.yaml)
- `geometry.jaw_check` : 벽 충돌 검사에 벌어진 집게(움직이는 턱)를 넣음. 없으면 벌린 턱이 바구니 벽을 침.
- `servo.center_mode: lateral` : 추종 중 옆으로 돌아가는 거리를 줄임 (기존 방식은 4~6cm 돌아갔다 옴).
- `geometry.rim_mag: 1.035` : 바구니 테두리가 바닥보다 크게 보이는 비율 (강의실 1.067).
- 흰 책상이라 바구니 테두리는 '책상이 바구니보다 살짝 누렇다'는 차이로 찾는다 (basket_vision.py 가 화면의 흰 넓이를 보고 자동 전환).

## 알려진 한계
- 로봇에서 40cm 넘게 먼 큐브는 집게를 55~65도 기울여 집어서 놓치기 쉽다 (12/09 빨강 2번 실패 후 성공).
- 바구니의 로봇 쪽 벽은 화면에서 찾은 위치가 실제보다 1.5cm쯤 로봇 쪽으로 잡힌다.
- 손목 추종 관계(M)의 좌우 계수는 측정이 흩어져(7~15 px/mm) 10.5 로 정했다. `python wrist_servo.py --calib` 는 집게가 큐브를 밀지 않게 고쳤지만 그 뒤로 다시 재지는 않았다.
- 실행 중 바구니에 손을 넣으면 손이 주황 큐브로 인식될 수 있다.

전체 작업 내용과 실행 기록: `docs/보고서_연구실_1209.md`
