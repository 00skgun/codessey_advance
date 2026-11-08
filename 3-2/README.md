# 영상 속 움직이는 사람·물건을 따라가며 표시해주기

OpenCV MOG2 배경 차분으로 움직이는 영역을 찾고, 중심점 거리로 ID를 유지하는 비디오 분석 앱이다. 바운딩 박스·중심점·궤적·처리 FPS를 표시하고, 등록 이미지의 ORB 특징점으로 `TARGET DETECTED (Target Found)`를 출력한다. 딥러닝 모델, `cv2.dnn`, MediaPipe, SciPy는 사용하지 않는다.

**제출 보고서:** [한계 분석 및 실측 결과](docs/REPORT.md). 정량 표는 **합성 통제 영상**에서 측정했고, 별도의 **실제 보행자 영상 25초**도 실행·육안 검토했다. 실제 사람에 대한 정확도로 합성 결과를 해석하지 않는다.

![실제 영상 실행 화면](outputs/real_review.jpg)

## 설치 및 실행

Python 3.10 이상 권장. Python 3.12.7 / OpenCV 4.13.0 / NumPy 2.4.1에서 검증했다. Windows PowerShell 기준이며, macOS/Linux에서는 `py -3.12`를 `python3`으로 바꾸고 가상환경 경로를 `.venv/bin/python`으로 바꾼다.

```powershell
cd 3-2
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 포함된 영상으로 바로 실행: 네트워크·웹캠 불필요
.venv\Scripts\python.exe app.py --source data/synthetic/target_demo.avi --target data/target.png

# 웹캠 / 개인 영상
.venv\Scripts\python.exe app.py --source 0 --target data/target.png
.venv\Scripts\python.exe app.py --source path/to/video.mp4

# 개선 추적기, 침입 구역, 저장
.venv\Scripts\python.exe app.py --source data/synthetic/overlap.avi --assignment hungarian --kalman --zone 180,80,120,170 --output outputs/my_result.avi
```

| 조작 | 기능 |
| --- | --- |
| `q` / Esc / 창 닫기 | 종료, 리소스 해제 |
| `p` | 일시정지·재개 |
| `s` | 현재 분석 화면 PNG 저장 |
| 마우스 왼쪽 드래그 | 사각형 침입 감지 구역 지정 |
| `--start-paused` | 첫 프레임에서 일시정지 |
| `--headless` | 창 없이 전체 프레임 분석 |

기본 로그는 `outputs/sessions/날짜_시간/`에 생긴다. `frames.csv`는 전경 비율·처리 FPS·타깃 검출, `tracks.csv`는 관측된 박스·ID, `intrusions.csv`는 구역 진입 이벤트를 기록한다. `summary.json`에는 실제 실행 설정을 저장한다. FPS 표시는 분석·오버레이 처리 속도이며, 파일 재생은 원본 FPS에 맞춰 대기한다. 손실된 트랙은 내부에서만 보존하고 관측 결과로 출력하지 않는다. 침입 알림은 ID별 진입에 기반하므로 ID 단절은 중복 경고의 원인이 될 수 있다.

## 실제 공개 영상 재현

```powershell
.venv\Scripts\python.exe scripts/prepare_data.py --download-real
.venv\Scripts\python.exe app.py --source data/real/vtest_25s.avi --min-area 120 --headless --output outputs/real_demo.avi --log-dir outputs/real_run
```

OpenCV 4.10.0에 수록된 [vtest.avi](https://github.com/opencv/opencv/blob/4.10.0/samples/data/vtest.avi)의 0~249 프레임(25초)을 640×480으로 변환한다. 원본 SHA-256을 검사하며, 출처·변환·체크섬은 [manifest](data/manifest.json)에 기록한다. 원본과 실제 영상 파생 AVI는 Git에서 제외하고 내려받기 명령과 실행 로그·검토 이미지를 제공한다. 사람의 신원을 식별하지 않으며 이 영상에 대한 조밀한 정답 ID 라벨은 만들지 않았다.

## 전체 실험 재현

```powershell
# 합성 입력 4개(각 25초), 타깃 데모, 정답 좌표·이벤트 재생성
.venv\Scripts\python.exe scripts/prepare_data.py
# 7설정 × 4조건, 14,000프레임, 210개 이벤트 결과
.venv\Scripts\python.exe scripts/evaluate.py
# 타깃 데모 전체 실행: 0~79 프레임 양성, 80~99 프레임 음성
.venv\Scripts\python.exe app.py --source data/synthetic/target_demo.avi --target data/target.png --headless --zone 220,80,160,170 --output outputs/target_demo.avi --log-dir outputs/target_run
# 위 실제 영상·타깃 데모를 실행한 다음 검토 이미지 생성
.venv\Scripts\python.exe scripts/build_evidence.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

합성 영상을 생성할 때만 정답 위치를 저장한다. 검출기·추적기는 정답을 입력받지 않는다. 측정기는 IoU 0.2 이상인 박스를 일대일 대응하고, 5프레임 ID 전환·10프레임 연속 미검출 기준을 적용한다. 과제의 수동 관찰을 지원하는 전체 프레임 타임라인과 겹침 전후 연속 5프레임을 제공하며, 에이전트의 육안 대조 결과는 [수동 검토 기록](outputs/manual_review.csv)에 분리했다. 사용자 본인의 실촬영·수동 계수를 수행했다고 주장하지 않는다.

## 구성

| 파일 | 역할 |
| --- | --- |
| [app.py](app.py) | VideoCapture, 오버레이, 키보드·마우스, 로그·영상 저장 |
| [tracker.py](tracker.py) | ID·수명·궤적, Greedy/Hungarian, IoU, Kalman |
| [vision.py](vision.py) | MOG2, 그림자 제거, 열림·닫힘, 윤곽선·면적 필터 |
| [features.py](features.py) | ORB, Hamming, ratio test, RANSAC 기하 검증 |
| [evaluation.py](evaluation.py) | 정답 대응과 지속 시간 기반 이벤트 측정 |
| [docs/REPORT.md](docs/REPORT.md) | 실패 분석, 학습률 비교, 딥러닝이 필요한 이유 |
| [outputs/tracking_summary.csv](outputs/tracking_summary.csv) | 조건·방법별 실측 요약 |
| [outputs/tracking_events.csv](outputs/tracking_events.csv) | 영상명·조건·프레임·ID 전환·실패·메모 |
| [outputs/evaluation_run.json](outputs/evaluation_run.json) | 버전·처리량·소스 체크섬 |
| [tests](tests) | 할당 최적성, 임계 프레임, ID 수명, 영상 입출력·키 제어 |

웹캠 장치 접근과 다양한 OS의 실제 키 이벤트·마우스 드래그는 환경별 추가 확인이 필요하다. 키 제어 자동 테스트는 GUI 함수를 대체하여 분기 동작을 검증했다. 검증된 정확한 라이브러리 버전은 [requirements-verified.txt](requirements-verified.txt)에 있다.
