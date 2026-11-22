# AI 심화 학습: 어디서 틀리는지 찾고 개선하기

이미지 전이학습과 환율 시계열 예측을 실제로 실행하고, 오차를 분석하는 과제입니다. 보너스인 하이퍼파라미터 탐색과 Attention은 제외했습니다.

## 먼저 볼 파일

1. **[쉽게 설명하는 평가 대비 문서](docs/explain.md)**: 처음 읽을 때와 발표 준비에 사용합니다.
2. **[성능 진단 보고서](docs/diagnosis.md)**: 실제 결과, 학습 곡선, 편향·분산 진단, 개선의 효과와 한계입니다.
3. **[베이스라인 비교](docs/baseline_comparison.md)**: 시계열 오차와 상대 개선율입니다.
4. **[누수 방지 근거](docs/leakage.md)**: 코드에서 미래 정보 사용을 어떻게 막았는지 설명합니다.
5. **[평가요소 대응표](docs/checklist.md)**: 평가 질문과 구현·결과 파일을 연결합니다.
6. **[진행 과정](docs/process.md)**: 어떤 순서와 이유로 과제를 진행했는지 설명합니다.

## 과제를 이해하는 순서

`데이터 분할 → 쉬운 기준 모델 → 딥러닝 학습 → 틀린 사례 확인 → 개선 → 최종 비교`

- 이미지: 새·고양이·사슴·개·말을 분류합니다. 각 클래스의 Train 이미지는 40장입니다.
- 시계열: 지난 20개 관측일을 보고 다음 관측일의 원/달러 환율을 예측합니다.
- Train은 연습, Validation은 모델 선택, Test는 마지막 평가에 씁니다.
- 모델이 나빠진 결과도 그대로 기록합니다. 모든 숫자는 생성된 CSV에서 가져옵니다.

## 실제 실행 결과

| 이미지 모델 | Test 정확도 |
| --- | ---: |
| Scratch | 34.6% |
| Linear Probing | 71.8% |
| 기본 Fine-tuning | 70.7% |
| 개선 Fine-tuning | 74.5% |

시계열 MAE는 기본 LSTM 12.0824원에서 변화량 LSTM 5.7509원으로 줄었습니다. Naive는 5.7817원이므로 Naive 대비 개선은 약 0.53%입니다. 선형회귀보다 RMSE는 약간 높아 모든 지표에서 우수한 것은 아닙니다. 단일 실험의 작은 차이를 일반적인 우월성으로 주장하지 않습니다.

실제 오분류 40건, 필수 시각화 4종, 누수 방지 설명을 준비했고 자동 검증 9개가 통과했습니다. 이미지 모델 선택은 Validation loss를 기준으로 하므로 정확도 순위와 선택 결과가 다를 수 있습니다. 상세 근거는 진단 보고서에 있습니다.

## 직접 확인이 필요한 부분

과제 PDF는 오분류 이미지를 **사람이 직접 확인**하도록 요구합니다. [40건 오차 분석표](artifacts/error_analysis/error_analysis.csv)는 AI가 실제 이미지를 살펴 초안을 작성한 뒤, 제출자가 [검토 화면](artifacts/error_analysis/review.html)에서 원본 이미지 40건을 모두 직접 확인하고 맞지 않는 태그를 수정한 결과입니다. 검토 여부와 검토자는 `human_reviewed`, `human_reviewer` 열에 기록되어 있습니다.

내려받은 `error_analysis_reviewed.csv`를 `artifacts/error_analysis/error_analysis.csv`로 교체하고 `src.build_reports`를 실행하면 수정한 태그 통계와 검토 건수가 보고서에 반영됩니다. `src.annotate_errors`는 AI 초안으로 되돌리는 명령이므로 사람 검토 후에는 실행하지 마세요.

제출용 저장소는 [GitHub의 6-2 과제 폴더](https://github.com/00skgun/codessey_advance/tree/main/6-2)입니다. 과제 제출 페이지에 이 URL을 등록하는 단계는 별도입니다. `.gitignore`로 가상환경, 원본 데이터, 캐시, 대용량 가중치를 제외합니다.

`output/ai_advanced_assignment.zip`에는 소스·보고서·측정 결과·검토 이미지가 들어 있습니다. 학습 완료 가중치는 현재 폴더의 `artifacts/checkpoints/`에 남아 있지만 압축파일에는 포함하지 않았습니다. 다른 PC에서 가중치 검증까지 수행하려면 아래 전체 실험을 먼저 실행해야 합니다.

## 파일 구조

```text
src/
  prepare_data.py     # 공개 데이터 확보, Few-shot 분할과 해시 기록
  images.py           # Scratch / Linear Probing / Fine-tuning / 개선 모델
  baselines.py        # Naive / SMA / EMA / lag 선형회귀
  timeseries.py       # 시간순 분할, Train-only 정규화, LSTM
  error_review.py     # 실제 Validation 오분류 이미지 추출
  build_reports.py   # CSV 결과를 그래프와 보고서로 변환
  review_page.py     # 사람 검토용 로컬 화면 생성
data/                # 이미지 분할 명세와 고정한 환율 CSV
artifacts/
  metrics/           # 성능, epoch별 loss, 실행 설정
  predictions/       # 실제값과 예측값
  figures/           # 필수 4종 포함 그래프
  error_analysis/    # 오분류 40건, 이미지, 태그 통계, 검토 화면
  logs/              # 베이스라인 측정/학습/최종 평가 순서
docs/                # 한국어 보고서와 쉬운 설명
tests/               # 미래 정보 사용·분할·비교 구간 검증
```

## 실행 방법

이 폴더에는 현재 PC에서 실행한 `.venv`가 있습니다. PowerShell에서 다음과 같이 실행합니다.

```powershell
# 이미 생성된 결과의 무결성 확인
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 그래프와 보고서를 기존 결과로 다시 만들기
.\.venv\Scripts\python.exe -m src.build_reports
.\.venv\Scripts\python.exe -m src.review_page
```

다른 PC에서는 Python 3.12 가상환경을 만들고 의존성을 설치합니다. 실행에 사용한 버전은 `artifacts/environment.json`에 저장되어 있습니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

전체 실험을 다시 실행하려면 아래 순서를 따릅니다. 다운로드에는 인터넷이 필요하며 CNN은 CPU에서 시간이 걸립니다. `--model` 이름과 결과 파일명이 대응합니다.

```powershell
.\.venv\Scripts\python.exe -m src.prepare_data
.\.venv\Scripts\python.exe -m src.timeseries --stage initial
.\.venv\Scripts\python.exe -m src.images --model linear_probe
.\.venv\Scripts\python.exe -m src.images --model scratch
.\.venv\Scripts\python.exe -m src.images --model finetune
.\.venv\Scripts\python.exe -m src.error_review

# Validation 결과와 review_sheet를 확인한 뒤 개선 실험
.\.venv\Scripts\python.exe -m src.timeseries --stage improved
.\.venv\Scripts\python.exe -m src.images --model finetune_regularized

# 모델과 설정을 확정한 다음 Test 평가
.\.venv\Scripts\python.exe -m src.images --model evaluate
.\.venv\Scripts\python.exe -m src.build_reports
.\.venv\Scripts\python.exe -m src.review_page
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

재실행 환경에 따라 수치가 조금 달라질 수 있습니다. 재실행한 오분류 표본이 바뀌면 기존 태그를 그대로 붙이지 말고 새 표본을 확인해야 합니다. `error_analysis.csv`는 실제 검토 결과이므로 모델 학습 코드가 임의로 원인을 생성하지 않습니다.

## 공식 출처

- [CIFAR-10 원본 설명](https://www.cs.toronto.edu/~kriz/cifar.html): Alex Krizhevsky, Vinod Nair, Geoffrey Hinton. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.
- [CIFAR-10 배포 데이터](https://huggingface.co/datasets/uoft-cs/cifar10): 사용한 revision과 파일 SHA-256은 `data/image_source.json`에 기록했습니다.
- [ResNet18 전처리와 사전학습 가중치](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- [FRED DEXKOUS](https://fred.stlouisfed.org/series/DEXKOUS): Board of Governors of the Federal Reserve System (US), South Korean Won to U.S. Dollar Spot Exchange Rate, FRED 경유. 2018~2025년 스냅샷 사용.

현재 데이터와 단일 seed에서의 학습 실험입니다. 결과를 다른 데이터에 일반화하거나 투자 성과로 해석하지 않습니다.
