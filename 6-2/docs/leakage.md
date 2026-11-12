# 데이터 누수 방지 근거

## 이미지

1. `src/prepare_data.py`에서 원본 Train/Test 출처를 먼저 구분합니다.
2. 클래스별 Train 40장과 Validation 100장은 서로 다른 ID로 선택합니다. Test는 원본 Test에서 200장씩 선택합니다.
3. 이미지의 원본 픽셀 SHA-256이 이미 등장하면 건너뜁니다. `data/image_manifest.csv`로 실제 구성을 확인할 수 있습니다.
4. 증강은 분할을 마친 뒤 Train에서만 만듭니다. 같은 원본에서 나온 증강본이 Validation/Test에 들어가지 않습니다.
5. 정규화는 사전학습 모델에 고정된 ImageNet 통계를 사용합니다. 현재 데이터 전체로 fit하지 않습니다.
6. Validation loss 최소 체크포인트를 복원합니다. Test는 이미지 개선 방식을 결정한 뒤 한 번씩 평가합니다.
7. 실패 태그와 증강 선택에는 Validation 오분류만 사용합니다. Validation에 대한 개발 과정의 적응은 있으므로 마지막 Test를 별도로 유지합니다.

동일 픽셀 중복은 검사하지만 시점이나 구도가 약간 다른 근접 중복 및 사전학습 데이터와의 완전한 중복은 보장하지 않습니다.

## 시계열

| 누수 지점 | 흔한 실수 | 적용한 방지책 | 확인 위치 |
| --- | --- | --- | --- |
| 분할 | 날짜를 무작위로 섞음 | 시간순 70/10/20 | `split_boundaries`, `data/series_split.json` |
| 스케일링 | 전체 기간으로 평균·표준편차 계산 | `values[:train_end]`만 fit | `train_model`, 모델 metadata |
| 변화량 스케일링 | Validation 차분까지 fit | `np.diff(values[:train_end])`만 fit | `train_model` |
| 윈도우 | t일 정답이 입력에 포함 | `[t-window:t]`로 t를 제외 | `make_windows` |
| 이동평균 | 당일값 포함 또는 centered window | `shift(1).rolling(5)` | `causal_features` |
| EMA | 당일값이 들어감 | `shift(1).ewm(...)` | `causal_features` |
| 선형회귀 | 전체 기간으로 회귀 fit | Train의 lag와 정답으로만 fit | `fit_predict_baselines` |
| 결측 처리 | 미래값으로 보간 또는 backfill | 결측 관측일 제거, 보간 없음 | `prepare_series` |
| 모델 선택 | Test 결과를 보고 설정 변경 | Validation 기준 checkpoint와 개선 판단 | 학습 함수와 실행 기록 |

피처는 **분할 전에 전체 시간축에서 인과적으로 생성**합니다. 이는 과제 조건과 일치하며, 각 행이 해당 시점보다 이전 값만 보므로 미래 정보가 필요하지 않습니다. 피처 생성 후 목표 날짜를 기준으로 Train/Validation/Test에 배정합니다.

Validation 첫 입력은 Train 끝부분을 볼 수 있고, Test 첫 입력은 이전 구간의 관측값을 볼 수 있습니다. 예측 시점에 이미 알려진 과거이므로 허용합니다. 상태를 다음 배치로 넘기지 않는 stateless LSTM이며, 미래 입력이나 미래 hidden state를 역방향으로 읽지 않습니다.

Test는 하루씩 다음 관측일을 맞히는 rolling one-step 평가입니다. Test 시작일에 향후 전체 기간을 동시에 예측하는 다단계 예측과 구분합니다. FRED의 실제 공개 지연을 반영한 거래 전략 평가도 아닙니다. 관측값을 사용할 수 있게 된 후 예측한다는 오프라인 가정입니다.

## 실제로 검증하는 방법

`python -m unittest discover -s tests -v`

테스트는 미래값을 아주 큰 값으로 바꾸어도 과거 시점의 피처와 입력이 변하지 않는지 확인합니다. 저장된 scaler의 표본 수·평균·표준편차를 Train 통계와 대조하고, 모든 모델의 Test 날짜가 같은지도 확인합니다. 실험 산출물까지 생성한 뒤 실행해야 합니다.

원/달러 데이터는 FRED에서 현재 내려받은 과거 시계열입니다. 데이터 수정에 따른 vintage 누수 가능성까지 제거한 point-in-time 백테스트라고 주장하지 않습니다. 출처와 다운로드 파일 해시는 `data/provenance.json`에 기록합니다.
