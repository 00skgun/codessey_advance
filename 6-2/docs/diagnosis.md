# 성능 진단 보고서

## 1. 한 문장으로 설명하기
이미지에서는 이미 배운 시각 특징을 재사용하고, 시계열에서는 과거만 사용해 다음 관측일 환율을 예측했습니다. 성능은 실제 실행한 결과이며 보너스인 하이퍼파라미터 탐색과 Attention은 구현하지 않았습니다.

## 2. 실험 구성
- 이미지: CIFAR-10의 bird, cat, deer, dog, horse. 클래스당 Train 40장, Validation 100장, Test 200장. Train 총 200장으로 Few-shot 조건인 50장 미만을 만족합니다.
- Scratch: 무작위 초기화 ResNet18을 처음부터 학습합니다.
- Linear Probing: ImageNet ResNet18의 특징 추출기는 고정하고 마지막 선형 분류기만 학습합니다. BatchNorm 통계도 고정합니다.
- Fine-tuning: 같은 Linear Probing 체크포인트에서 출발해 전체 가중치를 학습합니다.
- 개선 Fine-tuning: 같은 출발점에서 약한 자르기·좌우 반전·색상 증강, Dropout 0.3, weight decay 0.01, 작은 학습률을 적용합니다. 작은 데이터에 민감한 BatchNorm 이동통계는 고정하지만 affine 가중치를 포함한 전체 파라미터는 학습합니다.
- 시계열: FRED DEXKOUS의 2018~2025년 실제 관측일 환율. 누락값은 제거하고 보간하지 않습니다. Naive, SMA(5), EMA(0.3), lag 20개 선형회귀를 먼저 측정한 뒤 LSTM을 학습합니다.
- 개선 LSTM: 가격 수준 대신 하루 변화량을 학습하고 직전 실제 관측값에 예측 변화량을 더합니다. hidden 16, Dropout 0.2, weight decay 0.01을 사용합니다.

## 3. 이미지 모델 비교
| model | split | loss | accuracy |
| --- | --- | --- | --- |
| scratch | Train | 1.2554 | 0.4750 |
| scratch | Validation | 1.6271 | 0.3460 |
| scratch | Test | 1.5542 | 0.3460 |
| linear_probe | Train | 0.1422 | 0.9700 |
| linear_probe | Validation | 0.7604 | 0.7140 |
| linear_probe | Test | 0.7883 | 0.7180 |
| finetune | Train | 0.0008 | 1.0000 |
| finetune | Validation | 1.0315 | 0.7300 |
| finetune | Test | 1.0498 | 0.7070 |
| finetune_regularized | Train | 0.0293 | 0.9850 |
| finetune_regularized | Validation | 0.7719 | 0.8020 |
| finetune_regularized | Test | 0.8688 | 0.7450 |

Linear Probing은 Scratch 대비 Test 정확도 **+37.20%p** 차이를 보였습니다. 개선 Fine-tuning은 초기 Fine-tuning 대비 **+3.80%p** 차이입니다. %p는 정확도의 단순 차이이고 상대 개선율 %와 다릅니다. 최종 추천 모델은 Test가 아니라 Validation loss로 선택한 **linear_probe**입니다.

모델 선택 기준은 Validation cross entropy입니다. 정확도는 맞힌 비율만 보지만 cross entropy는 확신하며 틀린 예측에 더 큰 벌점을 주므로 순위가 다를 수 있습니다. 모델별 정확도는 표에서 함께 비교하며 Test를 본 뒤 선택 기준을 바꾸지 않았습니다.

![이미지 비교](../artifacts/figures/transfer_comparison.png)

## 4. 편향과 분산 진단
| model | Train_loss | Validation_loss | loss_gap | accuracy_gap_pp |
| --- | --- | --- | --- | --- |
| scratch | 1.2554 | 1.6271 | 0.3716 | 12.9000 |
| linear_probe | 0.1422 | 0.7604 | 0.6182 | 25.6000 |
| finetune | 0.0008 | 1.0315 | 1.0307 | 27.0000 |
| finetune_regularized | 0.0293 | 0.7719 | 0.7426 | 18.3000 |

- **scratch**: Train 47.5%, Validation 34.6%. Train부터 충분히 맞히지 못해 높은 편향·학습 부족을 우선 의심합니다. Validation 격차도 별도로 확인합니다.
- **linear_probe**: Train 97.0%, Validation 71.4%. Train과 Validation 정확도 격차가 15%p보다 커 높은 분산의 증거가 있습니다.
- **finetune**: Train 100.0%, Validation 73.0%. Train과 Validation 정확도 격차가 15%p보다 커 높은 분산의 증거가 있습니다.
- **finetune_regularized**: Train 98.5%, Validation 80.2%. Train과 Validation 정확도 격차가 15%p보다 커 높은 분산의 증거가 있습니다.

위 15%p는 이 보고서에서 격차를 설명하기 위한 참고선일 뿐 보편적인 판정 기준은 아닙니다.

![이미지 Loss](../artifacts/figures/image_loss_curves.png)

표의 Train loss는 증강을 끄고 eval 모드에서 다시 측정한 값입니다. 따라서 Validation loss와 같은 조건으로 비교합니다. `optimization_loss`는 증강·Dropout이 적용된 학습 중 손실이며 진단용 Train loss와 구분합니다.

Train loss는 작은데 Validation loss와 정확도 차이가 크면 과적합, 즉 높은 분산의 증거입니다. Train과 Validation이 모두 나쁘고 차이가 작으면 높은 편향을 의심합니다. 단, 절대 loss에 공통 임계값이 있는 것은 아닙니다. 작은 데이터와 낮은 해상도 때문에 생기는 한계도 함께 봐야 합니다.

과적합을 줄이려고 이미지 증강, Dropout, weight decay, 낮은 backbone 학습률, Validation 최소 loss 체크포인트 복원을 적용했습니다. 여러 처치를 한 번에 바꿨으므로 특정 처치 하나의 효과라고 단정하지 않습니다. 개선이 없는 경우도 결과 그대로 남깁니다.

## 5. 오차 분석과 개선의 연결
Linear Probing이 실제로 틀린 Validation 이미지 중 seed=42로 40개를 추출했습니다. Test를 보고 증강 방식을 고르지 않았습니다. 가장 많은 관찰 태그는 **배경/잡음 16건 (40.0%)**입니다.

따라서 이 표본에서는 빈도가 가장 높은 **배경/잡음**를 우선 개선 대상으로 삼았습니다. 예측 확률이 0.9 이상인데 틀린 사례도 **9건** 있으므로 예측 확률을 곧바로 신뢰할 수 있는 확률로 해석하지 않습니다.

| failure_tag | count | percentage |
| --- | --- | --- |
| 배경/잡음 | 16 | 40.0 |
| 클래스 유사성 | 15 | 37.5 |
| 데이터 품질 | 8 | 20.0 |
| 모델 한계 | 1 | 2.5 |

이미지의 작은 동물·복잡한 배경·낮은 해상도·비슷한 동물 형태를 보고 약한 crop, 밝기/대비 변형과 정규화를 적용했습니다. 32×32 원본을 224×224로 늘려도 잃어버린 세부 정보가 복원되지는 않습니다. 태그는 보이는 현상에 대한 가설이며 인과관계의 증명이나 라벨 오류 확정이 아닙니다. 무작위로 뽑은 40개 오분류 안의 비율이므로 전체 데이터의 원인 비율로 일반화할 수 없습니다.

**검토 상태:** AI가 실제 이미지를 시각적으로 확인해 초안 태그를 작성했습니다. CSV에 기록된 사람 직접 검토는 **0건 / 40건**입니다. 기록이 없는 행은 `human_reviewed=False`이며 사람이 확인했다고 표시하지 않았습니다. [40건 분석표](../artifacts/error_analysis/error_analysis.csv)와 [검토 화면](../artifacts/error_analysis/review.html)을 확인한 뒤 검토자와 수정 의견을 남겨야 합니다. 사람 직접 확인 조건이 충족되었는지는 이 기록과 실제 검토 여부를 기준으로 판단해야 합니다.

개선 모델은 이 40건 중 **22건**을 정답으로 바꿨습니다. [사례별 개선 전후](../artifacts/error_analysis/improvement_followup.csv)를 제공합니다. 원래 틀린 사례만 모은 부분집합이므로 이 수치를 전체 정확도 개선으로 해석하지 않습니다. 전체 Validation/Test 비교표를 함께 확인해야 합니다.

## 6. 시계열 결과와 해석
| model | MAE | RMSE | MAPE_pct |
| --- | --- | --- | --- |
| Naive | 5.7817 | 7.9139 | 0.4124 |
| SMA_5 | 8.1333 | 10.8395 | 0.5795 |
| EMA_03 | 7.4513 | 10.0218 | 0.5309 |
| Linear_lag20 | 5.8643 | 7.9032 | 0.4181 |
| LSTM_level | 12.0824 | 15.4044 | 0.8471 |
| LSTM_delta | 5.7509 | 7.9120 | 0.4102 |

기본 LSTM에서 변화량 LSTM으로 바꾼 Test MAE 상대 개선율은 **+52.40%**입니다. 이는 초기 모델 대비 개선이지 모든 베이스라인보다 우수하다는 뜻은 아닙니다. [베이스라인별 개선율](baseline_comparison.md)에 음수 결과까지 모두 기록했습니다.

Naive 대비 MAE 개선은 **+0.53%**이고, 선형회귀 대비 RMSE 개선은 **-0.11%**입니다. Naive와의 작은 차이는 단일 구간·단일 seed의 측정값이므로 통계적으로 유의하거나 다른 시기에 유지된다고 주장하지 않습니다. MAE와 RMSE의 우승 모델이 다를 수 있습니다.

![시계열 Loss](../artifacts/figures/timeseries_loss_curves.png)
![예측과 실제](../artifacts/figures/prediction_vs_actual.png)

환율의 하루 변화는 작지만 방향은 불확실합니다. 그래서 직전 값 그대로인 Naive가 강한 기준입니다. 수준 LSTM은 Train 범위를 벗어난 환율 수준에서 편향을 보일 수 있습니다. 변화량 학습은 수준 이동의 부담을 줄여도 다음 날 충격을 알려 주는 새 정보를 만들어 내지는 않습니다. LSTM이 Naive를 이기지 못하면 이 데이터·입력에서는 단순 모델을 우선 선택하는 것이 합리적입니다.

두 LSTM의 loss는 각각 다른 목표값을 표준화한 MSE입니다. 그래프 높이를 직접 비교하지 않고 동일 원 단위 MAE/RMSE로 모델 간 우열을 판단합니다. 시계열 Train/Validation 차이는 과적합 외에 변동성·분포 이동의 영향도 받습니다.

## 7. 재현성과 해석의 한계
- seed 42의 단일 분할·실험입니다. 다중 seed 신뢰구간이나 통계적 유의성은 주장하지 않습니다.
- Scratch와 전이학습의 데이터는 같지만 초기 가중치와 학습 방식, epoch 수가 다릅니다. 제한된 학습 예산에서의 비교이며 Scratch의 최대 성능에 대한 결론은 아닙니다.
- 사전학습 ImageNet과 CIFAR의 의미적 클래스 중복은 전이학습 설정의 일부입니다. 사전학습 데이터와 평가 이미지 사이의 완전한 중복 여부까지 감사하지는 않았습니다.
- 모델 선택에는 Validation만 사용했습니다. 이미지 Test는 모든 개선 방식을 확정한 후 평가했습니다. 시계열 Test 수치는 자동 기록되지만 개선 결정은 Validation 결과만을 근거로 했습니다.
- FRED는 수정될 수 있는 현재 시점의 과거 데이터입니다. 실제 발표 시각·과거 데이터 빈티지까지 복원한 투자 백테스트가 아닙니다. 예측은 각 관측값이 이용 가능해진 이후 다음 관측일을 맞히는 오프라인 실험입니다.
- 전체 증강 효과와 각 원인 태그의 인과효과를 분리한 추가 실험은 하지 않았습니다.
