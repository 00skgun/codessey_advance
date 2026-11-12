# 베이스라인 비교

모든 모델은 동일한 Test 날짜에서 다음 관측일의 환율을 예측했습니다. 실제 단위는 원/달러이며 낮을수록 좋은 오차 지표입니다.

| model | MAE | RMSE | MAPE_pct |
| --- | --- | --- | --- |
| Naive | 5.7817 | 7.9139 | 0.4124 |
| SMA_5 | 8.1333 | 10.8395 | 0.5795 |
| EMA_03 | 7.4513 | 10.0218 | 0.5309 |
| Linear_lag20 | 5.8643 | 7.9032 | 0.4181 |
| LSTM_level | 12.0824 | 15.4044 | 0.8471 |
| LSTM_delta | 5.7509 | 7.9120 | 0.4102 |

## 개선율
`개선율(%) = (베이스라인 오차 - LSTM_delta 오차) / 베이스라인 오차 × 100`

양수는 LSTM_delta가 좋음, 음수는 베이스라인이 좋음입니다. MAPE 자체도 % 단위이고, MAPE 개선율은 그 MAPE 오차에 대한 상대 변화율입니다.

| baseline | MAE_improvement_pct | RMSE_improvement_pct | MAPE_pct_improvement_pct |
| --- | --- | --- | --- |
| Naive | 0.53 | 0.02 | 0.53 |
| SMA_5 | 29.29 | 27.01 | 29.22 |
| EMA_03 | 22.82 | 21.05 | 22.74 |
| Linear_lag20 | 1.93 | -0.11 | 1.90 |

![베이스라인 비교](../artifacts/figures/baseline_comparison.png)

## 모델이 하는 일
- Naive: 어제 값이 내일도 유지된다고 예측합니다.
- SMA(5): 최근 5개 관측값을 평균합니다.
- EMA(0.3): 과거 평균보다 최근 값에 더 무게를 둡니다.
- 선형회귀: 최근 20개 지연값의 선형 조합을 Train에서 학습합니다.
- LSTM_level: 최근 20개 환율 수준을 읽어 다음 수준을 예측합니다.
- LSTM_delta: 최근 20개 변화량을 읽어 다음 변화량을 예측한 뒤 직전 값에 더합니다.

첫 모델 구현·측정이 LSTM 학습보다 앞섰다는 근거는 `artifacts/logs/events.jsonl`의 `baselines_measured_before_lstm` 이벤트입니다. 별도 `src/baselines.py` 모듈을 두어 베이스라인을 신경망 코드와 독립적으로 검증하고 동일 Test 날짜로 비교할 수 있게 했습니다.
