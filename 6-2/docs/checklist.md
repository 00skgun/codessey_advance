# 평가요소와 결과 위치

| 평가요소 | 구현 / 결과 | 상태 |
| --- | --- | --- |
| Linear Probing, 전체 Fine-tuning 정상 실행 및 비교 | `src/images.py`, `image_comparison.csv`, `diagnosis.md` | 실행 결과 제공 |
| 클래스당 50장 미만 Few-shot | `data/image_manifest.csv`, 클래스당 Train 40장 | 충족 |
| Scratch와 Transfer 비교 | Scratch ResNet18 및 사전학습 ResNet18 비교 | 실행 결과 제공 |
| 시계열 최소 2개 베이스라인 | Naive, SMA, EMA, lag 선형회귀 4개 | 실행 결과 제공 |
| MAE/RMSE/MAPE와 개선율 | `baseline_comparison.md`, `baseline_improvement.csv` | 음수 개선율 포함 |
| Train/Validation Loss와 편향·분산 진단 | `diagnosis.md`, 두 종류 loss 그래프 | 제공 |
| 실패 원인 태깅 30건 이상 | `error_analysis.csv`, 실제 오분류 40건 | AI 초안 후 제출자 직접 검토 40/40건 완료 |
| 필수 시각화 4종 | `artifacts/figures/`의 loss, prediction_vs_actual, baseline_comparison, error_gallery | 제공 |
| 데이터 분할·누수 방지 근거 | `leakage.md`, `tests/test_integrity.py` | 구현 및 검증 |
| 사전학습 입력 크기·정규화 설명 | `explain.md` 3번, `Images` | 제공 |
| 베이스라인 모듈 분리 이유 | `baselines.py`, `explain.md` 7번 | 제공 |
| Scaler fit이 Train에만 한정 | `train_model`, 모델 metadata, 검증 테스트 | 제공 |
| High Variance 해결책과 선택 이유 | `diagnosis.md`, `explain.md` 5번 | 결과와 함께 설명 |
| Few-shot에서 전이학습의 이점 | `explain.md` 2번과 실제 정확도 비교 | 제공 |
| Look-ahead Bias와 코드 방지책 | `leakage.md`, `explain.md` 9~10번 | 제공 |
| 치명적 실패 패턴과 개선 | 오차 태그 통계 및 증강·정규화 실험 | 관찰과 원인 가설 구분 |
| 베이스라인보다 좋거나 나쁜 이유 | `baseline_comparison.md`, `diagnosis.md` | 실제 데이터와 연결 |
| LSTM이 RNN보다 장기 학습에 유리한 이유 | `explain.md` 11번 | 제공 |
| 분할·스케일링·윈도우·피처별 누수 설명 | `leakage.md` 표 | 제공 |
| 모델 한계와 데이터 품질을 구분하는 방법 | `explain.md` 14번 | 제공 |
| GitHub Repository URL 제출 | [6-2 과제 저장소](https://github.com/00skgun/codessey_advance/tree/main/6-2) | 과제 제출 페이지에 URL 등록 필요 |
| 보너스 Random Search / Attention | 사용자 요청에 따라 제외 | 진행하지 않음 |

`artifacts/metrics/` 아래의 CSV가 원본 측정 결과입니다. 보고서의 PASS 보장을 위해 값을 꾸미지 않습니다. 사람이 실제 이미지를 확인해야 한다는 조건과 과제 제출 페이지의 URL 등록은 별도 단계로 표시했습니다.
