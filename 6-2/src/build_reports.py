"""Build charts and readable Korean reports from measured results only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .common import ARTIFACTS, DATA, ROOT, save_json, setup
from .images import NAMES

FIGURES = ARTIFACTS / 'figures'
DOCS = ROOT / 'docs'


def table(frame, precision=4):
    def cell(v):
        return f'{v:.{precision}f}' if isinstance(v, (float, np.floating)) else str(v)
    return '\n'.join(['| ' + ' | '.join(map(str, frame.columns)) + ' |',
                      '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
                     ['| ' + ' | '.join(cell(v) for v in row) + ' |'
                      for row in frame.itertuples(index=False, name=None)])


def save_figure(fig, name):
    fig.tight_layout(rect=(0, 0, 1, .96) if fig._suptitle else (0, 0, 1, 1))
    fig.savefig(FIGURES / name, dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    setup()
    DOCS.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False,
                         'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    image_metrics = pd.concat([pd.read_csv(ARTIFACTS / 'metrics' / f'{n}_metrics.csv') for n in NAMES])
    series_metrics = pd.concat([pd.read_csv(ARTIFACTS / 'metrics' / n) for n in
        ['baseline_metrics.csv', 'LSTM_level_metrics.csv', 'LSTM_delta_metrics.csv']])
    image_metrics.to_csv(ARTIFACTS / 'metrics' / 'image_comparison.csv', index=False)
    series_metrics.to_csv(ARTIFACTS / 'metrics' / 'timeseries_comparison.csv', index=False)
    errors = pd.read_csv(ARTIFACTS / 'error_analysis' / 'error_analysis.csv')
    human_count = int(errors.human_reviewed.sum())
    reviewers = ', '.join(sorted(errors.loc[errors.human_reviewed, 'human_reviewer'].dropna().astype(str).unique()))
    if human_count == len(errors):
        review_status = (f"AI가 실제 이미지를 보고 초안 태그를 작성했고, 제출자({reviewers})가 원본 이미지 "
                         f"**{human_count}건 / {len(errors)}건**을 모두 직접 확인했습니다. 검토 중 맞지 않는 태그는 수정했으며, "
                         "위 통계는 사람 검토를 마친 태그 기준입니다. 검토 기록은 [40건 분석표](../artifacts/error_analysis/error_analysis.csv)의 "
                         "`human_reviewed`·`human_reviewer` 열과 [검토 화면](../artifacts/error_analysis/review.html)에서 확인할 수 있습니다.")
    else:
        review_status = (f"AI가 실제 이미지를 시각적으로 확인해 초안 태그를 작성했습니다. CSV에 기록된 사람 직접 검토는 "
                         f"**{human_count}건 / {len(errors)}건**입니다. 기록이 없는 행은 `human_reviewed=False`이며 사람이 확인했다고 "
                         "표시하지 않았습니다. [40건 분석표](../artifacts/error_analysis/error_analysis.csv)와 "
                         "[검토 화면](../artifacts/error_analysis/review.html)을 확인한 뒤 검토자와 수정 의견을 남겨야 합니다.")
    stats = errors.failure_tag.value_counts().rename_axis('failure_tag').reset_index(name='count')
    stats['percentage'] = stats['count'] / len(errors) * 100
    stats.to_csv(ARTIFACTS / 'error_analysis' / 'tag_statistics.csv', index=False, encoding='utf-8-sig')
    updated = pd.read_csv(ARTIFACTS / 'predictions' / 'finetune_regularized_Validation.csv')
    followup = errors[['case_id', 'sample_id', 'failure_tag', 'true_class', 'predicted_class']].merge(
        updated[['sample_id', 'prediction', 'correct', 'confidence']], on='sample_id', validate='one_to_one')
    followup.to_csv(ARTIFACTS / 'error_analysis' / 'improvement_followup.csv', index=False, encoding='utf-8-sig')
    corrected = int(followup.correct.sum())
    image_test = image_metrics.query("split == 'Test'").set_index('model')
    series_test = series_metrics.query("split == 'Test'").set_index('model')
    improvements = []
    for baseline in ['Naive', 'SMA_5', 'EMA_03', 'Linear_lag20']:
        improvements.append({'baseline': baseline, **{metric + '_improvement_pct':
            (series_test.loc[baseline, metric] - series_test.loc['LSTM_delta', metric]) /
             series_test.loc[baseline, metric] * 100 for metric in ['MAE', 'RMSE', 'MAPE_pct']}})
    improvements = pd.DataFrame(improvements)
    improvements.to_csv(ARTIFACTS / 'metrics' / 'baseline_improvement.csv', index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, name in zip(axes.flat, NAMES):
        history = pd.read_csv(ARTIFACTS / 'metrics' / f'{name}_history.csv')
        meta = json.loads((ARTIFACTS / 'metrics' / f'{name}_metadata.json').read_text())
        for split in ['Train', 'Validation']:
            ax.plot(history.epoch, history[f'{split}_loss'], label=split)
        ax.axvline(meta['best_epoch'], color='gray', linestyle=':', label='선택 epoch')
        ax.set(title=name, xlabel='Epoch', ylabel='Cross entropy')
        ax.legend()
    save_figure(fig, 'image_loss_curves.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, name in zip(axes, ['LSTM_level', 'LSTM_delta']):
        history = pd.read_csv(ARTIFACTS / 'metrics' / f'{name}_history.csv')
        for split in ['Train', 'Validation']:
            ax.plot(history.epoch, history[f'{split}_loss'], label=split)
        ax.set(title=name, xlabel='Epoch', ylabel='표준화한 목표값의 MSE')
        ax.legend()
    save_figure(fig, 'timeseries_loss_curves.png')
    predictions = pd.read_csv(ARTIFACTS / 'predictions' / 'LSTM_delta.csv').query("split == 'Test'")
    naive = pd.read_csv(ARTIFACTS / 'predictions' / 'baselines.csv').query("split == 'Test' and model == 'Naive'")
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, last in zip(axes, [len(predictions), 60]):
        part = predictions.tail(last)
        dates = pd.to_datetime(part.date)
        ax.plot(dates, part.actual, label='실제', color='#2463b6', linewidth=1.8)
        ax.plot(dates, part.prediction, label='LSTM_delta 예측', color='#d8483e', linewidth=1.1)
        ax.plot(dates, naive.tail(last).prediction, label='Naive', color='#75838c', linestyle=':', alpha=.8)
        ax.set(ylabel='원 / 달러', title='Test 전체' if last == len(predictions) else 'Test 마지막 60개 관측일')
        ax.legend()
    save_figure(fig, 'prediction_vs_actual.png')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        series_test[metric].plot.bar(ax=ax, color=['#a5b8cc'] * 4 + ['#f2b880', '#d65b45'])
        ax.set(title=f'Test {metric} (낮을수록 좋음)', ylabel='원 / 달러', xlabel='')
        ax.tick_params(axis='x', rotation=30)
    save_figure(fig, 'baseline_comparison.png')
    fig, ax = plt.subplots(figsize=(9, 4))
    (image_test.accuracy * 100).plot.bar(ax=ax, color=['#afbac8', '#729ece', '#4774ac', '#e39458'])
    ax.set(ylabel='Test 정확도 (%)', ylim=(0, 100), xlabel='')
    ax.tick_params(axis='x', rotation=15)
    for i, accuracy in enumerate(image_test.accuracy):
        ax.text(i, accuracy * 100 + 1, f'{accuracy * 100:.1f}%', ha='center')
    save_figure(fig, 'transfer_comparison.png')
    grouped = errors.sort_values(['failure_tag', 'case_id'])
    fig, axes = plt.subplots(8, 5, figsize=(15, 24))
    for ax, row in zip(axes.flat, grouped.itertuples()):
        ax.imshow(Image.open(ARTIFACTS / 'error_analysis' / row.image_path), interpolation='nearest')
        ax.set_title(f'#{row.case_id} {row.failure_tag}\n{row.true_class} → {row.predicted_class} ({row.confidence:.2f})', fontsize=9)
        ax.axis('off')
    fig.suptitle('실제 Validation 오분류 40건: 태그별 정렬', fontsize=17)
    save_figure(fig, 'error_gallery.png')
    best_image = image_metrics.query("split == 'Validation'").sort_values('loss').iloc[0]['model']
    image_pp = (image_test.loc['finetune_regularized', 'accuracy'] - image_test.loc['finetune', 'accuracy']) * 100
    transfer_pp = (image_test.loc['linear_probe', 'accuracy'] - image_test.loc['scratch', 'accuracy']) * 100
    lstm_improvement = (1 - series_test.loc['LSTM_delta', 'MAE'] / series_test.loc['LSTM_level', 'MAE']) * 100
    naive_improvement = (1 - series_test.loc['LSTM_delta', 'MAE'] / series_test.loc['Naive', 'MAE']) * 100
    linear_rmse_improvement = (1 - series_test.loc['LSTM_delta', 'RMSE'] / series_test.loc['Linear_lag20', 'RMSE']) * 100
    top_tag = stats.iloc[0]
    gap_rows = []
    for name in NAMES:
        scores = image_metrics.set_index(['model', 'split'])
        tr, va = scores.loc[(name, 'Train')], scores.loc[(name, 'Validation')]
        gap_rows.append({'model': name, 'Train_loss': tr.loss, 'Validation_loss': va.loss,
                         'loss_gap': va.loss - tr.loss,
                         'accuracy_gap_pp': (tr.accuracy - va.accuracy) * 100})
    gap = pd.DataFrame(gap_rows)
    diagnosis_lines = []
    for name in NAMES:
        scores = image_metrics.set_index(['model', 'split'])
        tr, va = scores.loc[(name, 'Train')], scores.loc[(name, 'Validation')]
        if tr.accuracy < .6:
            interpretation = 'Train부터 충분히 맞히지 못해 높은 편향·학습 부족을 우선 의심합니다. Validation 격차도 별도로 확인합니다.'
        elif tr.accuracy - va.accuracy > .15:
            interpretation = 'Train과 Validation 정확도 격차가 15%p보다 커 높은 분산의 증거가 있습니다.'
        else:
            interpretation = '격차가 상대적으로 작지만 이것만으로 일반화 문제가 없다고 단정하지 않습니다.'
        diagnosis_lines.append(f'- **{name}**: Train {tr.accuracy * 100:.1f}%, Validation {va.accuracy * 100:.1f}%. {interpretation}')
    specific_diagnosis = '\n'.join(diagnosis_lines)
    diagnosis = f'''# 성능 진단 보고서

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
{table(image_metrics)}

Linear Probing은 Scratch 대비 Test 정확도 **{transfer_pp:+.2f}%p** 차이를 보였습니다. 개선 Fine-tuning은 초기 Fine-tuning 대비 **{image_pp:+.2f}%p** 차이입니다. %p는 정확도의 단순 차이이고 상대 개선율 %와 다릅니다. 최종 추천 모델은 Test가 아니라 Validation loss로 선택한 **{best_image}**입니다.

모델 선택 기준은 Validation cross entropy입니다. 정확도는 맞힌 비율만 보지만 cross entropy는 확신하며 틀린 예측에 더 큰 벌점을 주므로 순위가 다를 수 있습니다. 모델별 정확도는 표에서 함께 비교하며 Test를 본 뒤 선택 기준을 바꾸지 않았습니다.

![이미지 비교](../artifacts/figures/transfer_comparison.png)

## 4. 편향과 분산 진단
{table(gap)}

{specific_diagnosis}

위 15%p는 이 보고서에서 격차를 설명하기 위한 참고선일 뿐 보편적인 판정 기준은 아닙니다.

![이미지 Loss](../artifacts/figures/image_loss_curves.png)

표의 Train loss는 증강을 끄고 eval 모드에서 다시 측정한 값입니다. 따라서 Validation loss와 같은 조건으로 비교합니다. `optimization_loss`는 증강·Dropout이 적용된 학습 중 손실이며 진단용 Train loss와 구분합니다.

Train loss는 작은데 Validation loss와 정확도 차이가 크면 과적합, 즉 높은 분산의 증거입니다. Train과 Validation이 모두 나쁘고 차이가 작으면 높은 편향을 의심합니다. 단, 절대 loss에 공통 임계값이 있는 것은 아닙니다. 작은 데이터와 낮은 해상도 때문에 생기는 한계도 함께 봐야 합니다.

과적합을 줄이려고 이미지 증강, Dropout, weight decay, 낮은 backbone 학습률, Validation 최소 loss 체크포인트 복원을 적용했습니다. 여러 처치를 한 번에 바꿨으므로 특정 처치 하나의 효과라고 단정하지 않습니다. 개선이 없는 경우도 결과 그대로 남깁니다.

## 5. 오차 분석과 개선의 연결
Linear Probing이 실제로 틀린 Validation 이미지 중 seed=42로 40개를 추출했습니다. Test를 보고 증강 방식을 고르지 않았습니다. 가장 많은 관찰 태그는 **{top_tag.failure_tag} {int(top_tag['count'])}건 ({top_tag.percentage:.1f}%)**입니다.

따라서 이 표본에서는 빈도가 가장 높은 **{top_tag.failure_tag}**를 우선 개선 대상으로 삼았습니다. 예측 확률이 0.9 이상인데 틀린 사례도 **{int((errors.confidence >= .9).sum())}건** 있으므로 예측 확률을 곧바로 신뢰할 수 있는 확률로 해석하지 않습니다.

{table(stats, 1)}

이미지의 작은 동물·복잡한 배경·낮은 해상도·비슷한 동물 형태를 보고 약한 crop, 밝기/대비 변형과 정규화를 적용했습니다. 32×32 원본을 224×224로 늘려도 잃어버린 세부 정보가 복원되지는 않습니다. 태그는 보이는 현상에 대한 가설이며 인과관계의 증명이나 라벨 오류 확정이 아닙니다. 무작위로 뽑은 40개 오분류 안의 비율이므로 전체 데이터의 원인 비율로 일반화할 수 없습니다.

**검토 상태:** {review_status}

개선 모델은 이 40건 중 **{corrected}건**을 정답으로 바꿨습니다. [사례별 개선 전후](../artifacts/error_analysis/improvement_followup.csv)를 제공합니다. 원래 틀린 사례만 모은 부분집합이므로 이 수치를 전체 정확도 개선으로 해석하지 않습니다. 전체 Validation/Test 비교표를 함께 확인해야 합니다.

## 6. 시계열 결과와 해석
{table(series_test.reset_index().drop(columns='split'))}

기본 LSTM에서 변화량 LSTM으로 바꾼 Test MAE 상대 개선율은 **{lstm_improvement:+.2f}%**입니다. 이는 초기 모델 대비 개선이지 모든 베이스라인보다 우수하다는 뜻은 아닙니다. [베이스라인별 개선율](baseline_comparison.md)에 음수 결과까지 모두 기록했습니다.

Naive 대비 MAE 개선은 **{naive_improvement:+.2f}%**이고, 선형회귀 대비 RMSE 개선은 **{linear_rmse_improvement:+.2f}%**입니다. Naive와의 작은 차이는 단일 구간·단일 seed의 측정값이므로 통계적으로 유의하거나 다른 시기에 유지된다고 주장하지 않습니다. MAE와 RMSE의 우승 모델이 다를 수 있습니다.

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
'''
    (DOCS / 'diagnosis.md').write_text(diagnosis, encoding='utf-8')
    (DOCS / 'baseline_comparison.md').write_text(f'''# 베이스라인 비교

모든 모델은 동일한 Test 날짜에서 다음 관측일의 환율을 예측했습니다. 실제 단위는 원/달러이며 낮을수록 좋은 오차 지표입니다.

{table(series_test.reset_index().drop(columns='split'))}

## 개선율
`개선율(%) = (베이스라인 오차 - LSTM_delta 오차) / 베이스라인 오차 × 100`

양수는 LSTM_delta가 좋음, 음수는 베이스라인이 좋음입니다. MAPE 자체도 % 단위이고, MAPE 개선율은 그 MAPE 오차에 대한 상대 변화율입니다.

{table(improvements, 2)}

![베이스라인 비교](../artifacts/figures/baseline_comparison.png)

## 모델이 하는 일
- Naive: 어제 값이 내일도 유지된다고 예측합니다.
- SMA(5): 최근 5개 관측값을 평균합니다.
- EMA(0.3): 과거 평균보다 최근 값에 더 무게를 둡니다.
- 선형회귀: 최근 20개 지연값의 선형 조합을 Train에서 학습합니다.
- LSTM_level: 최근 20개 환율 수준을 읽어 다음 수준을 예측합니다.
- LSTM_delta: 최근 20개 변화량을 읽어 다음 변화량을 예측한 뒤 직전 값에 더합니다.

첫 모델 구현·측정이 LSTM 학습보다 앞섰다는 근거는 `artifacts/logs/events.jsonl`의 `baselines_measured_before_lstm` 이벤트입니다. 별도 `src/baselines.py` 모듈을 두어 베이스라인을 신경망 코드와 독립적으로 검증하고 동일 Test 날짜로 비교할 수 있게 했습니다.
''', encoding='utf-8')
    save_json(ARTIFACTS / 'metrics' / 'summary.json', {
        'image_model_selected_by_validation': best_image,
        'linear_probe_vs_scratch_accuracy_pp': transfer_pp,
        'regularized_vs_initial_finetune_accuracy_pp': image_pp,
        'delta_vs_level_lstm_mae_improvement_pct': lstm_improvement,
        'review_cases': len(errors), 'human_confirmed_cases': int(errors.human_reviewed.sum())})
    print('Charts and reports generated.', flush=True)


if __name__ == '__main__':
    main()
