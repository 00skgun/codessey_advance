"""Export genuine Validation mistakes for visual review, before any improvement."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from .common import ARTIFACTS, DATA, event, setup
from .images import Images
from .prepare_data import CLASSES


def main():
    setup()
    source = ARTIFACTS / 'predictions' / 'linear_probe_Validation.csv'
    predictions = pd.read_csv(source)
    # Deterministic representative sample of errors; no Test data is inspected.
    errors = predictions.loc[~predictions.correct].sample(
        n=min(40, int((~predictions.correct).sum())), random_state=42).sort_values('sample_id')
    assert len(errors) >= 30, 'Need at least 30 actual mistakes; do not fabricate rows.'
    errors = errors.reset_index(drop=True)
    errors.insert(0, 'case_id', range(1, len(errors) + 1))
    errors['true_class'] = errors.label.map(dict(enumerate(CLASSES)))
    errors['predicted_class'] = errors.prediction.map(dict(enumerate(CLASSES)))
    errors['failure_tag'] = ''
    errors['visual_evidence'] = ''
    errors['suggested_action'] = ''
    errors['reviewer'] = ''
    errors['human_reviewed'] = False
    errors['human_reviewer'] = ''
    errors['human_notes'] = ''
    folder = ARTIFACTS / 'error_analysis'
    folder.mkdir(exist_ok=True)
    (folder / 'images').mkdir(exist_ok=True)
    errors['image_path'] = [f'images/{s}.png' for s in errors.sample_id]
    errors.to_csv(folder / 'review_candidates.csv', index=False, encoding='utf-8-sig')
    dataset = Images('Validation')
    lookup = {s: p for s, p in zip(dataset.rows.sample_id, dataset.pixels)}
    for row in errors.itertuples():
        Image.fromarray(lookup[row.sample_id]).save(folder / row.image_path)
    for page in range(2):
        selected = errors.iloc[page * 20:(page + 1) * 20]
        fig, axes = plt.subplots(4, 5, figsize=(15, 12))
        for ax, row in zip(axes.flat, selected.itertuples()):
            ax.imshow(lookup[row.sample_id], interpolation='nearest')
            ax.set_title(f'#{row.case_id} {row.true_class} -> {row.predicted_class}\n'
                         f'p={row.confidence:.2f} | index {row.source_index}', fontsize=10)
            ax.axis('off')
        fig.suptitle('Validation mistakes: original 32 x 32 pixels (enlarged)', fontsize=16)
        fig.tight_layout()
        fig.savefig(folder / f'review_sheet_{page + 1}.png', dpi=140)
        plt.close(fig)
    event('validation_mistakes_exported_for_review', count=len(errors), model='linear_probe')


if __name__ == '__main__':
    main()
