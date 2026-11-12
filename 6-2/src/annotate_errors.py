"""Join separately authored visual observations to actual mistake records."""
import pandas as pd

from .common import ARTIFACTS, event, setup


def main():
    setup()
    folder = ARTIFACTS / 'error_analysis'
    candidates = pd.read_csv(folder / 'review_candidates.csv')
    notes = pd.read_csv(folder / 'visual_notes.csv')
    assert len(notes) == 40 and notes.case_id.is_unique
    assert candidates[['case_id', 'source_index']].equals(notes[['case_id', 'source_index']]), \
        'Do not reuse notes for a different set of images. Review new mistakes first.'
    for column in ['failure_tag', 'visual_evidence', 'suggested_action']:
        candidates[column] = notes[column]
    candidates['reviewer'] = 'AI visual review (Codex); human confirmation pending'
    candidates['human_reviewed'] = False
    candidates.to_csv(folder / 'error_analysis.csv', index=False, encoding='utf-8-sig')
    event('ai_visual_review_completed', cases=len(candidates), human_confirmed=0)


if __name__ == '__main__':
    main()
