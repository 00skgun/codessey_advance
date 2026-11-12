"""Download original public data and lock a reproducible few-shot split."""
import hashlib
import json
from io import StringIO, BytesIO

import numpy as np
import pandas as pd
import requests
from PIL import Image
from torchvision.models import ResNet18_Weights

from .common import DATA, SEED, event, save_json, setup, sha256

CLASSES = ['bird', 'cat', 'deer', 'dog', 'horse']
ORIGINAL_LABELS = [2, 3, 4, 5, 7]
FRED_URL = ('https://fred.stlouisfed.org/graph/fredgraph.csv?'
            'id=DEXKOUS&cosd=2018-01-01&coed=2025-12-31')


def load_images(source):
    split = 'train' if source == 'official_train' else 'test'
    cache = DATA / 'cache' / f'cifar_{split}.npz'
    if not cache.exists():
        frame = pd.read_parquet(DATA / 'raw' / f'cifar_{split}.parquet')
        pixels = np.stack([np.asarray(Image.open(BytesIO(item['bytes'])).convert('RGB'))
                           for item in frame.img])
        np.savez(cache, pixels=pixels, labels=frame.label.to_numpy())
    with np.load(cache) as dataset:
        return dataset['pixels'], dataset['labels']


def prepare_images():
    metadata_path = DATA / 'raw' / 'hf_metadata.json'
    pinned_source = DATA / 'image_source.json'
    if not metadata_path.exists() and pinned_source.exists():
        save_json(metadata_path, {'sha': json.loads(pinned_source.read_text(encoding='utf-8'))['revision']})
    if not metadata_path.exists():
        response = requests.get('https://huggingface.co/api/datasets/uoft-cs/cifar10', timeout=60)
        response.raise_for_status()
        save_json(metadata_path, response.json())
    revision = json.loads(metadata_path.read_text(encoding='utf-8'))['sha']
    checksums = {}
    previous_source = json.loads(pinned_source.read_text(encoding='utf-8')) if pinned_source.exists() else None
    for split in ['train', 'test']:
        path = DATA / 'raw' / f'cifar_{split}.parquet'
        url = (f'https://huggingface.co/datasets/uoft-cs/cifar10/resolve/{revision}/'
               f'plain_text/{split}-00000-of-00001.parquet')
        if not path.exists():
            with requests.get(url, stream=True, timeout=90) as response:
                response.raise_for_status()
                with path.open('wb') as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
        checksums[split] = sha256(path)
        if previous_source and split in previous_source.get('sha256', {}):
            assert checksums[split] == previous_source['sha256'][split], f'Changed {split} snapshot'
    save_json(DATA / 'image_source.json', {'dataset': 'uoft-cs/cifar10',
        'revision': revision, 'sha256': checksums,
        'note': 'Original CIFAR-10 official Train/Test partitions in Parquet distribution.'})
    train = load_images('official_train')
    test = load_images('official_test')
    rng = np.random.default_rng(SEED)
    rows, seen_hashes = [], set()
    # Global pixel deduplication prevents exact duplicates crossing any split.
    for source, dataset, counts in [('official_train', train, [('Train', 40), ('Validation', 100)]),
                                    ('official_test', test, [('Test', 200)])]:
        pixels, labels = dataset
        for new_label, old_label in enumerate(ORIGINAL_LABELS):
            candidates = iter(rng.permutation(np.flatnonzero(labels == old_label)))
            for split, count in counts:
                for _ in range(count):
                    while True:
                        idx = int(next(candidates))
                        pixel_hash = hashlib.sha256(pixels[idx].tobytes()).hexdigest()
                        if pixel_hash not in seen_hashes:
                            seen_hashes.add(pixel_hash)
                            break
                    rows.append({'sample_id': f'{source}_{idx:05d}', 'source': source,
                                 'source_index': idx, 'split': split, 'label': new_label,
                                 'class_name': CLASSES[new_label], 'pixel_sha256': pixel_hash})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(DATA / 'image_manifest.csv', index=False)
    assert manifest.pixel_sha256.is_unique
    assert manifest.sample_id.is_unique
    ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
    event('image_data_ready', counts=manifest.groupby('split').size().to_dict())


def prepare_series():
    cleaned = DATA / 'exchange_rate.csv'
    provenance_path = DATA / 'provenance.json'
    if cleaned.exists() and provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
        assert sha256(cleaned) == provenance['series_clean_sha256'], 'Changed exchange-rate snapshot'
        if (DATA / 'image_manifest.csv').exists():
            provenance['image_manifest_sha256'] = sha256(DATA / 'image_manifest.csv')
            save_json(provenance_path, provenance)
        event('series_snapshot_reused', rows=provenance['observations'])
        return
    raw = DATA / 'raw' / 'DEXKOUS_2018_2025.csv'
    if not raw.exists():
        response = requests.get(FRED_URL, timeout=90)
        response.raise_for_status()
        raw.write_bytes(response.content)
    frame = pd.read_csv(StringIO(raw.read_text(encoding='utf-8')))
    frame.columns = ['date', 'value']
    frame['date'] = pd.to_datetime(frame.date)
    frame['value'] = pd.to_numeric(frame.value, errors='coerce')
    missing = int(frame.value.isna().sum())
    frame = frame.dropna().sort_values('date').reset_index(drop=True)
    frame = frame.loc[frame.date.between('2018-01-01', '2025-12-31')].reset_index(drop=True)
    assert frame.date.is_unique and frame.date.is_monotonic_increasing
    assert (frame.value > 0).all()
    assert (frame.date.max() - frame.date.min()).days >= 365 * 3
    frame.to_csv(DATA / 'exchange_rate.csv', index=False)
    save_json(DATA / 'provenance.json', {
        'image_source': 'https://www.cs.toronto.edu/~kriz/cifar.html',
        'image_manifest_sha256': sha256(DATA / 'image_manifest.csv') if (DATA / 'image_manifest.csv').exists() else None,
        'classes': CLASSES, 'seed': SEED, 'train_per_class': 40,
        'series_source': FRED_URL, 'series_id': 'DEXKOUS', 'unit': 'KRW per USD',
        'source_organization': 'Board of Governors of the Federal Reserve System (US), via FRED',
        'series_raw_sha256': sha256(raw), 'series_clean_sha256': sha256(DATA / 'exchange_rate.csv'),
        'missing_rows_removed': missing, 'imputation': 'none', 'observations': len(frame),
        'start': str(frame.date.min().date()), 'end': str(frame.date.max().date()),
        'note': 'Downloaded snapshot; revised historical data, not point-in-time vintage data.'})
    event('series_data_ready', rows=len(frame), missing_removed=missing)


if __name__ == '__main__':
    setup()
    prepare_images()
    prepare_series()
