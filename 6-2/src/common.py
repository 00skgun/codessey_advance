import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
ARTIFACTS = ROOT / 'artifacts'
SEED = 42


def setup(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True, warn_only=True)
    for folder in ('metrics', 'predictions', 'figures', 'checkpoints', 'logs'):
        (ARTIFACTS / folder).mkdir(parents=True, exist_ok=True)
    (DATA / 'raw').mkdir(parents=True, exist_ok=True)
    (DATA / 'cache').mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(DATA / 'cache' / 'torch'))


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def event(name, **details):
    row = {'time_utc': datetime.now(timezone.utc).isoformat(), 'event': name, **details}
    with (ARTIFACTS / 'logs' / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(name, details, flush=True)
