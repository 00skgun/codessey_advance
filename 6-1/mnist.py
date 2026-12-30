"""MNIST gzip/IDX 원본을 검증하고 NumPy로 직접 읽는다."""

import gzip
import hashlib
from pathlib import Path
import struct
from urllib.request import urlopen
import numpy as np

ROOT = Path(__file__).resolve().parent / "data"
URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
DIGESTS = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def read_idx(name):
    ROOT.mkdir(exist_ok=True)
    path = ROOT / name
    raw = path.read_bytes() if path.exists() else urlopen(URL + name, timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"MNIST 파일 무결성 오류 {name}")
    if not path.exists():
        path.write_bytes(raw)
    buf = gzip.decompress(raw)
    magic, n = struct.unpack_from(">II", buf)
    if magic == 2051 and struct.unpack_from(">II", buf, 8) == (28, 28):
        return np.frombuffer(buf, np.uint8, offset=16).reshape(n, 784).astype("float32") / 255
    if magic == 2049:
        return np.frombuffer(buf, np.uint8, offset=8).reshape(n)
    raise ValueError("IDX 형식 오류")


def load(split):
    x = read_idx(split + "-images-idx3-ubyte.gz")
    y = read_idx(split + "-labels-idx1-ubyte.gz")
    assert len(x) == len(y) and y.max() < 10
    return x, y
