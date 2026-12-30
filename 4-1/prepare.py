"""공개 UCI Yelp 문장 중 익명 텍스트만 남기고 중복을 정리한다."""

import csv
import hashlib
from io import BytesIO
from pathlib import Path
import re
import sys
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
DIGEST = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
# 문장 중간 대문자 단어, 숫자, 연락처, 건강·가족 관련 서술을 보수적으로 제외한다.
RISK = re.compile(
    r"illness|sick|hospital|diabet|allerg|gluten|poison|diseas|surgery|pain|vomit|vegan|stomach|puke|medic|diet|wife|husband|daughter|children|kid|grand|mom|dad|died|death|doctor|suffer|flu |autis|brother|sister|pregnan|hair|server named|blood|health|nause|diarr|my son|weight|heart|migraine|lactose|https?|www\.|@|\d",
    re.I,
)


def prepare(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("UCI 원본이 변경되었습니다. 출처와 필터를 확인하세요.")
    lines = (
        ZipFile(BytesIO(raw))
        .read("sentiment labelled sentences/yelp_labelled.txt")
        .decode()
        .splitlines()
    )
    seen = set()
    out = Path(__file__).parent / "data/reviews.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text", "label"])
        for i, line in enumerate(lines, 1):
            text, label = line.split("\t")
            key = re.sub("[^a-z]", "", text.lower())
            if (
                RISK.search(text)
                or re.search("[A-Z][a-z]+", text[1:])
                or not key
                or key in seen
            ):
                continue
            seen.add(key)
            writer.writerow([f"Y{i:04}", text, label])
    print(len(seen))


if __name__ == "__main__":
    prepare(
        Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urlopen(URL, timeout=30).read()
    )
