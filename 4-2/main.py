"""한 문장에서 정보와 감성 근거를 함께 출력한다."""

import argparse
import json
from extract import extract
from sentiment import analyze

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    text = parser.parse_args().text
    print(
        json.dumps(
            {"entities": extract(text), "sentiment": analyze(text)},
            ensure_ascii=False,
            indent=2,
        )
    )
