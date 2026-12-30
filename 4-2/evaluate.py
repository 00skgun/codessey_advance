"""정규화된 값의 다중집합으로 평가한다. 무응답도 오답으로 센다."""

from collections import Counter
from pathlib import Path
import csv
import json
from extract import extract
from sentiment import analyze, LEX, DOMAIN

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def data(stem):
    return [
        line.split("|")
        for line in (ROOT / "data" / f"{stem}.txt").read_text(encoding="utf8").splitlines()
    ]


def flatten(entities):
    return Counter(
        (kind, val["currency"] + str(val["amount"]) if kind == "money" else val)
        for kind, values in entities.items()
        for val in values
    )


def entities():
    cases = data("entities")
    counts = {k: Counter() for k in extract("")}
    failures = []
    for i, (kind, text, expected) in enumerate(cases, 1):
        gold = Counter() if expected == "-" else Counter([(kind, expected)])
        found = flatten(extract(text))
        for label, diff in [("tp", gold & found), ("fp", found - gold), ("fn", gold - found)]:
            for (name, _), n in diff.items():
                counts[name][label] += n
        if gold != found:
            failures.append([i, kind, text, expected, str(list(found))])
    with (OUT / "entity_errors.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["id", "type", "text", "expected", "found"], *failures])
    result = {}
    for kind, ct in counts.items():
        tp, fp, fn = ct["tp"], ct["fp"], ct["fn"]
        result[kind] = dict(
            tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn)
        )
        assert tp + fn >= 10
    print(failures)
    return result


def feelings():
    cases = data("sentiment")
    rows = [(i, g, t, analyze(t, False), analyze(t)) for i, (g, t) in enumerate(cases, 1)]
    result = {}
    for key, ix in [("baseline", 3), ("rules", 4)]:
        valid = sum(r[1] == r[ix]["label"] for r in rows)
        scores = {}
        for cls in ["긍정", "부정"]:
            tp = sum(r[1] == cls and r[ix]["label"] == cls for r in rows)
            fp = sum(r[1] != cls and r[ix]["label"] == cls for r in rows)
            fn = sum(r[1] == cls and r[ix]["label"] != cls for r in rows)
            scores[cls] = 2 * tp / max(1, 2 * tp + fp + fn)
        result[key] = dict(
            n=len(rows),
            correct=valid,
            accuracy=valid / len(rows),
            f1=scores,
            macro_f1=sum(scores.values()) / 2,
            neutral=sum(r[ix]["label"] == "중립" for r in rows),
        )
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "gold", "baseline", "rules", "score", "hits"])
        for i, g, t, b, a in rows:
            writer.writerow([i, t, g, b["label"], a["label"], a["score"], str(a["hits"])])
            if g != a["label"]:
                print(i, t, g, a["label"], a["score"])
    return result


if __name__ == "__main__":
    assert len(LEX) >= 200 and len(DOMAIN) >= 30
    assert analyze("좋지 않다")["score"] == -2
    assert analyze("안 좋지 않다")["score"] == 2
    assert analyze("좋지 않은 것은 아니다")["score"] == 2
    assert analyze("정말 맛있지 않았어요")["score"] == -3
    assert analyze("매우 좋다")["score"] == 3
    assert extract("2024년 1월 15일에 1억 2천만원, $100")["money"] == [
        dict(currency="KRW", amount=120000000),
        dict(currency="USD", amount=100),
    ]
    report = dict(words=len(LEX), domain=len(DOMAIN), entities=entities(), sentiment=feelings())
    log = json.dumps(report, ensure_ascii=False, indent=2)
    print(log)
    (OUT / "metrics.json").write_text(log, encoding="utf8")
