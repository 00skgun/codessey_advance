"""NumPy TF-IDF 검색과 분리된 80/20 분류 실험."""

import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parent
STOP = frozenset(
    "the is am are was were be been being a an to of in it its i me my you your we our he she they their them his her this that those these there for at on as by and or with from so if".split()
)


def tokenize(text):
    """부정어는 보존하고 영어 축약형의 n't를 분리한다."""
    text = (
        text.lower().replace("’", "'").replace("won't", "will not").replace("can't", "can not")
    )
    text = text.replace("n't", " not").replace("'s", " ")
    return [w for w in re.findall("[a-z]+", text) if len(w) > 1 and w not in STOP]


class Tfidf:
    def counts(self, docs):
        matrix = np.zeros((len(docs), len(self.vocab)))
        for i, doc in enumerate(docs):
            for w in tokenize(doc):
                if w in self.vocab:
                    matrix[i, self.vocab[w]] += 1
        return matrix

    def fit(self, docs):
        terms = sorted({w for doc in docs for w in tokenize(doc)})
        self.vocab = {w: i for i, w in enumerate(terms)}
        df = (self.counts(docs) > 0).sum(axis=0)
        self.idf = np.log((len(docs) + 1) / (df + 1)) + 1
        return self

    def transform(self, docs):
        matrix = self.counts(docs) * self.idf
        norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        return np.divide(matrix, norm, out=np.zeros_like(matrix), where=norm > 0)


def corpus():
    with (ROOT / "data/reviews.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return (
        np.array([r["id"] for r in rows]),
        np.array([r["text"] for r in rows]),
        np.array([int(r["label"]) for r in rows]),
    )


def search(query: str, topk: int = 5) -> list[tuple[float, str, str]]:
    """L2 정규화된 문서와 질의의 내적이 코사인 유사도다."""
    if topk < 1:
        raise ValueError("topk는 양의 정수입니다.")
    ids, docs, _ = corpus()
    vec = Tfidf().fit(docs)
    q = vec.transform([query])[0]
    if not q.any():
        return []
    scores = vec.transform(docs) @ q
    return [
        (float(scores[i]), str(ids[i]), str(docs[i][:135]))
        for i in np.argsort(-scores, kind="stable")[:topk]
    ]


def evaluate():
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        confusion_matrix,
        ConfusionMatrixDisplay,
    )

    ids, text, y = corpus()
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    train, test = train_test_split(
        np.arange(len(text)), test_size=0.2, stratify=y, random_state=42
    )
    vec = Tfidf().fit(text[train])
    X, T = vec.transform(text[train]), vec.transform(text[test])
    settings = dict(
        sublinear_tf=False,
        smooth_idf=True,
        norm="l2",
        lowercase=False,
        token_pattern=None,
        use_idf=True,
        binary=False,
    )
    ref = TfidfVectorizer(tokenizer=tokenize, vocabulary=vec.vocab, **settings).fit(text[train])
    gaps = [
        float(np.max(np.abs(m - ref.transform(text[idx]).toarray())))
        for m, idx in [(X, train), (T, test)]
    ]
    assert max(gaps) <= 1e-6 and len(text) >= 500
    model = LogisticRegression(random_state=42, max_iter=1000).fit(X, y[train])
    pred = model.predict(T)
    cm = confusion_matrix(y[test], pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"]).plot(
        cmap="Blues", colorbar=False
    )
    plt.title("Yelp reviews  /  held-out test")
    plt.savefig(out / "confusion.png", dpi=130, bbox_inches="tight")
    plt.close()
    metrics = dict(
        n=len(y),
        train=len(train),
        test=len(test),
        terms=len(vec.vocab),
        settings=settings,
        tokenizer="tokenize",
        max_error=gaps,
        accuracy=accuracy_score(y[test], pred),
        positive_f1=f1_score(y[test], pred),
        macro_f1=f1_score(y[test], pred, average="macro"),
        confusion=cm.tolist(),
        intercept=float(model.intercept_[0]),
    )
    log = json.dumps(metrics, indent=2)
    (out / "validation.json").write_text(log, encoding="utf8")
    print(log)
    with (out / "errors.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "truth", "pred", "text", "token_logit_terms", "unknown"])
        for j in np.flatnonzero(pred != y[test]):
            i = test[j]
            contrib = T[j] * model.coef_[0]
            words = set(tokenize(text[i]))
            impact = {
                w: round(float(contrib[vec.vocab[w]]), 3)
                for w in sorted(words & vec.vocab.keys())
            }
            writer.writerow(
                [ids[i], y[i], pred[j], text[i], impact, sorted(words - vec.vocab.keys())]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="good food service")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        evaluate()
    found = search(args.query, args.topk)
    if not found:
        print("검색 가능한 단어가 없습니다.")
    for score, key, snippet in found:
        print(f"{score:.5f}  {key}  {snippet}")
