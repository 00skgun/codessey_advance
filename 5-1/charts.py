"""A5-1의 시험 성능과 규제 경로 그림을 저장한다."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from data_gen import FEATURES, ROOT
from preprocess import ALPHAS

OUT = ROOT / "outputs"
LABELS = ["Age", "Income", "Spending", "Debt ratio", "Cards", "Past overdue"]
COLORS = ["#485e7b", "#007e72", "#94624e", "#cb541e", "#6458a8", "#13689d"]


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def coefficient_paths(results):
    """모든 후보를 학습 8,000행에 맞춘 후 표준화된 입력의 계수를 그린다."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for ax, (name, record) in zip(axes, results.items()):
        for feature, label, color in zip(FEATURES, LABELS, COLORS):
            ax.plot(
                ALPHAS,
                [s["coef"][feature] for s in record["path"]],
                marker="o",
                label=label,
                color=color,
                lw=1.8,
                ms=4,
            )
        ax.axhline(0, color="#c0cace", lw=0.8)
        ax.set(title=name, xlabel="Alpha (log scale)", xscale="log", xticks=ALPHAS)
        ax.set_xticklabels([str(a) for a in ALPHAS])
        ax.grid(alpha=0.16)
    axes[0].set_ylabel("Score change per one training SD")
    axes[0].legend(loc="center", bbox_to_anchor=(0.5, 0.68), fontsize=8, ncol=3)
    save(fig, "coefficients.png")


def classification(y, curves, metrics, importances):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, (name, values) in zip(axes, metrics.items()):
        disp = ConfusionMatrixDisplay(
            np.array(values["confusion"]), display_labels=["No", "Yes"]
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(name)
    save(fig, "confusion.png")
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    for color, (key, score) in zip(COLORS, curves.items()):
        RocCurveDisplay.from_predictions(y, score, name=key, ax=ax, color=color)
    ax.plot([0, 1], [0, 1], color="#8a9da5", ls="--")
    ax.set_title("Overdue prediction  /  held-out 2,000 rows")
    ax.grid(alpha=0.16)
    ax.legend(loc="lower right")
    save(fig, "roc.png")
    fig, ax = plt.subplots(figsize=(7.8, 3.6), layout="constrained")
    order = np.argsort(importances)
    bars = ax.barh(np.array(LABELS)[order], importances[order], color="#00776b")
    ax.bar_label(bars, fmt="%.3f", padding=5)
    ax.set(
        xlabel="Mean decrease in impurity",
        title="Random Forest  /  feature importance",
        xlim=(0, max(importances) * 1.18),
    )
    save(fig, "importance.png")
