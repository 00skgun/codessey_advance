"""6개 입력만 표준화한 뒤 군집 수를 고르고 PCA에 투영한다."""

import json
from hashlib import sha256
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
from data_gen import FEATURES, ROOT, load, manifest

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    frame = load()[FEATURES]
    X = StandardScaler().fit_transform(frame)
    scores, partitions = [], {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X)
        partitions[k] = model.labels_
        scores.append((k, model.inertia_, silhouette_score(X, model.labels_)))
    scan = pd.DataFrame(scores, columns=["k", "inertia", "silhouette"])
    scan.to_csv(OUT / "k_scan.csv", index=False)
    k = int(scan.loc[scan.silhouette.idxmax(), "k"])
    groups = pd.Series(partitions[k], name="cluster")
    groups.to_csv(OUT / "assignments.csv", index_label="row")
    record = {
        "source": manifest()["files"]["finance_data.csv"],
        "assignments": sha256((OUT / "assignments.csv").read_bytes()).hexdigest(),
        "k": k,
        "features": FEATURES,
    }
    (OUT / "clustering.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    stats = frame.groupby(groups).mean()
    stats.insert(0, "n", groups.value_counts().sort_index())
    stats.to_csv(OUT / "profiles.csv")
    print(scan.to_string(index=False), stats.to_string(), sep="\n")
    pca = PCA(n_components=2, svd_solver="full")
    uv = pca.fit_transform(X)
    ratio = pca.explained_variance_ratio_
    np.savetxt(OUT / "explained_variance.txt", ratio)
    print("PCA:", ratio)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, col in zip(axes, ["inertia", "silhouette"]):
        ax.plot(scan.k, scan[col], "o-", color="#00766f")
        ax.axvline(k, ls="--", color="#ed6a42")
        ax.set(xlabel="K", ylabel=col, title="Elbow" if col == "inertia" else "Mean silhouette")
        ax.grid(alpha=0.18)
    fig.savefig(OUT / "selection.png", dpi=140)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for i in range(k):
        rows = groups.to_numpy() == i
        ax.scatter(*uv[rows].T, s=7, alpha=0.42, label=f"C{i}  n={rows.sum()}")
    ax.set(
        xlabel=f"PC1 ({ratio[0]:.2%})",
        ylabel=f"PC2 ({ratio[1]:.2%})",
        title=f"K-means in 6D   /   2D projection retains {sum(ratio):.2%}",
    )
    ax.legend(markerscale=2, ncol=2)
    fig.savefig(OUT / "pca.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
