import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
GRAPHS_DIR = os.path.join(os.path.dirname(__file__), "..", "graphs")

for lang in ["en", "ru"]:
    df = pd.read_csv(os.path.join(DATA_DIR, f"deltas_{lang}.csv"))
    clusters = pd.read_csv(os.path.join(DATA_DIR, f"clusters_{lang}.csv"))

    delta_cols = [c for c in df.columns if c.startswith("delta_")]
    deltas = df[delta_cols].rename(columns=lambda c: c[len("delta_"):])
    deltas = deltas.dropna(axis=1, how="any")
    deltas = deltas.loc[:, deltas.std() > 0]

    valid_metrics = [m for m in deltas.columns if m in clusters["metric"].values]
    deltas = deltas[valid_metrics]
    clusters = clusters[clusters["metric"].isin(valid_metrics)].set_index("metric")

    X_scaled = StandardScaler().fit_transform(deltas)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled.T)
    var1, var2 = pca.explained_variance_ratio_ * 100

    print(f"{lang}: PC1={var1:.1f}%, PC2={var2:.1f}%, total={var1+var2:.1f}%")

    n_clusters = clusters["cluster"].nunique()
    cmap = plt.get_cmap("tab20", n_clusters)
    cluster_ids = clusters.loc[valid_metrics, "cluster"].values

    fig, ax = plt.subplots(figsize=(14, 11))
    for i, (metric, (x, y)) in enumerate(zip(valid_metrics, coords)):
        cid = cluster_ids[i]
        color = cmap(cid - 1)
        ax.scatter(x, y, color=color, s=40, zorder=3)
        ax.annotate(metric, (x, y), fontsize=6.5, ha="left", va="bottom",
                    xytext=(3, 2), textcoords="offset points", color=color)

    for cid in sorted(set(cluster_ids)):
        metrics_in = [m for m, c in zip(valid_metrics, cluster_ids) if c == cid]
        ax.scatter([], [], color=cmap(cid - 1), label=f"C{cid} ({len(metrics_in)})", s=40)
    ax.legend(fontsize=7, ncol=2, loc="upper right", title="Cluster")

    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_xlabel(f"PC1 ({var1:.1f}% variance)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var2:.1f}% variance)", fontsize=11)
    ax.set_title(f"PCA biplot of metric deltas ({lang.upper()})", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"pca_biplot_{lang}.png"), dpi=150)
    plt.close()
