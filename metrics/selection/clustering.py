import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
GRAPHS_DIR = os.path.join(os.path.dirname(__file__), "..", "graphs")
MIN_K, MAX_K = 15, 30

for lang in ["en", "ru"]:
    corr = pd.read_csv(os.path.join(DATA_DIR, f"correlation_matrix_{lang}.csv"), index_col=0)

    valid = corr.columns[corr.notna().all(axis=0)]
    dropped = set(corr.columns) - set(valid)
    corr = corr.loc[valid, valid]

    dist = 1 - corr.abs()
    np.fill_diagonal(dist.values, 0)
    dist = np.clip(dist.values, 0, None)
    n = dist.shape[0]
    condensed = dist[np.triu_indices(n, k=1)]

    linkage_matrix = linkage(condensed, method="ward")

    gaps = np.diff(linkage_matrix[:, 2])
    i_low = max(0, n - MAX_K - 1)
    i_high = min(len(gaps) - 1, n - MIN_K - 1)
    i_max = i_low + int(np.argmax(gaps[i_low:i_high + 1]))
    n_clusters = n - i_max - 1
    print(f"{lang}: K={n_clusters} (gap={gaps[i_max]:.4f})")

    plt.figure(figsize=(22, 8))
    dendrogram(
        linkage_matrix,
        labels=corr.columns.tolist(),
        leaf_rotation=90,
        leaf_font_size=7,
        color_threshold=linkage_matrix[-(n_clusters - 1), 2],
    )
    plt.title(f"Hierarchical clustering of metrics ({lang.upper()}, K={n_clusters})", fontsize=14)
    plt.ylabel("Distance (1 − |ρ|)")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"dendrogram_{lang}.png"), dpi=150)
    plt.close()

    labels = fcluster(linkage_matrix, n_clusters, criterion="maxclust")
    clusters = pd.DataFrame({"metric": corr.columns, "cluster": labels})
    clusters = clusters.sort_values("cluster")
    clusters.to_csv(os.path.join(DATA_DIR, f"clusters_{lang}.csv"), index=False)

    for cid, group in clusters.groupby("cluster"):
        print(f"  C{cid}: {', '.join(group['metric'].tolist())}")
