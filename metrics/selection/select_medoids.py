import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "output")

for lang in ["en", "ru"]:
    corr = pd.read_csv(os.path.join(DATA_DIR, f"correlation_matrix_{lang}.csv"), index_col=0)
    clusters = pd.read_csv(os.path.join(DATA_DIR, f"clusters_{lang}.csv"))

    valid = corr.columns[corr.notna().all(axis=0)]
    corr = corr.loc[valid, valid]
    clusters = clusters[clusters["metric"].isin(valid)]

    dist = 1 - corr.abs()
    np.fill_diagonal(dist.values, 0)

    medoids = []
    print(lang.upper())

    for cid, group in clusters.groupby("cluster"):
        members = group["metric"].tolist()
        if len(members) == 1:
            medoid = members[0]
            print(f"\nC{cid} ({len(members)} metric): {medoid}")
        else:
            sub = dist.loc[members, members]
            avg_dist = sub.mean(axis=1).sort_values()
            medoid = avg_dist.index[0]
            print(f"\nC{cid} ({len(members)}):")
            for m, d in avg_dist.items():
                marker = " ← medoid" if m == medoid else ""
                print(f"  {m:<40} avg_dist={d:.4f}{marker}")
        medoids.append({"cluster": cid, "medoid": medoid})

    result = pd.DataFrame(medoids).sort_values("cluster")
    out_path = os.path.join(DATA_DIR, f"medoids_{lang}.csv")
    result.to_csv(out_path, index=False)
