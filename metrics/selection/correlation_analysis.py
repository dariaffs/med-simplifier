import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
GRAPHS_DIR = os.path.join(os.path.dirname(__file__), "..", "graphs")

os.makedirs(GRAPHS_DIR, exist_ok=True)

for lang in ["en", "ru"]:
    df = pd.read_csv(os.path.join(DATA_DIR, f"deltas_{lang}.csv"))

    delta_cols = [c for c in df.columns if c.startswith("delta_")]
    deltas = df[delta_cols].rename(columns=lambda c: c[len("delta_"):])
    deltas = deltas.dropna(axis=1, how="any")
    deltas = deltas.loc[:, deltas.std() > 0]
    print(f"{lang}: {deltas.shape[1]} metrics after filtering")

    corr = deltas.corr(method="spearman")

    plt.figure(figsize=(20, 18))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.3,
        annot=False,
        xticklabels=True,
        yticklabels=True,
    )
    plt.title(f"Spearman correlation of metric deltas ({lang.upper()})", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"correlation_heatmap_{lang}.png"), dpi=150)
    plt.close()
    print(f"{lang}: {corr.shape}")

    corr.to_csv(os.path.join(DATA_DIR, f"correlation_matrix_{lang}.csv"))
