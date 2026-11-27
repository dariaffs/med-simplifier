import os
import sys
import random
import csv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ))
from pipeline import compute_metrics

ALIGN_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processing", "auto_align")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

for lang in ["en", "ru"]:
    rng = random.Random(SEED)
    rows = []

    lang_dir = os.path.join(ALIGN_DIR, lang, "aligned_data")
    for section in sorted(os.listdir(lang_dir)):
        section_dir = os.path.join(lang_dir, section)
        if not os.path.isdir(section_dir):
            continue
        for article in sorted(os.listdir(section_dir)):
            tsv_path = os.path.join(section_dir, article, "pattern1.tsv")
            if not os.path.exists(tsv_path):
                continue
            with open(tsv_path, "r", encoding="utf-8") as f:
                pairs = [line.strip().split("\t") for line in f if len(line.strip().split("\t")) == 2]
            if not pairs:
                continue

            source, target = rng.choice(pairs)

            try:
                src_metrics = compute_metrics(source, lang)
                tgt_metrics = compute_metrics(target, lang)
            except Exception as e:
                print(e)
                continue

            delta = {k: tgt_metrics[k] - src_metrics[k] for k in src_metrics if k in tgt_metrics}
            rows.append({"lang": lang, "article": article,
                         **{f"src_{k}": v for k, v in src_metrics.items()},
                         **{f"tgt_{k}": v for k, v in tgt_metrics.items()},
                         **{f"delta_{k}": v for k, v in delta.items()}})

    out_path = os.path.join(OUTPUT_DIR, f"deltas_{lang}.csv")
    if rows:
        fieldnames = list(rows[0].keys())
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{lang}: {len(rows)}")
