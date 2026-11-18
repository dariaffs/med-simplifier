import os
import json
import random

ALIGN_DIR = os.path.join(os.path.dirname(__file__), "auto_align")
FINAL_DIR = os.path.join(os.path.dirname(__file__), "..", "final")
SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.8, 0.1

for lang in ["en", "ru"]:
    output_dir = os.path.join(FINAL_DIR, f"msd_{lang}")
    os.makedirs(output_dir, exist_ok=True)

    articles = sorted(
        os.path.join(ALIGN_DIR, lang, "aligned_data", sec, art)
        for sec in os.listdir(os.path.join(ALIGN_DIR, lang, "aligned_data"))
        for art in os.listdir(os.path.join(ALIGN_DIR, lang, "aligned_data", sec))
        if os.path.isdir(os.path.join(ALIGN_DIR, lang, "aligned_data", sec, art))
    )

    rng = random.Random(SEED)
    rng.shuffle(articles)
    n_train = int(len(articles) * TRAIN_RATIO)
    n_val = int(len(articles) * VAL_RATIO)
    split_map = [
        ("train", articles[:n_train]),
        ("val",   articles[n_train:n_train + n_val]),
        ("test",  articles[n_train + n_val:]),
    ]
    print(f"{lang}: {n_train} train / {n_val} val / {len(articles) - n_train - n_val}")

    for split_name, arts in split_map:
        records = []
        for article_dir in arts:
            path = os.path.join(article_dir, "pattern1.tsv")
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 2:
                        records.append({"source": parts[0], "target": parts[1], "lang": lang, "corpus": "msd"})

        with open(os.path.join(output_dir, f"{split_name}.jsonl"), "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {split_name}: {len(records)} pairs")
