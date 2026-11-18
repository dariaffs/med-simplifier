import os
import json

FINAL_DIR = os.path.join(os.path.dirname(__file__), "..", "final")

# Per-language datasets to merge: output_dir -> [source dirs]
MERGE_CONFIG = {
    "final_en": [
        os.path.join(FINAL_DIR, "cochrane"),
        os.path.join(FINAL_DIR, "msd_en"),
    ],
    "final_ru": [
        os.path.join(FINAL_DIR, "msd_ru"),
    ],
}

for output_name, sources in MERGE_CONFIG.items():
    output_dir = os.path.join(FINAL_DIR, output_name)
    os.makedirs(output_dir, exist_ok=True)
    print(output_name)

    for split in ["train", "val", "test"]:
        combined = []
        for dataset_dir in sources:
            path = os.path.join(dataset_dir, f"{split}.jsonl")
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]
            combined.extend(records)

        with open(os.path.join(output_dir, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in combined:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{split}: {len(combined)} total")
    print()
