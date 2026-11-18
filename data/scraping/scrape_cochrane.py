# Downloads the Cochrane paired dataset from AshOlogn/Paragraph-level-Simplification-of-Medical-Texts
# and saves it as JSONL in the unified format: {"source": ..., "target": ..., "lang": "en", "corpus": "cochrane"}
#
# Original dataset: https://github.com/AshOlogn/Paragraph-level-Simplification-of-Medical-Texts
# Paper: Devaraj et al., NAACL 2021

import json
import os
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/AshOlogn/Paragraph-level-Simplification-of-Medical-Texts/main/data/data-1024"
SPLITS = ["train", "val", "test"]
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "final", "cochrane")


def download_split(split: str) -> list[dict]:
    source_url = f"{BASE_URL}/{split}.source"
    target_url = f"{BASE_URL}/{split}.target"

    print(f"  Downloading {split}.source ...")
    source_lines = urllib.request.urlopen(source_url).read().decode("utf-8").splitlines()
    print(f"  Downloading {split}.target ...")
    target_lines = urllib.request.urlopen(target_url).read().decode("utf-8").splitlines()

    pairs = []
    for source, target in zip(source_lines, target_lines):
        source = source.strip()
        target = target.strip()
        if source and target:
            pairs.append({"source": source, "target": target, "lang": "en", "corpus": "cochrane"})

    return pairs


os.makedirs(OUTPUT_DIR, exist_ok=True)

for split in SPLITS:
    print(f"[{split}]")
    pairs = download_split(split)
    out_path = os.path.join(OUTPUT_DIR, f"{split}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
