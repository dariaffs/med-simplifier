import argparse
import os
import sys
import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from itertools import islice

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS_ROOT = os.path.join(os.path.dirname(__file__), "..", "models")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "final")

REGISTRY = {
    "mt5_baseline": {
        "path": os.path.join(MODELS_ROOT, "mt5_baseline"),
        "langs": ["en", "ru"],
        "prefix": "simplify: ",
        "fix_embeddings": True,
    },
    "medt5": {
        "path": os.path.join(MODELS_ROOT, "medt5_medical_ru"),
        "langs": ["ru"],
        "prefix": "",
        "fix_embeddings": False,
    },
    "scifive": {
        "path": os.path.join(MODELS_ROOT, "scifive_medical_en"),
        "langs": ["en"],
        "prefix": "",
        "fix_embeddings": False,
    },
    "rut5_simp_medical": {
        "path": os.path.join(MODELS_ROOT, "rut5_simp_medical_ru"),
        "langs": ["ru"],
        "prefix": "",
        "fix_embeddings": False,
    },
    "t5base_simp_medical": {
        "path": os.path.join(MODELS_ROOT, "t5base_simp_medical_en"),
        "langs": ["en"],
        "prefix": "Simplify: ",
        "fix_embeddings": False,
    },
}

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", choices=list(REGISTRY.keys()), default=list(REGISTRY.keys()))
parser.add_argument("--langs", nargs="+", choices=["en", "ru"], default=["en", "ru"])
parser.add_argument("--n", type=int, default=None)
parser.add_argument(
    "--device", choices=["auto", "cuda", "cpu"], default="auto",
    help="Device for generation (default: CUDA if available, otherwise CPU)",
)
args = parser.parse_args()

device = args.device
if device == "auto":
    device = "cuda" if torch.cuda.is_available() else "cpu"
elif device == "cuda" and not torch.cuda.is_available():
    parser.error()

def load_jsonl(path, n):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in islice(f, n) if line.strip()]

for name in args.models:
    cfg = REGISTRY[name]
    if not os.path.exists(cfg["path"]):
        continue


    tokenizer = AutoTokenizer.from_pretrained(cfg["path"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["path"]).to(device)

    if cfg["fix_embeddings"]:
        model.encoder.embed_tokens.weight = model.shared.weight
        model.decoder.embed_tokens.weight = model.shared.weight

    model.eval()

    generate_kwargs = dict(max_new_tokens=512, num_beams=4, no_repeat_ngram_size=3, early_stopping=True)
    if cfg["fix_embeddings"]:
        generate_kwargs["decoder_start_token_id"] = tokenizer.pad_token_id


    for lang in args.langs:
        if lang not in cfg["langs"]:
            continue
        generate_kwargs["max_new_tokens"] = 512 if lang == "en" else 256
        samples = load_jsonl(os.path.join(DATA_DIR, f"final_{lang}", "test.jsonl"), args.n)

        out_path = os.path.join(OUT_DIR, f"{name}_{lang}.jsonl")

        with open(out_path, "w", encoding="utf-8") as f:
            for i, row in enumerate(samples):
                inputs = tokenizer(
                    cfg["prefix"] + row["source"], return_tensors="pt", truncation=True, max_length=512,
                ).to(device)
                outputs = model.generate(**inputs, **generate_kwargs)
                result = tokenizer.decode(outputs[0], skip_special_tokens=True)

                record = {
                    "id": i,
                    "model": name,
                    "lang": lang,
                    "source": row["source"],
                    "reference": row["target"],
                    "prediction": result,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{name} {lang}: {i + 1}/{len(samples)}")
