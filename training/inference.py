import os
import json
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "mt5_baseline")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "final")
PREFIX = "simplify: "
N = 10

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
model.encoder.embed_tokens.weight = model.shared.weight
model.decoder.embed_tokens.weight = model.shared.weight
model.eval()

def load_jsonl(path, n):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for _, line in zip(range(n), f)]

for lang in ["en", "ru"]:
    path = os.path.join(DATA_DIR, f"final_{lang}", "test.jsonl")
    samples = load_jsonl(path, N)
    print(lang.upper()})
    for i, row in enumerate(samples):
        inputs = tokenizer(PREFIX + row["source"], return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
            decoder_start_token_id=tokenizer.pad_token_id,
        )
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\n[{i+1}]")
        print(f"SRC: {row['source']}")
        print(f"REF: {row['target']}")
        print(f"OUT: {result}")
