import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "mt5_baseline")
PREFIX = "simplify: "

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
model.encoder.embed_tokens.weight = model.shared.weight
model.decoder.embed_tokens.weight = model.shared.weight
model.eval()

examples = [
    ("en", "Breath and body smell and nausea may occur; high doses may cause burning in the mouth, esophagus, and stomach."),
    ("ru", "Опиоиды - это эйфорианты, вызывающие седативный эффект."),
]

for lang, text in examples:
    inputs = tokenizer(PREFIX + text, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        num_beams=4,
        no_repeat_ngram_size=3,
        early_stopping=True,
        decoder_start_token_id=tokenizer.pad_token_id,
    )
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"[{lang}] INPUT:  {text}")
    print(f"[{lang}] OUTPUT: {result}")
    print()
