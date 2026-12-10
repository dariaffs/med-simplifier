import json
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "athugodage/T5-RLS2000"

SAMPLES = [
    "Опиоиды - это эйфорианты, вызывающие седативный эффект.",
    "Отмену можно лечить замещением опиоидами длительного действия (например, метадоном) или бупренорфином (смешанный опиоидный агонист-антагонист).",
    "«Опиоид» – это термин для ряда природных веществ (первоначально получаемых из опийного мака) и их полусинтетических и синтетических аналогов, которые связываются со специфическими опиоидными рецепторами.",
]

PREFIXES = {
    "no prefix":    "",
    "summarize: ":  "summarize: ",
    "simplify: ":   "simplify: ",
}

GENERATE_KWARGS = dict(
    max_new_tokens=128,
    num_beams=4,
    no_repeat_ngram_size=3,
    early_stopping=True,
)

print(f"Loading {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.eval()
print("Done.\n")

for src in SAMPLES:
    print("=" * 70)
    print(f"SRC: {src}\n")
    for label, prefix in PREFIXES.items():
        inp = tokenizer(prefix + src, return_tensors="pt", truncation=True, max_length=512)
        out = model.generate(**inp, **GENERATE_KWARGS)
        result = tokenizer.decode(out[0], skip_special_tokens=True)
        print(f"[{label}]")
        print(f"  {result}")
    print()
