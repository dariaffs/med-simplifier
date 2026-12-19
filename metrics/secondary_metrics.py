import evaluate
import stanza
from pathlib import Path
import json
from statistics import mean


def tokenize_rouge_ru(text: str) -> list[str]:
    doc = russian_tokenizer(text)
    return [
        token.text.lower()
        for sentence in doc.sentences
        for token in sentence.tokens
        if any(char.isalnum() for char in token.text)
    ]


sari = evaluate.load('sari')
rouge = evaluate.load('rouge')
bleu = evaluate.load('sacrebleu')
bertscore = evaluate.load('bertscore')

outputs = Path("outputs")
russian_tokenizer = None

for file in outputs.iterdir():
    if file.is_file():
        lang = str(file)[-8:-6]
        with file.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]

            sources = [row["source"] for row in rows]
            preds = [row["prediction"] for row in rows]
            refs = [row["reference"] for row in rows]
            refs_nested = [[row["reference"]] for row in rows]

            print(str(file).upper())

            bertscore_score = bertscore.compute(
                predictions=preds,
                references=refs,
                lang=lang,
                device="mps"
            )
            print(f"BERTScore F1 {mean(bertscore_score['f1'])}")

            sari_score = sari.compute(
                sources=sources, 
                predictions=preds, 
                references=refs_nested
            )
            print(f"SARI {sari_score['sari']}")

            if lang == "ru" and russian_tokenizer is None:
                russian_tokenizer = stanza.Pipeline("ru", processors="tokenize", download_method=None)

            rougeL_score = rouge.compute(
                predictions=preds,
                references=refs_nested,
                rouge_types=['rougeL'],
                tokenizer=tokenize_rouge_ru if lang == "ru" else None,
            )
            print(f"ROUGE_L {rougeL_score['rougeL']}")

            bleu_score = bleu.compute(
                predictions=preds,
                references=refs_nested
            )
            print(f"BLEU {bleu_score['score']}")

            print()
