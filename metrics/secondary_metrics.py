import evaluate
from pathlib import Path
import json

sari = evaluate.load('sari')
rouge = evaluate.load('rouge')
bleu = evaluate.load('sacrebleu')
bertscore = evaluate.load('bertscore')

outputs = Path("outputs")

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

            sari_score = sari.compute(
                sources=sources, 
                predictions=preds, 
                references=refs_nested
            )
            print(f"SARI {sari_score['sari']}")

            rougeL_score = rouge.compute(
                predictions=preds,
                references=refs_nested,
                rouge_types=['rougeL']
            )
            print(f"ROUGE_L {rougeL_score['rougeL']}")

            bleu_score = bleu.compute(
                predictions=preds,
                references=refs_nested
            )
            print(f"BLEU {bleu_score['score']}")

            bertscore_score = bertscore.compute(
                predictions=preds,
                references=refs,
                lang=lang
            )
            print(f"BERT SCORE {bertscore_score['f1']}")

            print()
