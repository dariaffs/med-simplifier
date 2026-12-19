import evaluate
from pathlib import Path
import json

sari = evaluate.load('sari')
# rouge = evaluate.load('rouge')
# bleu = evaluate.load('sacrebleu')
# bertscore = evaluate.load('bertscore')

outputs = Path("outputs")

for file in outputs.iterdir():
    if file.is_file():
        with file.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]

            sources = [row["source"] for row in rows]
            preds = [row["prediction"] for row in rows]
            refs = [[row["reference"]] for row in rows]

            sari_score = sari.compute(sources=sources, predictions=preds, references=[[ref] for ref in refs])
            print(f"{file} {sari_score}")


