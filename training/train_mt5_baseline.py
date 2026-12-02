import os
import json
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
import evaluate

MODEL_NAME = "google/mt5-base"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "final")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "mt5_baseline")
PREFIX = "simplify: "
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 256
BATCH_SIZE = 4
EPOCHS = 3
LR = 5e-5

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def load_split(split):
    en = load_jsonl(os.path.join(DATA_DIR, "final_en", f"{split}.jsonl"))
    ru = load_jsonl(os.path.join(DATA_DIR, "final_ru", f"{split}.jsonl"))
    return en + ru

train_data = load_split("train")
val_data = load_split("val")

print(f"train: {len(train_data)} pairs, val: {len(val_data)} pairs")

train_ds = Dataset.from_list(train_data)
val_ds = Dataset.from_list(val_data)
dataset = DatasetDict({"train": train_ds, "val": val_ds})

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess(examples):
    inputs = [PREFIX + s for s in examples["source"]]
    model_inputs = tokenizer(
        inputs, max_length=MAX_INPUT_LEN, truncation=True, padding=False
    )
    labels = tokenizer(
        examples["target"], max_length=MAX_TARGET_LEN, truncation=True, padding=False
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized = dataset.map(
    preprocess, batched=True, remove_columns=dataset["train"].column_names
)

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = np.where(preds < 0, tokenizer.pad_token_id, preds)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    decoded_preds = [p.strip() for p in decoded_preds]
    decoded_labels = [l.strip() for l in decoded_labels]
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels)
    return {k: round(v, 4) for k, v in result.items()}

args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=2,
    gradient_checkpointing=True,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    optim="adafactor",
    warmup_steps=200,
    fp16=False,
    bf16=True,
    logging_steps=50,
    eval_strategy="epoch",
    per_device_eval_batch_size=BATCH_SIZE,
    save_strategy="epoch",
    save_only_model=True,
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LEN,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["val"],
    processing_class=tokenizer,
    data_collator=collator,
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
