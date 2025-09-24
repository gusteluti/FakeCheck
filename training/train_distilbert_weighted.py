# training/train_distilbert_weighted.py
import os, numpy as np, pandas as pd, torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from sklearn.metrics import precision_recall_fscore_support

# Permite trocar os CSVs via variável de ambiente (A+B juntos => use train_balanced.csv)
TRAIN_PATH = os.getenv("TRAIN_CSV", "data/processed/train.csv")
VAL_PATH   = os.getenv("VAL_CSV",   "data/processed/val.csv")

MODEL_NAME = "distilbert-base-multilingual-cased"
label2id = {"provavel_falsa":0, "provavel_verdadeira":1}
id2label = {v:k for k,v in label2id.items()}

def load_df(path):
    df = pd.read_csv(path)
    df = df[df["label"].isin(label2id.keys())].copy()
    return df

train_df = load_df(TRAIN_PATH)
val_df   = load_df(VAL_PATH)

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
collator = DataCollatorWithPadding(tokenizer=tok)

def to_ds(df: pd.DataFrame):
    df = df[["text","label"]].copy()
    # ==== MAPEAR LABEL -> ID (0/1) ====
    df["labels"] = df["label"].map(label2id)
    df = df.dropna(subset=["labels"]).drop(columns=["label"])
    df["labels"] = df["labels"].astype(int)
    # cria Dataset e tokeniza
    ds = Dataset.from_pandas(df, preserve_index=False)
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=256), batched=True)

train_ds = to_ds(train_df)
val_ds   = to_ds(val_df)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label=id2label, label2id=label2id
)

# ====== A) pesos por classe (loss ponderada) com base no DataFrame original (strings) ======
counts = train_df["label"].value_counts()
n_falsa = float(counts.get("provavel_falsa", 1.0))
n_verd  = float(counts.get("provavel_verdadeira", 1.0))
total = n_falsa + n_verd
w_falsa = total/(2*n_falsa)
w_verd  = total/(2*n_verd)
class_weights = torch.tensor([w_falsa, w_verd], dtype=torch.float)

def metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p,r,f1,_ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"precision":p, "recall":r, "f1_macro":f1}

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

args = TrainingArguments(
    output_dir="out_weighted",
    overwrite_output_dir=True,
    evaluation_strategy="epoch",  # ignore o warning deprecação, nessa versão é isso mesmo
    save_strategy="epoch",
    logging_steps=50,
    load_best_model_at_end=True,
    learning_rate=5e-5,
    per_device_train_batch_size=16,   # se faltar RAM, use 8
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    seed=42,
)

trainer = WeightedTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tok,
    data_collator=collator,
    compute_metrics=metrics
)

trainer.train()
trainer.save_model("model")
tok.save_pretrained("model")
print("Modelo (weighted) salvo em training/model")
