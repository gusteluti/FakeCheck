import os, time, numpy as np, pandas as pd, torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding

# ------- parâmetros rápidos -------
SPLIT = os.getenv("SPLIT", "test")             # "test" ou "val"
MAX_LEN = int(os.getenv("MAX_LEN", "128"))
BATCH = int(os.getenv("BATCH", "128"))         # aumente se couber na VRAM
THRESH = float(os.getenv("THRESH", "0.50"))    # limiar de "verdadeira"
MODEL_DIR = os.getenv("MODEL_DIR", "model")    # pasta salva após o treino

# ------- device / dtype -------
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
print(f"[info] device={device} | dtype={dtype} | split={SPLIT} | batch={BATCH}")

# ------- carregar modelo/tokenizer -------
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
collator = DataCollatorWithPadding(tokenizer=tok)

# ------- carregar dados -------
df = pd.read_csv(f"data/processed/{SPLIT}.csv")
y_true = (df["label"] == "provavel_verdadeira").astype(int).values
texts = df["text"].astype(str).tolist()
print(f"[info] exemplos: {len(texts)}")

# ------- inferência em lotes com barra de progresso -------
try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **k: x  # fallback sem barra

probs = []
t0 = time.time()
with torch.inference_mode():
    for i in tqdm(range(0, len(texts), BATCH), total=(len(texts)+BATCH-1)//BATCH, desc="Inferindo"):
        batch = texts[i:i+BATCH]
        enc = tok(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        if device == "cuda":
            with torch.autocast(device_type="cuda", dtype=dtype):
                logits = model(**enc).logits
        else:
            logits = model(**enc).logits
        p = torch.softmax(logits, dim=-1)[:, 1].detach().float().cpu().numpy()
        probs.extend(p.tolist())

dt = time.time() - t0
print(f"[info] tempo total: {dt:.1f}s  (~{len(texts)/max(dt,1):.1f} textos/seg)")

probs = np.array(probs)
y_pred = (probs >= THRESH).astype(int)

print("\n== Classification report ==")
print(classification_report(y_true, y_pred, target_names=["provavel_falsa","provavel_verdadeira"], digits=3))
print("Matriz de confusão:")
print(confusion_matrix(y_true, y_pred))
