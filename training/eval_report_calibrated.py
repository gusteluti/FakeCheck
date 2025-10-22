# training/eval_report_calibrated.py
import os, json, time, numpy as np, pandas as pd, torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SPLIT = os.getenv("SPLIT", "test")
MODEL_DIR = os.getenv("MODEL_DIR", "model")
CALIB_PATH = os.getenv("CALIB", "../api/model/calibration.json")
MAX_LEN = int(os.getenv("MAX_LEN", "128"))
BATCH = int(os.getenv("BATCH", "128"))

# carregar calib
with open(CALIB_PATH, "r", encoding="utf-8") as f:
    calib = json.load(f)
T = float(calib.get("temperature", 1.0))
THR_F = float(calib.get("threshold_false", 0.35))
THR_T = float(calib.get("threshold_true", 0.65))
print(f"[calib] T={T} | thr_false={THR_F} | thr_true={THR_T}")

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()

df = pd.read_csv(f"data/processed/{SPLIT}.csv")
texts = df["text"].astype(str).tolist()
y_true = (df["label"]=="provavel_verdadeira").astype(int).values  # 1=verdadeira, 0=falsa

probs_true = []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i+BATCH], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc = {k:v.to(device) for k,v in enc.items()}
        logits = model(**enc).logits / T
        p1 = torch.softmax(logits, dim=-1)[:,1].detach().cpu().numpy()
        probs_true.extend(p1.tolist())
dt = time.time()-t0
print(f"[info] tempo total: {dt:.1f}s (~{len(texts)/max(dt,1):.1f} textos/s)")

probs_true = np.array(probs_true)

# aplicar 3 estados: 0=falsa, 1=verdadeira, 2=duvidosa
y_pred_soft = np.full_like(y_true, fill_value=2)  # 2 = duvidosa
y_pred_soft[probs_true >= THR_T] = 1
y_pred_soft[probs_true <= THR_F] = 0

# Para métricas binárias, removemos "duvidosa" (ou conte como erro se preferir)
mask_bin = (y_pred_soft != 2)
print(f"[info] amostras para metrica binaria (sem duvidosa): {mask_bin.sum()} / {len(y_true)}")

from sklearn.metrics import classification_report, confusion_matrix
print("\n== Classification report (sem 'duvidosa') ==")
print(classification_report(y_true[mask_bin], y_pred_soft[mask_bin],
      target_names=["provavel_falsa","provavel_verdadeira"], digits=3))
print("Matriz de confusão (sem 'duvidosa'):")
print(confusion_matrix(y_true[mask_bin], y_pred_soft[mask_bin]))
print(f"\n[info] 'duvidosa' gerada em {(y_pred_soft==2).mean():.1%} dos casos")
