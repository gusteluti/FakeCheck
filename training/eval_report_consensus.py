import os, json, time, numpy as np, pandas as pd, torch, joblib
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# === Parâmetros via ambiente (fáceis de ajustar) ===
SPLIT      = os.getenv("SPLIT", "test")
MODEL_DIR  = os.getenv("MODEL_DIR", "model")
CALIB_PATH = os.getenv("CALIB", "../api/model/calibration.json")
MAX_LEN    = int(os.getenv("MAX_LEN", "128"))
BATCH      = int(os.getenv("BATCH", "128"))

# thresholds override (opcional): se não setar, usa do calibration.json
OVR_THR_FALSE = os.getenv("THR_FALSE")   # ex: "0.20"
OVR_THR_TRUE  = os.getenv("THR_TRUE")    # ex: "0.80"
CONF_MIN      = float(os.getenv("CONF_MIN", "0.80"))   # abstenção por confiança (max prob)
MIN_WORDS     = int(os.getenv("MIN_WORDS", "20"))      # abstenção por texto curto
CONSENSUS_VTRUE = os.getenv("CONSENSUS_VTRUE", "0") == "1"  # exigir consenso tb p/ "verdadeira"? (default: só p/ "falsa")

# === Carregamentos ===
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()

# calibração
with open(CALIB_PATH, "r", encoding="utf-8") as f:
    calib = json.load(f)
T = float(calib.get("temperature", 1.0))
thr_false = float(OVR_THR_FALSE) if OVR_THR_FALSE else float(calib.get("threshold_false", 0.35))
thr_true  = float(OVR_THR_TRUE)  if OVR_THR_TRUE  else float(calib.get("threshold_true",  0.65))

# baseline TF-IDF (se existir, usamos p/ consenso)
tfidf = None
try:
    tfidf = joblib.load(os.path.join("../api/model", "tfidf.joblib"))
except Exception:
    pass

# dados
df = pd.read_csv(f"data/processed/{SPLIT}.csv")
texts = df["text"].astype(str).tolist()
y_true = (df["label"] == "provavel_verdadeira").astype(int).values  # 1=verdadeira, 0=falsa

# inferência em lote (com temperature scaling)
probs_true = []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i+BATCH]
        enc = tok(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits / T
        p1 = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        probs_true.extend(p1.tolist())
dt = time.time() - t0
probs_true = np.array(probs_true)
print(f"[info] tempo total: {dt:.1f}s (~{len(texts)/max(dt,1):.1f} textos/s)")
print(f"[calib] T={T:.3f} | thr_false={thr_false:.3f} | thr_true={thr_true:.3f} | conf_min={CONF_MIN:.2f} | min_words={MIN_WORDS}")

# decisão com 3 estados + consenso
y_pred_soft = np.full_like(y_true, fill_value=2)  # 2 = duvidosa
reasons_cnt = {"short":0, "noltr":0, "lowconf":0, "consensus_veto_f":0, "consensus_veto_t":0}

if tfidf is not None:
    vec, clf = tfidf["vec"], tfidf["clf"]

for i, (txt, p_true) in enumerate(zip(texts, probs_true)):
    # abstenções por qualidade:
    if len(txt.split()) < MIN_WORDS:
        y_pred_soft[i] = 2; reasons_cnt["short"] += 1; continue
    if not any(ch.isalpha() for ch in txt):
        y_pred_soft[i] = 2; reasons_cnt["noltr"] += 1; continue

    p_false = 1.0 - p_true
    maxp = p_true if p_true >= p_false else p_false
    if maxp < CONF_MIN:
        y_pred_soft[i] = 2; reasons_cnt["lowconf"] += 1; continue

    # banda por thresholds
    if p_true >= thr_true:
        label = 1
    elif p_true <= thr_false:
        label = 0
    else:
        y_pred_soft[i] = 2
        continue

    # consenso TF-IDF (veto)
    if tfidf is not None:
        p_true_tfidf = float(clf.predict_proba(vec.transform([txt]))[0, 1])
        lab_tfidf = 1 if p_true_tfidf >= 0.5 else 0

        # veto para FALSA sempre
        if label == 0 and lab_tfidf != 0:
            y_pred_soft[i] = 2; reasons_cnt["consensus_veto_f"] += 1; continue

        # (opcional) veto também para VERDADEIRA
        if CONSENSUS_VTRUE and label == 1 and lab_tfidf != 1:
            y_pred_soft[i] = 2; reasons_cnt["consensus_veto_t"] += 1; continue

    y_pred_soft[i] = label

# métricas (binárias) desconsiderando "duvidosa"
mask_bin = (y_pred_soft != 2)
print(f"[info] amostras para métrica binária: {mask_bin.sum()} / {len(y_true)} (duvidosa={(y_pred_soft==2).mean():.1%})")

print("\n== Classification report (sem 'duvidosa') ==")
print(classification_report(y_true[mask_bin], y_pred_soft[mask_bin],
      target_names=["provavel_falsa","provavel_verdadeira"], digits=3))
print("Matriz de confusão (sem 'duvidosa'):")
print(confusion_matrix(y_true[mask_bin], y_pred_soft[mask_bin]))

print("\n== Motivos de 'duvidosa' ==")
for k,v in reasons_cnt.items():
    print(f"{k}: {v}")
