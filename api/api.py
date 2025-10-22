import os, json, torch
import joblib  # << novo
# opcional: import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "model"
CALIB_PATH = os.path.join(MODEL_DIR, "calibration.json")

app = FastAPI()

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# calibração
temperature = 1.0
thr_false = 0.35
thr_true  = 0.65
if os.path.exists(CALIB_PATH):
    with open(CALIB_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    temperature = float(cfg.get("temperature", temperature))
    thr_false = float(cfg.get("threshold_false", thr_false))
    thr_true  = float(cfg.get("threshold_true",  thr_true))

# === carregar baseline TF-IDF (se existir) ===
tfidf = None
try:
    tfidf = joblib.load(os.path.join(MODEL_DIR, "tfidf.joblib"))  # gerado por train_tfidf_baseline.py
    # tfidf é um dict: {"vec": TfidfVectorizer, "clf": LogisticRegression}
except Exception:
    pass

class Inp(BaseModel):
    text: str

@app.post("/public/classify")
def classify(inp: Inp):
    text = (inp.text or "").strip()
    reasons = []

    # --- Filtros rápidos de qualidade ---
    if not text:
        return {"label": "duvidosa", "score": 0.0, "reasons": ["texto vazio"]}

    # texto muito curto tende a causar ruído
    if len(text.split()) < 20:
        return {"label": "duvidosa", "score": 0.0, "reasons": ["texto muito curto"]}

    # conteúdo sem letras (lixo/copypaste)
    if not any(ch.isalpha() for ch in text):
        return {"label": "duvidosa", "score": 0.0, "reasons": ["conteudo sem texto claro"]}

    # --- Inferência com temperature scaling ---
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits / temperature
        probs = torch.softmax(logits, dim=-1)
        p_true = float(probs[0, 1].detach().cpu())  # prob de "verdadeira"
    p_false = 1.0 - p_true
    maxp = max(p_true, p_false)

    # abstenção por baixa confiança global (opcional; ajuste 0.80~0.85)
    if maxp < 0.80:
        return {"label": "duvidosa", "score": round(maxp, 4), "reasons": ["baixa confianca do modelo"]}

    # --- Decisão por banda (com thresholds calibrados) ---
    if p_true >= thr_true:
        label_bert = "provavel_verdadeira"
        score = p_true
    elif p_true <= thr_false:
        label_bert = "provavel_falsa"
        score = p_false
    else:
        return {"label": "duvidosa", "score": 1.0 - abs((thr_true + thr_false)/2 - p_true) * 2, "reasons": ["zona de incerteza"]}

    # --- CONSENSO com baseline TF-IDF (veto p/ reduzir falsos alarmes) ---
    if tfidf is not None and label_bert != "duvidosa":
        vec, clf = tfidf["vec"], tfidf["clf"]
        p_true_tfidf = float(clf.predict_proba(vec.transform([text]))[0, 1])
        label_tfidf = "provavel_verdadeira" if p_true_tfidf >= 0.5 else "provavel_falsa"

        # Para aumentar precisão do "vermelho", só acusar FALSA se ambos concordarem
        if label_bert == "provavel_falsa" and label_tfidf != "provavel_falsa":
            return {
                "label": "duvidosa",
                "score": round(score, 4),
                "reasons": ["modelo_TFIDF_discordou", f"p_true_bert={p_true:.3f}", f"p_true_tfidf={p_true_tfidf:.3f}"]
            }

        # (Opcional) também exigir consenso para "verdadeira"
        # if label_bert == "provavel_verdadeira" and label_tfidf != "provavel_verdadeira":
        #     return {
        #         "label": "duvidosa",
        #         "score": round(score, 4),
        #         "reasons": ["modelo_TFIDF_discordou", f"p_true_bert={p_true:.3f}", f"p_true_tfidf={p_true_tfidf:.3f}"]
        #     }

        reasons.append(f"consenso_tfidf={label_tfidf}")

    return {
        "label": label_bert,
        "score": round(float(score), 4),
        "reasons": reasons
    }

