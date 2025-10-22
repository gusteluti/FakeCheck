import os, json, numpy as np, pandas as pd, torch
from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import precision_recall_curve

MODEL_DIR = os.getenv("MODEL_DIR", "model")
VAL_CSV   = os.getenv("VAL_CSV", "data/processed/val.csv")
OUT_PATH  = os.getenv("OUT_PATH", "../api/model/calibration.json")
TARGET_PREC_FALSE = float(os.getenv("PREC_FALSE", "0.80"))
TARGET_PREC_TRUE  = float(os.getenv("PREC_TRUE",  "0.97"))
MAX_LEN = int(os.getenv("MAX_LEN", "128"))
BATCH   = int(os.getenv("BATCH", "256"))

device = "cuda" if torch.cuda.is_available() else "cpu"

class TempScaler(torch.nn.Module):
    def __init__(self, init_T=1.0):
        super().__init__()
        self.T = torch.nn.Parameter(torch.ones(1) * init_T)

    def forward(self, logits):
        return logits / self.T

    def loss(self, logits, labels):
        scaled = self.forward(logits)
        probs = torch.softmax(scaled, dim=-1)[:, 1]  # prob da classe 1
        probs = probs.clamp(1e-7, 1 - 1e-7)
        y = labels.float()
        return torch.nn.functional.binary_cross_entropy(probs, y)

def batched_logits(model, tok, texts):
    all_logits = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            enc = tok(texts[i:i+BATCH], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            lg = model(**enc).logits.detach().cpu()
            all_logits.append(lg)
    return torch.cat(all_logits, dim=0)

def choose_threshold_for_precision(y_true, p_true, target_prec, positive_label=1):
    if positive_label == 0:
        scores = 1.0 - p_true  # prob da classe 0
    else:
        scores = p_true
    prec, rec, thr = precision_recall_curve((y_true == positive_label).astype(int), scores)
    best = None
    for pr, rc, t in zip(prec[1:], rec[1:], thr):
        if pr >= target_prec:
            f1 = 2 * pr * rc / (pr + rc + 1e-9)
            if best is None or f1 > best[0]:
                best = (f1, pr, rc, t)
    if best is None:
        idx = int(np.argmax(prec[1:]))
        return float(thr[idx]), float(prec[1:][idx]), float(rec[1:][idx])
    return float(best[3]), float(best[1]), float(best[2])

def main():
    print(f"[info] device={device}")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)

    df = pd.read_csv(VAL_CSV)
    texts = df["text"].astype(str).tolist()
    y_true = (df["label"] == "provavel_verdadeira").astype(int).values

    print("[info] fitting temperature...")
    logits_all = batched_logits(model, tok, texts)           # CPU
    scaler = TempScaler().to(device)
    y_t = torch.tensor(y_true, dtype=torch.long, device=device)

    opt = torch.optim.LBFGS([scaler.T], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = scaler.loss(logits_all.to(device), y_t)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(scaler.T.detach().cpu().item())
    print(f"[info] temperature={T:.3f}")

    with torch.no_grad():
        scaled = (logits_all.to(device) / scaler.T).softmax(dim=-1)[:, 1].cpu().numpy()

    thr_false, prec_f, rec_f = choose_threshold_for_precision(y_true, scaled, TARGET_PREC_FALSE, positive_label=0)
    thr_true,  prec_t, rec_t = choose_threshold_for_precision(y_true, scaled, TARGET_PREC_TRUE,  positive_label=1)

    if thr_false >= thr_true:
        mid = (thr_false + thr_true) / 2
        thr_false, thr_true = max(0.05, mid - 0.1), min(0.95, mid + 0.1)

    calib = {
        "temperature": round(T, 4),
        "threshold_false": round(thr_false, 4),
        "threshold_true":  round(thr_true, 4),
        "report": {
            "target_precision_false": TARGET_PREC_FALSE,
            "achieved_precision_false": round(prec_f, 3),
            "achieved_recall_false": round(rec_f, 3),
            "target_precision_true": TARGET_PREC_TRUE,
            "achieved_precision_true": round(prec_t, 3),
            "achieved_recall_true": round(rec_t, 3),
        }
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)
    print(f"[ok] saved {OUT_PATH}")
    print(json.dumps(calib, indent=2))

if __name__ == "__main__":
    main()
