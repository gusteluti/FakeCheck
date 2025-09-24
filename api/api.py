from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, re, os

LABELS = ["provavel_falsa","provavel_verdadeira"]
device = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()

class Item(BaseModel):
  text: str

def clean_min(t): return re.sub(r"\s+"," ", t or "").strip()

app = FastAPI(title="FakeCheck API")

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # para dev; em prod restrinja
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/public/classify")
def classify(item: Item):
  text = clean_min(item.text)
  if not text: return {"label":"duvidosa","score":0.0,"reasons":[]}
  with torch.no_grad():
    enc = tok(text, return_tensors="pt", truncation=True, max_length=256).to(device)
    logits = model(**enc).logits[0].softmax(-1).cpu().numpy()
  idx = int(logits.argmax()); score = float(logits[idx])
  label = LABELS[idx]
  if score < 0.60: label = "duvidosa"  # regra simples de incerteza
  return {"label": label, "score": score, "reasons": []}
