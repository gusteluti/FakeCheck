import os, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TRAIN = "data/processed/train.csv"
VAL   = "data/processed/val.csv"
OUT   = "../api/model/tfidf.joblib"

df = pd.concat([pd.read_csv(TRAIN), pd.read_csv(VAL)], ignore_index=True)
X = df["text"].astype(str).values
y = (df["label"] == "provavel_verdadeira").astype(int).values  # 1=verdadeira, 0=falsa

vec = TfidfVectorizer(lowercase=True, strip_accents="unicode",
                      ngram_range=(1,2), max_features=150_000, min_df=2)
Xv = vec.fit_transform(X)

clf = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced", n_jobs=-1)
clf.fit(Xv, y)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
joblib.dump({"vec": vec, "clf": clf}, OUT)
print(f"[ok] saved {OUT}")
