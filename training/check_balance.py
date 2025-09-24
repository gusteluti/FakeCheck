import pandas as pd
from pathlib import Path

base = Path("data/processed")
splits = ["train", "val", "test"]

for s in splits:
    fp = base / f"{s}.csv"
    if not fp.exists():
        print(f"[{s}] arquivo não encontrado: {fp}")
        continue
    df = pd.read_csv(fp)
    counts = df["label"].value_counts().sort_index()
    pct = (counts / counts.sum() * 100).round(1)
    avg_len = df["text"].str.split().str.len().mean().round(1)
    print(f"\n== {s.upper()} ==")
    print("quantidades:", counts.to_dict())
    print("percentual :", (pct.astype(str) + "%").to_dict())
    print("média de palavras por texto:", avg_len)
