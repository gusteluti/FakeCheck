import re, unicodedata, pandas as pd
from sklearn.model_selection import train_test_split

URL = re.compile(r"https?://\S+|www\.\S+")
MENT = re.compile(r"@\w+")
HASHTAG = re.compile(r"#(\w+)")
REPEAT = re.compile(r"(.)\1{2,}", flags=re.IGNORECASE)

def normalize(text:str) -> str:
    t = str(text).strip().lower()
    t = URL.sub(" ", t)
    t = MENT.sub(" ", t)
    t = HASHTAG.sub(r"\1", t)
    t = REPEAT.sub(r"\1\1", t)
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[^0-9a-zà-úâêîôûãõç\s!?.,;:]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def run(in_path="data/interim/unified.csv", out_dir="data/processed"):
    df = pd.read_csv(in_path)
    df["text"] = df["text"].astype(str).apply(normalize)
    df = df[df["text"].str.len() >= 12].drop_duplicates(subset=["text"])
    train, tmp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    val, test = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=42)
    for name, part in [("train",train),("val",val),("test",test)]:
        os.makedirs(out_dir, exist_ok=True)
        part[["text","label"]].to_csv(f"{out_dir}/{name}.csv", index=False)
    print("OK ->", out_dir)

if __name__ == "__main__":
    import os
    os.makedirs("data/processed", exist_ok=True)
    run()
