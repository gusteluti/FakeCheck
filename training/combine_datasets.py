import os, re, glob, argparse, pandas as pd

NEG = "provavel_falsa"
POS = "provavel_verdadeira"

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())

# ---------- PHEME (pre-processed.csv) ----------
def load_pheme_pre(dir_path: str) -> pd.DataFrame:
    csv = os.path.join(dir_path, "pre-processed.csv")
    if not os.path.exists(csv):
        print(f"[PHEME] não encontrei {csv} (ok p/ seguir).")
        return pd.DataFrame(columns=["text","label","source","lang"])
    df = pd.read_csv(csv)
    # colunas detectadas por você: ['text','is_rumor','user.handle','topic']
    if not {"text","is_rumor"}.issubset(df.columns):
        print(f"[PHEME] colunas inesperadas em {csv}: {list(df.columns)}")
        return pd.DataFrame(columns=["text","label","source","lang"])
    text = df["text"].astype(str).map(norm)
    label = df["is_rumor"].apply(lambda v: NEG if str(v).strip() in {"1","true","t"} else POS)
    out = pd.DataFrame({"text": text, "label": label})
    out = out[out["text"].str.len() >= 12].drop_duplicates(subset=["text","label"])
    out["source"] = "pheme"; out["lang"] = "en"
    print(f"[PHEME] linhas: {len(out)}")
    return out

# ---------- Fake.Br (pre-processed.csv) ----------
def load_fakebr_pre(dir_path: str) -> pd.DataFrame:
    csv = os.path.join(dir_path, "pre-processed.csv")
    if not os.path.exists(csv):
        print(f"[FakeBr] não encontrei {csv} (ok p/ seguir).")
        return pd.DataFrame(columns=["text","label","source","lang"])
    df = pd.read_csv(csv)
    # colunas que você mostrou: ['index','label','preprocessed_news']
    if not {"preprocessed_news","label"}.issubset(df.columns):
        print(f"[FakeBr] colunas inesperadas em {csv}: {list(df.columns)}")
        return pd.DataFrame(columns=["text","label","source","lang"])
    text = df["preprocessed_news"].astype(str).map(norm)
    label = df["label"].astype(str).str.lower().map({"fake":NEG, "real":POS, "true":POS})
    out = pd.DataFrame({"text": text, "label": label}).dropna()
    out = out[out["text"].str.len() >= 12].drop_duplicates(subset=["text","label"])
    out["source"] = "fakebr"; out["lang"] = "pt"
    print(f"[FakeBr] linhas: {len(out)}")
    return out

# ---------- CoAID (News/Claim CSVs) ----------
def load_coaid(dir_path: str) -> pd.DataFrame:
    frames = []

    def add_part(fp: str, text_series: pd.Series, lab: str):
        part = pd.DataFrame({"text": text_series.map(norm), "label": lab})
        part = part[part["text"].str.len() >= 12].drop_duplicates(subset=["text","label"])
        if len(part):
            part["source"] = "coaid"; part["lang"] = "en"; frames.append(part)
            print(f"[CoAID] OK: {os.path.basename(fp)} -> {len(part)}")

    for fp in glob.glob(os.path.join(dir_path, "*.csv")):
        name = os.path.basename(fp).lower()

        # ignorar arquivos de IDs (tweets/replies)
        if "tweets" in name or "replies" in name:
            continue

        try:
            df = pd.read_csv(fp)
        except Exception as e:
            print(f"[CoAID] erro lendo {fp}: {e}")
            continue

        if "newsfakecovid-19.csv" in name:
            # texto preferencial: title + content ; fallback: title
            if "content" in df.columns and "title" in df.columns:
                text = (df["title"].fillna("") + " " + df["content"].fillna("")).astype(str)
            elif "title" in df.columns:
                text = df["title"].astype(str)
            else:
                print(f"[CoAID] ignorado (sem coluna de texto): {name}")
                continue
            add_part(fp, text, NEG)

        elif "newsrealcovid-19.csv" in name:
            if "content" in df.columns and "title" in df.columns:
                text = (df["title"].fillna("") + " " + df["content"].fillna("")).astype(str)
            elif "title" in df.columns:
                text = df["title"].astype(str)
            else:
                print(f"[CoAID] ignorado (sem coluna de texto): {name}")
                continue
            add_part(fp, text, POS)

        elif "claimrealcovid-19.csv" in name:
            if "title" in df.columns:
                add_part(fp, df["title"].astype(str), POS)
            else:
                print(f"[CoAID] ignorado (sem title): {name}")

        elif "claimfakecovid-19.csv" in name:
            if "title" in df.columns:
                add_part(fp, df["title"].astype(str), NEG)
            else:
                print(f"[CoAID] ignorado (sem title): {name}")

        else:
            # outros CSVs do CoAID (se houver)
            print(f"[CoAID] ignorado (não reconhecido): {name}")

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["text","label","source","lang"])
    print(f"[CoAID] total: {len(out)}")
    return out

# ---------- UNIFY ----------
def unify(pheme_dir: str, coaid_dir: str, fakebr_dir: str, out_csv: str):
    pheme  = load_pheme_pre(pheme_dir)
    fakebr = load_fakebr_pre(fakebr_dir)
    coaid  = load_coaid(coaid_dir)

    df = pd.concat([pheme, fakebr, coaid], ignore_index=True).dropna()
    if len(df):
        df["text"] = df["text"].astype(str).map(norm)
        df = df[(df["text"].str.len() >= 12) & (df["label"].isin({NEG, POS}))]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\nUnificado: {out_csv} | linhas: {len(df)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pheme",  default="data/raw/pheme")
    ap.add_argument("--coaid",  default="data/raw/CoAID")
    ap.add_argument("--fakebr", default="data/raw/fakebr")
    ap.add_argument("--out",    default="data/interim/unified.csv")
    args = ap.parse_args()

    print(f"[paths] pheme={args.pheme} | coaid={args.coaid} | fakebr={args.fakebr}")
    unify(args.pheme, args.coaid, args.fakebr, args.out)
