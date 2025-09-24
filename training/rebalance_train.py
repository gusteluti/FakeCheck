import pandas as pd
IN  = "data/processed/train.csv"
OUT = "data/processed/train_balanced.csv"
RATIO = 3  # até 3x mais 'verdadeira' do que 'falsa'

df = pd.read_csv(IN)
minor = df[df["label"]=="provavel_falsa"]
major = df[df["label"]=="provavel_verdadeira"]

max_major = min(len(major), RATIO*len(minor))
major_down = major.sample(n=max_major, random_state=42)
dfb = pd.concat([minor, major_down], ignore_index=True).sample(frac=1.0, random_state=42)
dfb.to_csv(OUT, index=False)
print("Balanced ->", OUT, "| counts:", dfb["label"].value_counts().to_dict())
