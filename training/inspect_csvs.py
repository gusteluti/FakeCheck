import os, glob, pandas as pd

def inspect_dir(root):
    for csv in glob.glob(os.path.join(root, "*.csv")):
        try:
            df = pd.read_csv(csv, nrows=3)
        except Exception as e:
            print(f"[ERR] {os.path.basename(csv)}: {e}")
            continue
        print(f"\n{os.path.basename(csv)}")
        print("cols:", list(df.columns))
        print(df.head(2).to_string(index=False))

if __name__ == "__main__":
    inspect_dir("data/raw/pheme")
    inspect_dir("data/raw/fakebr")
    inspect_dir("data/raw/CoAID")
