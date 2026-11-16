import pandas as pd
import os
from sqlalchemy import create_engine, text
from pathlib import Path

DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent.parent / "results" / "data"))
N_KORPUS = 100_000      # uji dulu 100 ribu baris; ganti None untuk seluruh korpus
engine = create_engine("mysql+pymysql://root:@localhost:3306/emotweetid?charset=utf8mb4")

def pick(df, names):
    for n in names:
        for c in df.columns:
            if str(c).strip().lower() == n:
                return c

# ---- 1. tweet_human (Human + label leksikon) ----
h = pd.read_csv(rf"{DIR}\EmoTweetID-Human.csv")
h = pd.DataFrame({
    "tweet": h[pick(h, ["tweet", "text"])].astype(str),
    "label_manusia": h[pick(h, ["label", "emotion"])].astype(str).str.strip().str.lower(),
}).dropna().drop_duplicates("tweet")

lx = pd.read_csv(rf"{DIR}\EmoTweetID-Lexicon.csv")
print("Kolom Lexicon:", list(lx.columns))
tc, lc = pick(lx, ["tweet", "text"]), pick(lx, ["label", "emotion", "emosi"])
if tc and lc:
    lx = pd.DataFrame({"tweet": lx[tc].astype(str),
                       "label_leksikon": lx[lc].astype(str).str.strip().str.lower()}).drop_duplicates("tweet")
    h = h.merge(lx, on="tweet", how="left")
else:
    print("PERINGATAN: kolom Lexicon tidak dikenali, label_leksikon dikosongkan")
    h["label_leksikon"] = None

with engine.begin() as c:
    c.execute(text("TRUNCATE TABLE tweet_human"))
h.to_sql("tweet_human", engine, if_exists="append", index=False, chunksize=1000, method="multi")
print("tweet_human:", len(h), "baris")

# ---- 2. tweet_korpus ----
with engine.begin() as c:
    c.execute(text("TRUNCATE TABLE tweet_korpus"))
total = 0
for ch in pd.read_csv(rf"{DIR}\EmoTweetID-Corpus.csv", chunksize=100_000):
    col = pick(ch, ["tweet", "text"])
    ch = ch.dropna(subset=[col])
    d = pd.DataFrame({"tweet": ch[col].astype(str)})
    d["panjang_kata"] = d["tweet"].str.split().str.len()
    d.to_sql("tweet_korpus", engine, if_exists="append", index=False, chunksize=2000, method="multi")
    total += len(d)
    print("tweet_korpus:", total, flush=True)
    if N_KORPUS and total >= N_KORPUS:
        break
print("SELESAI")