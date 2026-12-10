"""Muat ulang tabel tweet_human dengan data bersih 2.200 tweet (sama dengan data pemodelan).
Sumber: results/oof_predictions.csv (tweet, label, lexicon, pred). Jalankan dari folder proyek:
    python database/fix_human.py
lalu: python database/push_firebase.py"""
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parent.parent
engine = create_engine("mysql+pymysql://root:@localhost:3306/emotweetid?charset=utf8mb4")

o = pd.read_csv(ROOT / "results" / "oof_predictions.csv")
low = lambda s: s.astype(str).str.strip().str.lower()
df = pd.DataFrame({
    "tweet": o["tweet"].astype(str),
    "label_manusia": low(o["label"]),
    "label_leksikon": low(o["lexicon"]).where(o["lexicon"].notna()) if "lexicon" in o else None,
    "prediksi_oof": low(o["pred"]),
})
assert len(df) == 2200, f"Diharapkan 2.200 baris, ditemukan {len(df)}"

with engine.begin() as c:
    c.execute(text("TRUNCATE TABLE tweet_human"))
df.to_sql("tweet_human", engine, if_exists="append", index=False, chunksize=500, method="multi")
print("tweet_human dimuat ulang:", len(df), "baris")
print(df["label_manusia"].value_counts().to_string())