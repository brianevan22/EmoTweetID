"""Kirim ringkasan dari MySQL ke Firebase Realtime Database (NoSQL)."""
import json
import os
from pathlib import Path
import firebase_admin
import pandas as pd
from firebase_admin import credentials, db
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parent.parent
KEY = ROOT / "firebase_key.json"  # JANGAN di-commit ke GitHub
DB_URL = os.environ.get("FIREBASE_DB_URL", "https://emotweetid-default-rtdb.asia-southeast1.firebasedatabase.app")
SUM = json.load(open(ROOT / "results" / "corpus_summary.json", encoding="utf-8"))
engine = create_engine("mysql+pymysql://root:@localhost:3306/emotweetid?charset=utf8mb4")

def q(sql, **params):
    with engine.connect() as c:
        return pd.read_sql(text(sql), c, params=params)

def clean(d):
    """Buang nilai kosong dan ubah ke tipe Python biasa."""
    return {k: v for k, v in json.loads(json.dumps(d, default=float)).items() if v is not None}

def rows(df):
    return json.loads(df.to_json(orient="records", force_ascii=False))

tkey = lambda i: "outlier" if int(i) < 0 else f"t{int(i)}"

dist = q("SELECT emosi_prediksi AS emosi, COUNT(*) AS jumlah, AVG(keyakinan) AS rata_keyakinan FROM tweet_korpus GROUP BY emosi_prediksi")
hi = q("SELECT emosi_prediksi AS emosi, COUNT(*) AS jumlah FROM tweet_korpus WHERE keyakinan >= :t GROUP BY emosi_prediksi", t=SUM["threshold"])
hum = q("SELECT label_manusia AS emosi, COUNT(*) AS jumlah FROM tweet_human GROUP BY label_manusia")
top = q("SELECT topik_id, kata_kunci, jumlah FROM topik")
tem = q("SELECT topik_id, emosi, jumlah FROM topik_emosi")
met = q("SELECT * FROM metrik_model")
hip = q("SELECT kode, statistik, keputusan FROM hipotesis")
ex = q("SELECT emosi_prediksi AS emosi, tweet, keyakinan FROM tweet_korpus ORDER BY keyakinan DESC LIMIT 5000")
ex = ex.groupby("emosi").head(5)

payload = {
    "ringkasan": {
        "korpus_total": SUM["n_corpus_raw"],
        "setelah_dedup_dan_tanpa_human": SUM["n_after_remove_human"],
        "sampel_berlabel": SUM["n_labeled"],
        "sampel_di_database": int(q("SELECT COUNT(*) n FROM tweet_korpus")["n"][0]),
        "tweet_berlabel_manusia": int(q("SELECT COUNT(*) n FROM tweet_human")["n"][0]),
        "rata_keyakinan": SUM["mean_conf_overall"],
        "ambang_keyakinan": SUM["threshold"],
        "n_keyakinan_tinggi": SUM["n_high_conf"],
    },
    "distribusi_emosi": {r["emosi"]: clean({"jumlah": r["jumlah"], "rata_keyakinan": r["rata_keyakinan"]}) for r in rows(dist)},
    "distribusi_keyakinan_tinggi": {r["emosi"]: r["jumlah"] for r in rows(hi)},
    "distribusi_label_manusia": {r["emosi"]: r["jumlah"] for r in rows(hum)},
    "topik": {tkey(r["topik_id"]): clean(r) for r in rows(top)},
    "topik_emosi": {},
    "metrik": {r["model"]: clean({k: v for k, v in r.items() if k != "model"}) for r in rows(met)},
    "hipotesis": {r["kode"]: clean(r) for r in rows(hip)},
    "contoh_tweet": {},
}

for r in rows(tem):
    payload["topik_emosi"].setdefault(tkey(r["topik_id"]), {})[r["emosi"]] = r["jumlah"]
for r in rows(ex):
    payload["contoh_tweet"].setdefault(r["emosi"], []).append({"tweet": r["tweet"], "keyakinan": round(r["keyakinan"], 3)})
print("Payload: %.1f KB" % (len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) / 1024))
if not firebase_admin._apps:
    firebase_admin.initialize_app(credentials.Certificate(str(KEY)), {"databaseURL": DB_URL})
root = db.reference("/")
for k, v in payload.items():  # /log_prediksi tidak disentuh
    root.child(k).set(v)
    print("terkirim:", k)
print("SELESAI")