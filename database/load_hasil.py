import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sqlalchemy import create_engine, inspect, text

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
engine = create_engine("mysql+pymysql://root:@localhost:3306/emotweetid?charset=utf8mb4")
CS = "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"


def run(sql):
    with engine.begin() as c:
        c.execute(text(sql))


def query(sql):
    with engine.connect() as c:
        return pd.read_sql(text(sql), c)


# ---- 0. simpan data mentah, siapkan tabel hasil pelabelan ----
if "korpus_mentah" not in inspect(engine).get_table_names():
    run("RENAME TABLE tweet_korpus TO korpus_mentah")
run("DROP TABLE IF EXISTS tweet_korpus")
run(f"""CREATE TABLE tweet_korpus (
  id INT AUTO_INCREMENT PRIMARY KEY, tweet TEXT NOT NULL,
  emosi_prediksi VARCHAR(20) NULL, keyakinan FLOAT NULL, topik_id INT NULL, panjang_kata SMALLINT NULL,
  INDEX idx_emosi (emosi_prediksi), INDEX idx_topik (topik_id)) {CS}""")

# ---- 1. tweet_korpus dari corpus_labeled.parquet (+ topik dari topic_map.csv) ----
d = pd.read_parquet(RES / "corpus_labeled.parquet").rename(columns={"label": "emosi_prediksi", "conf": "keyakinan"})
d["tweet"] = d["tweet"].astype(str)
d["panjang_kata"] = d["tweet"].str.split().str.len()
tm = (pd.read_csv(RES / "topic_map.csv", usecols=["tweet", "topic"])
        .assign(tweet=lambda x: x["tweet"].astype(str)).drop_duplicates("tweet")
        .rename(columns={"topic": "topik_id"}))
d = d.merge(tm, on="tweet", how="left")
d["topik_id"] = [None if pd.isna(x) else int(x) for x in d["topik_id"]]
d[["tweet", "emosi_prediksi", "keyakinan", "topik_id", "panjang_kata"]].to_sql(
    "tweet_korpus", engine, if_exists="append", index=False, chunksize=2000, method="multi")
print("tweet_korpus:", len(d), "baris | topik_id terisi:", int(d["topik_id"].notna().sum()))

# ---- 2. tweet_human.prediksi_oof dari oof_predictions.csv ----
o = pd.read_csv(RES / "oof_predictions.csv")
o["tweet"] = o["tweet"].astype(str)
h = query("SELECT id, tweet FROM tweet_human").merge(o.drop_duplicates("tweet")[["tweet", "pred"]], on="tweet")[["id", "pred"]]
h["pred"] = h["pred"].astype(str).str.lower()
run("DROP TABLE IF EXISTS stg_oof")
h.to_sql("stg_oof", engine, index=False, if_exists="replace")
run("UPDATE tweet_human t JOIN stg_oof s ON t.id = s.id SET t.prediksi_oof = s.pred")
run("DROP TABLE stg_oof")
print("tweet_human.prediksi_oof terisi:", len(h), "dari", int(query("SELECT COUNT(*) n FROM tweet_human")["n"][0]))
lab, lex, prd = o["label"].astype(str).str.lower(), o["lexicon"].astype(str).str.lower(), o["pred"].astype(str).str.lower()
print("Cek kappa -> model-manusia: %.3f | leksikon-manusia: %.3f" % (cohen_kappa_score(lab, prd), cohen_kappa_score(lab, lex)))

# ---- 3. topik dan topik_emosi dari topics.json ----
tj = json.load(open(RES / "topics.json", encoding="utf-8"))
run("DROP TABLE IF EXISTS topik_emosi")
run("DROP TABLE IF EXISTS topik")
run(f"CREATE TABLE topik (topik_id INT PRIMARY KEY, kata_kunci VARCHAR(255) NOT NULL, jumlah INT NULL) {CS}")
run(f"CREATE TABLE topik_emosi (topik_id INT, emosi VARCHAR(20), jumlah INT, PRIMARY KEY (topik_id, emosi)) {CS}")
pd.DataFrame([{"topik_id": t["topic"], "kata_kunci": (", ".join(map(str, t["words"][:10])) or "(outlier)")[:255],
               "jumlah": t["count"]} for t in tj]).to_sql("topik", engine, if_exists="append", index=False)
pd.DataFrame([{"topik_id": t["topic"], "emosi": e, "jumlah": n} for t in tj
              for e, n in t.get("by_emotion", {}).items()]).to_sql("topik_emosi", engine, if_exists="append", index=False)
print("topik:", len(tj), "baris")

# ---- 4. metrik_model dari metrics.json ----
mj = json.load(open(RES / "metrics.json", encoding="utf-8"))
run("DROP TABLE IF EXISTS metrik_model")
run(f"""CREATE TABLE metrik_model (model VARCHAR(50) PRIMARY KEY, akurasi DOUBLE, macro_precision DOUBLE,
  macro_recall DOUBLE, macro_f1 DOUBLE, weighted_f1 DOUBLE NULL) {CS}""")
pd.DataFrame([{"model": k, "akurasi": v.get("accuracy"), "macro_precision": v.get("macro_precision"),
               "macro_recall": v.get("macro_recall"), "macro_f1": v.get("macro_f1"), "weighted_f1": v.get("weighted_f1")}
              for k, v in mj["models"].items()]).to_sql("metrik_model", engine, if_exists="append", index=False)
print("metrik_model:", list(mj["models"]))

# ---- 5. hipotesis (H1 dan H2 disalin dari dashboard; H3 dari h3.json) ----
h3 = json.load(open(RES / "h3.json", encoding="utf-8"))
run("DELETE FROM hipotesis")
pd.DataFrame([
    {"kode": "H1", "statistik": "Macro-F1 IndoBERTweet 0.849 vs LogReg 0.851; McNemar p = 0.9378", "keputusan": "H0 tidak dapat ditolak"},
    {"kode": "H2", "statistik": "kappa model-manusia 0.816 vs kappa leksikon-manusia 0.607; selisih 0.209 (CI95% 0.185 s.d. 0.235)",
     "keputusan": "H0 ditolak, H1 didukung"},
    {"kode": "H3", "statistik": "chi2=%.1f; db=%d; p=%.3g; n=%d; Cramer's V=%.3f; outlier=%.1f%%; %d topik" % (
        h3["chi2"], h3["dof"], h3["p"], h3["n"], h3["cramers_v"], 100 * h3["outlier_share"], h3["n_topics"]),
     "keputusan": "H0 ditolak, H1 didukung (cek besar efek)"},
]).to_sql("hipotesis", engine, if_exists="append", index=False)
print("SELESAI")