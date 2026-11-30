"""Score the 100 hard-negative pairs with the same methods/thresholds as the main study, and compare with the random version
of the same 100 pairs (paired: same passage A). Run from pan_pipeline/."""
import sys, argparse
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold
from evaluate import CLASSES, fit_thresholds, to_idx, llm_majority, holm, cv_predict
import score_embeddings as se

OUT = Path("results/hard_negatives"); OUT.mkdir(parents=True, exist_ok=True)
hn = pd.read_csv("data/hard_negatives.csv"); orig = pd.read_csv("data/pairs.csv")
emb = pd.read_csv("results/embedding_scores.csv"); y = to_idx(emb.label)
a, b = hn.text_a.tolist(), hn.text_b.tolist()
args = argparse.Namespace(w2v_name="word2vec-google-news-300", sbert_name="all-MiniLM-L6-v2", batch=32)

sc = pd.DataFrame({"pair_id": hn.pair_id})
v = TfidfVectorizer().fit(orig.text_a.tolist() + orig.text_b.tolist())  # same IDF as the main study (fit on the 300 pairs)
sc["tfidf"] = np.asarray(normalize(v.transform(a)).multiply(normalize(v.transform(b))).sum(1)).ravel()
for m in ("word2vec", "bert", "sbert"):
    sc[m] = se.METHODS[m](a, b, args); print(m, "done")
sc.to_csv(OUT / "hard_negative_scores.csv", index=False)

# classifier for each pair = the fold model whose test fold contained the ORIGINAL (random) version of that pair
idx = {p: i for i, p in enumerate(emb.pair_id)}
orig_i = np.array([idx[p] for p in hn.orig_pair_id])
res = {}
for m in ("tfidf", "word2vec", "bert", "sbert"):
    s = emb[m].values; pred_old = np.zeros(len(s), int); pred_new = np.full(len(hn), -1)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(s, y):
        t1, t2 = fit_thresholds(s[tr], y[tr])
        pred_old[te] = (s[te] >= t1).astype(int) + (s[te] >= t2).astype(int)
        for j, oi in enumerate(orig_i):
            if oi in set(te): pred_new[j] = int(sc[m][j] >= t1) + int(sc[m][j] >= t2)
    assert (pred_old == cv_predict(s, y, 5, 0)).all() and (pred_new >= 0).all()
    res[m] = (pred_old[orig_i], pred_new)

def gpt(path, ids):
    l = pd.read_csv(path); cols = [c for c in l.columns if c.startswith("llm_label_")]
    p = pd.Series(to_idx(l.apply(llm_majority, axis=1, cols=cols)), index=l.pair_id); return p.loc[ids].values
if Path("results/hard_negatives/gpt/llm_labels.csv").exists():
    res["GPT"] = (gpt("results/rerun_gpt/llm_labels.csv", hn.orig_pair_id), gpt("results/hard_negatives/gpt/llm_labels.csv", hn.pair_id))

rows, ps = [], []
for m, (po, pn) in res.items():
    co, cn = po == 0, pn == 0  # gold is 'unrelated' (index 0) for all 100 pairs
    b_, c_ = int((co & ~cn).sum()), int((~co & cn).sum())
    p = 1.0 if b_ + c_ == 0 else binomtest(b_, b_ + c_, .5).pvalue; ps.append(p)
    ci = binomtest(int(cn.sum()), 100).proportion_ci(method="wilson")
    rows.append(dict(method=m, random_correct=int(co.sum()), hard_correct=int(cn.sum()), hard_ci=f"{ci.low:.2f}-{ci.high:.2f}",
                     hard_pred_paraphrased=int((pn == 1).sum()), hard_pred_plagiarized=int((pn == 2).sum()), hard_invalid=int((pn == 3).sum()),
                     right_then_wrong=b_, wrong_then_right=c_, p_raw=p))
df = pd.DataFrame(rows); df["p_holm"] = holm(ps)
df.round(4).to_csv(OUT / "hard_negative_results.csv", index=False); print(df.round(4).to_string())
