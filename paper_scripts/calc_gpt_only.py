"""Merge the 3 GPT runs, then recompute every GPT-only table from files. Run from pan_pipeline/."""
import sys, itertools, json, subprocess
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import binomtest
from evaluate import CLASSES, cv_predict, llm_majority, to_idx, holm, metrics

R = "results/gpt/"
runs = [pd.read_csv(f"{R}r{k}/llm_labels.csv") for k in (1, 2, 3)]
m = runs[0][["pair_id", "label"]].copy()
for k, r in enumerate(runs, 1):
    assert list(r.pair_id) == list(m.pair_id)
    m[f"llm_label_{k}"] = r["llm_label_1"]
m.to_csv(R + "llm_labels.csv", index=False)
raw = [json.loads(l) for k in (1, 2, 3) for l in open(f"{R}r{k}/llm_raw.jsonl")]
fails = int((m[[f"llm_label_{k}" for k in (1, 2, 3)]] == "FAILED").sum().sum())
agree = int((m[["llm_label_1", "llm_label_2", "llm_label_3"]].nunique(axis=1) == 1).sum())
toks = [open(f"{R}r{k}.log").read().split("tokens used: ")[1].split("\n")[0] for k in (1, 2, 3)]
print("failed calls:", fails, "| unanimous pairs:", agree, "| tokens per run:", toks)
print("models:", [open(f"{R}r{k}.log").read().split("returned by API: ")[1].split("\n")[0] for k in (1, 2, 3)])

emb = pd.read_csv("results/embedding_scores.csv"); y = to_idx(emb.label)
P = {n: pd.Series(cv_predict(emb[n].values, y, 5, 0), index=emb.pair_id) for n in ["tfidf", "word2vec", "bert", "sbert"]}
cols = [c for c in m.columns if c.startswith("llm_label_")]
P["GPT"] = pd.Series(to_idx(m.apply(llm_majority, axis=1, cols=cols)), index=m.pair_id)
yy = pd.Series(y, index=emb.pair_id)

rows = []
for a, b in itertools.combinations(P, 2):
    ca, cb = (P[a] == yy).values, (P[b] == yy).values
    x, z = int((ca & ~cb).sum()), int((~ca & cb).sum())
    rows.append([a, b, x, z, 1.0 if x + z == 0 else binomtest(x, x + z, .5).pvalue])
d = pd.DataFrame(rows, columns=["method_a", "method_b", "a_only", "b_only", "p_raw"]); d["p_holm"] = holm(d.p_raw)
d.round(4).to_csv("results/gpt/mcnemar_n300_gptonly.csv", index=False)
print(f"\nMcNemar n=300: {(d.p_holm < .05).sum()} of {len(d)} significant"); print(d.round(4).to_string())

h = pd.read_csv("results/human_labels.csv"); H = pd.Series(to_idx(h.majority_human_label), index=h.pair_id)
g20 = yy.loc[H.index].values; rows = []
for n, p in P.items():
    pp = p.loc[H.index].values; ca, cb = (H.values == g20), (pp == g20)
    x, z = int((ca & ~cb).sum()), int((~ca & cb).sum())
    rows.append([n, x, z, 1.0 if x + z == 0 else binomtest(x, x + z, .5).pvalue])
hd = pd.DataFrame(rows, columns=["method", "human_only", "method_only", "p_raw"]); hd["p_holm"] = holm(hd.p_raw)
print("\nHuman majority vs each method (20 pairs):"); print(hd.round(4).to_string())
# 20-pair pairwise among methods + human
P20 = {n: p.loc[H.index].values for n, p in P.items()}; P20["Human"] = H.values
rows = []
for a, b in itertools.combinations(P20, 2):
    ca, cb = P20[a] == g20, P20[b] == g20
    x, z = int((ca & ~cb).sum()), int((~ca & cb).sum())
    rows.append([a, b, x, z, 1.0 if x + z == 0 else binomtest(x, x + z, .5).pvalue])
e = pd.DataFrame(rows, columns=["a", "b", "a_only", "b_only", "p_raw"]); e["p_holm"] = holm(e.p_raw)
print("\n20-pair pairwise, Holm over", len(e), "tests; min p_holm =", round(e.p_holm.min(), 4)); print(e[e.p_holm < 1].round(4).to_string())
