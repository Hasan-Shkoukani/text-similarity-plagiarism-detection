"""Thresholds (CV) -> predictions -> P/R/F1/acc with bootstrap CIs -> McNemar + Holm. Everything computed from the CSVs."""
import argparse, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold

CLASSES = ["unrelated", "paraphrased", "plagiarized"]  # ordered by expected similarity


def to_idx(labels):
    m = {c: i for i, c in enumerate(CLASSES)}
    return np.array([m.get(x, 3) for x in labels])  # 3 = invalid/failed prediction, always wrong


def metrics(y, p):
    """Macro precision/recall/F1 over the 3 classes + accuracy. y in 0..2, p in 0..3."""
    cm = np.bincount(y * 4 + p, minlength=12).reshape(3, 4)
    tp = np.diag(cm[:, :3]).astype(float)
    prec = np.divide(tp, cm.sum(0)[:3], out=np.zeros(3), where=cm.sum(0)[:3] > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    return np.array([prec.mean(), rec.mean(), f1.mean(), tp.sum() / cm.sum()])


def fit_thresholds(s, y, grid=60):
    """Best (t1,t2) maximizing macro-F1 on training data; unrelated < t1 <= paraphrased < t2 <= plagiarized."""
    c = np.unique(np.quantile(s, np.linspace(0, 1, grid)))
    best = (-1, c[0], c[-1])
    for t1, t2 in itertools.combinations(c, 2):
        f = metrics(y, (s >= t1).astype(int) + (s >= t2).astype(int))[2]
        if f > best[0]:
            best = (f, t1, t2)
    return best[1:]


def cv_predict(s, y, folds, seed):
    """Out-of-fold predictions: thresholds are always fit on data the prediction does not come from."""
    pred = np.zeros(len(s), int)
    k = min(folds, np.bincount(y).min())
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(s, y):
        t1, t2 = fit_thresholds(s[tr], y[tr])
        pred[te] = (s[te] >= t1).astype(int) + (s[te] >= t2).astype(int)
    return pred


def llm_majority(row, cols):
    v = row[cols].value_counts()
    return v.index[0] if v.iloc[0] > len(cols) / 2 and v.index[0] in CLASSES else "NO_MAJORITY"


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m); out[o] = np.minimum(adj, 1); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default="results/embedding_scores.csv")
    ap.add_argument("--llm", nargs="*", default=["results/llm_labels.csv"], help="one or more LLM label files; each becomes a method named after its file")
    ap.add_argument("--human", default="results/human_labels.csv")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    emb = pd.read_csv(a.embeddings)
    y_all = to_idx(emb.label)
    preds = {}  # method -> pd.Series of predicted class index, indexed by pair_id
    for m in [c for c in emb.columns if c not in ("pair_id", "label")]:
        preds[m] = pd.Series(cv_predict(emb[m].values, y_all, a.folds, a.seed), index=emb.pair_id)
    for f in a.llm:
        if Path(f).exists():
            l = pd.read_csv(f); cols = [c for c in l.columns if c.startswith("llm_label_")]
            preds[f"LLM {Path(f).stem.replace('llm_labels', 'gpt').replace('claude_', 'claude-')}"] = pd.Series(
                to_idx(l.apply(llm_majority, axis=1, cols=cols)), index=l.pair_id)
    if Path(a.human).exists():
        h = pd.read_csv(a.human)
        preds["Human (majority)"] = pd.Series(to_idx(h.majority_human_label), index=h.pair_id)

    # all methods compared on the SAME pairs (McNemar needs paired outcomes)
    common = set(emb.pair_id)
    for p in preds.values():
        common &= set(p.index)
    common = sorted(common)
    gold = pd.Series(y_all, index=emb.pair_id).loc[common].values
    P = {m: p.loc[common].values for m, p in preds.items()}
    print(f"{len(common)} pairs common to all {len(P)} methods")

    rows = []
    for m, p in P.items():
        pt = metrics(gold, p)
        bs = np.array([metrics(gold[i], p[i]) for i in (rng.integers(0, len(gold), len(gold)) for _ in range(a.boot))])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(method=m, **{n: f"{pt[j]:.3f} [{lo[j]:.3f}, {hi[j]:.3f}]"
                                      for j, n in enumerate(["precision", "recall", "f1", "accuracy"])}))
    summ = pd.DataFrame(rows)

    pairs, ps = [], []
    for x, y in itertools.combinations(P, 2):
        cx, cy = P[x] == gold, P[y] == gold
        b, c = int((cx & ~cy).sum()), int((~cx & cy).sum())
        ps.append(1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue)  # exact McNemar
        pairs.append(dict(method_a=x, method_b=y, a_only_correct=b, b_only_correct=c))
    mc = pd.DataFrame(pairs)
    if len(mc):
        mc["p_raw"], mc["p_holm"] = ps, holm(ps)

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "summary_table.csv", index=False); mc.to_csv(out / "mcnemar_pairwise.csv", index=False)
    md = lambda d: "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] +
                             ["| " + " | ".join(map(str, r)) + " |" for r in d.round(4).values])
    print(f"\n**Macro-averaged metrics, 95% bootstrap CI (n={len(common)}, {a.boot} resamples)**\n\n" + md(summ))
    if len(mc):
        print("\n**Pairwise exact McNemar tests (Holm-adjusted)**\n\n" + md(mc))
