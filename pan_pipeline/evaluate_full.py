"""Full n=300 summary + per-class breakdown + hardware. READ-ONLY on existing results; writes only the two new CSVs.
Reuses evaluate.py's own functions so thresholds/CV/bootstrap/majority rules are identical."""
import argparse, platform
from pathlib import Path
import numpy as np, pandas as pd
from evaluate import CLASSES, cv_predict, llm_majority, metrics, to_idx


def md(d):
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in d.values])


def per_class(y, p):
    """One-vs-rest precision/recall/F1 per class. Invalid predictions (index 3) match no class."""
    out = []
    for c in range(3):
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        out.append((pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default="results/embedding_scores.csv")
    ap.add_argument("--gpt", default="results/llm_labels.csv")
    ap.add_argument("--claude", nargs="*", default=[f"results/claude_{m}.csv" for m in ("haiku", "sonnet", "opus", "fable")])
    ap.add_argument("--timing", default="results/embedding_timing.csv")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    emb = pd.read_csv(a.embeddings)
    y = to_idx(emb.label)
    preds = {m: pd.Series(cv_predict(emb[m].values, y, a.folds, a.seed), index=emb.pair_id)
             for m in emb.columns if m not in ("pair_id", "label")}
    for name, f in [("GPT (majority of 3 runs)", a.gpt)] + [(f"Claude {Path(f).stem[7:]}", f) for f in a.claude]:
        l = pd.read_csv(f); cols = [c for c in l.columns if c.startswith("llm_label_")]
        preds[name] = pd.Series(to_idx(l.apply(llm_majority, axis=1, cols=cols)), index=l.pair_id)  # FAILED -> invalid -> wrong

    ids = emb.pair_id
    assert all(set(p.index) == set(ids) for p in preds.values()), "methods must cover the same 300 pairs"
    P = {m: p.loc[ids].values for m, p in preds.items()}
    print(f"n = {len(ids)} pairs (class counts: {dict(zip(CLASSES, np.bincount(y).tolist()))}); no human row (humans rated a 20-pair subset)\n")

    rows = []
    for m, p in P.items():
        pt = metrics(y, p)
        bs = np.array([metrics(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(a.boot))])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(method=m, **{n: f"{pt[j]:.3f} [{lo[j]:.3f}, {hi[j]:.3f}]" for j, n in enumerate(["precision", "recall", "f1", "accuracy"])}))
    full = pd.DataFrame(rows)
    Path(a.outdir).mkdir(exist_ok=True)
    full.to_csv(Path(a.outdir) / "full_n300_table.csv", index=False)
    print(f"### Macro-averaged metrics, n={len(ids)}, 95% bootstrap CI ({a.boot} resamples)\n\n" + md(full))

    cat = pd.DataFrame([dict(method=m, **{"class": CLASSES[c], "precision": round(v[0], 3), "recall": round(v[1], 3), "f1": round(v[2], 3)})
                        for m, p in P.items() for c, v in enumerate(per_class(y, p))])
    cat.to_csv(Path(a.outdir) / "per_category_breakdown.csv", index=False)
    print("\n### Per-class (one-vs-rest) precision / recall / F1\n\n" + md(cat))

    print("\n### Confusion matrices (rows = gold, columns = predicted)")
    for m, p in P.items():
        cm = np.bincount(y * 4 + p, minlength=12).reshape(3, 4)
        d = pd.DataFrame(cm[:, :3], index=[f"gold {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
        if cm[:, 3].any():
            d["pred invalid/FAILED"] = cm[:, 3]
        print(f"\n**{m}**\n\n" + md(d.reset_index().rename(columns={"index": ""})))

    print("\n### Hardware (for captioning embedding_timing.csv)")
    try:
        import torch
        gpu = f"GPU used: {torch.cuda.is_available()} (torch.cuda.is_available())"
    except ImportError:
        gpu = "GPU used: unknown (torch not importable here)"
    print(f"- platform: {platform.platform()}\n- processor: {platform.processor() or 'n/a'}\n- {gpu}")
    if Path(a.timing).exists():
        print("\n" + md(pd.read_csv(a.timing).round(2)))
