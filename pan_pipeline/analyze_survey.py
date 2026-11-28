"""Responses (long CSV: participant_id,pair_id,label,seconds) -> results/human_labels.csv + agreement stats."""
import argparse, itertools
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score

LABELS = ["plagiarized", "paraphrased", "unrelated"]


def fleiss(counts):
    """counts: items x categories matrix with the same rater total n per row."""
    n = counts.sum(1)[0]
    pj = counts.sum(0) / counts.sum()
    Pi = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    Pe = (pj ** 2).sum()
    return np.nan if Pe == 1 else (Pi.mean() - Pe) / (1 - Pe)


def load(f):
    """Long CSV (participant_id,pair_id,label[,seconds]) or a Google Forms export (Timestamp + one column per question,
    headers contain '[pair_id]'). A Forms file gets participant ids <filename>_<row>; 'seconds' is optional."""
    d = pd.read_csv(f)
    if "participant_id" in d.columns:
        return d
    qcols = [c for c in d.columns if c.startswith("[")]
    d = d.reset_index(names="row").melt(id_vars=["row"] + (["seconds"] if "seconds" in d.columns else []),
                                        value_vars=qcols, var_name="q", value_name="label")
    d["pair_id"] = d.q.str.extract(r"^\[(\w+)\]")[0]
    d["participant_id"] = Path(f).stem + "_" + d.row.astype(str)
    return d[["participant_id", "pair_id", "label"] + (["seconds"] if "seconds" in d.columns else [])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", nargs="+", required=True, help="one or more response CSVs")
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--out", default="results/human_labels.csv")
    ap.add_argument("--min-seconds", type=float, default=0, help="drop participants whose total time is below this")
    a = ap.parse_args()
    r = pd.concat(load(f) for f in a.responses)
    if "seconds" not in r.columns or r.seconds.isna().all():
        print("WARNING: no time data (Google Forms does not record it), --min-seconds exclusion skipped")
        r["seconds"] = np.nan
    # survey answers (Copied/Reworded/Different) -> internal labels; old names pass through
    r["label"] = r.label.astype(str).str.strip().str.lower().str.extract(r"^(\w+)")[0].replace({"copied": "plagiarized", "reworded": "paraphrased", "different": "unrelated"})
    bad = ~r.label.isin(LABELS)
    if bad.any():
        print(f"dropping {bad.sum()} responses with invalid labels")
        r = r[~bad]
    t = r.groupby("participant_id").seconds.max()  # 'seconds' repeats the participant's total on each row
    drop = t[t < a.min_seconds].index
    print(f"excluded {len(drop)}/{len(t)} participants under {a.min_seconds}s: {list(drop)}")
    r = r[~r.participant_id.isin(drop)]

    # majority vote; ties are NOT broken arbitrarily, they are left out and reported
    cnt = r.groupby(["pair_id", "label"]).size().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)
    top = cnt.max(axis=1)
    tie = (cnt.eq(top, axis=0).sum(axis=1) > 1)
    print(f"{len(cnt)} pairs rated, {int(tie.sum())} ties excluded")
    maj = cnt[~tie].idxmax(1).rename("majority_human_label").reset_index()
    gold = pd.read_csv(a.pairs)[["pair_id", "label"]].rename(columns={"label": "gold"})
    h = maj.merge(gold, on="pair_id")[["pair_id", "gold", "majority_human_label"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    h.to_csv(a.out, index=False)
    print(f"human accuracy vs gold (majority): {(h.gold == h.majority_human_label).mean():.3f} on {len(h)} pairs")

    # Fleiss: items rated by the maximal number of raters (equal n required)
    n = cnt.sum(axis=1)
    full = cnt[n == n.max()]
    if n.max() >= 2 and len(full):
        print(f"Fleiss kappa: {fleiss(full.values.astype(float)):.3f} ({len(full)} pairs x {n.max()} raters)")
    # Cohen: average over participant pairs on their common items
    w = r.pivot_table(index="pair_id", columns="participant_id", values="label", aggfunc="first")
    ks = [cohen_kappa_score(w[x][m], w[y][m]) for x, y in itertools.combinations(w.columns, 2)
          if (m := w[x].notna() & w[y].notna()).sum() >= 5]
    print(f"mean pairwise Cohen kappa: {np.nanmean(ks):.3f} over {len(ks)} rater pairs" if ks else "no rater pair with >=5 common items")
