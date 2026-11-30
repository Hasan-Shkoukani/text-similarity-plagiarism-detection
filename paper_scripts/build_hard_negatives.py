"""Hard negatives for PAN-PC-11: keep passage A of each of the 100 'unrelated' pairs, replace passage B by a passage from a
DIFFERENT source book on the SAME topic (topics = LDA on whole books, so no evaluated method is used to pick the pairs)."""
import os, re, random, sys, difflib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from build_dataset import sentences
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

ROOT = Path(sys.argv[1])  # .../external-detection-corpus/source-document
OUT = Path("data/hard_negatives.csv")
rng = random.Random(0)
pairs = pd.read_csv("data/pairs.csv")
neg = pairs[pairs.label == "unrelated"].reset_index(drop=True)
files = {p.name: p for p in ROOT.rglob("source-document*.txt")}
a_docs = [re.search(r"src=(source-document\d+\.txt)", n).group(1) for n in neg.source_note]
others = [n for n in files if n not in set(a_docs)]
rng.shuffle(others)
docs = list(dict.fromkeys(a_docs)) + others[:1500]
text = {n: files[n].read_text(encoding="utf-8", errors="replace") for n in docs}
print("docs for topic model:", len(docs))

vec = CountVectorizer(stop_words="english", max_features=8000, min_df=10, max_df=0.4, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
print("vectorizing...", flush=True)
X = vec.fit_transform([text[n][:50000] for n in docs])
print("LDA...", flush=True)
lda = LatentDirichletAllocation(n_components=25, learning_method="online", max_iter=6, random_state=0, n_jobs=1, verbose=1).fit(X)
theta = lda.transform(X); dom = dict(zip(docs, theta.argmax(1)))
print("docs per topic:", np.bincount(theta.argmax(1), minlength=25).tolist())


def tv(s):
    v = lda.transform(vec.transform([s]))[0]; return v / (np.linalg.norm(v) or 1)


def passage(doc, k):
    sents = sentences(text[doc]); i = rng.randrange(len(sents))
    out = re.sub(r"^[\W_]+", "", " ".join(sents[i:i + k]))
    if len(out) > 500: out = out[:500].rsplit(" ", 1)[0]
    return out


def clean(s):
    return len(s) >= 40 and sum(c.isalpha() or c == " " for c in s) / len(s) > 0.9


def shingles(s, n=5):
    w = re.findall(r"[a-z']+", s.lower()); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


print("matching...", flush=True)
rows, used = [], set()
for i, r in neg.iterrows():
    da, A = a_docs[i], r.text_a; tA = tv(A); pool = [d for d in docs if dom[d] == dom[da] and d != da]; rng.shuffle(pool); pool = pool[:40]
    best = None
    for d in pool:
        for _ in range(3):
            B = passage(d, rng.randint(1, 3))
            if not clean(B) or B in used or difflib.SequenceMatcher(None, A, B).ratio() > 0.5 or shingles(A) & shingles(B):
                continue
            c = float(tA @ tv(B))
            if best is None or c > best[0]: best = (c, d, B)
    assert best, (i, len(pool))
    used.add(best[2])
    if i % 10 == 0: print("pair", i, flush=True)
    old = float(tA @ tv(r.text_b))
    rows.append(dict(pair_id="h" + r.pair_id[1:], orig_pair_id=r.pair_id, text_a=A, text_b=best[2], label="unrelated",
                     source_note=f"srcA={da};srcB={best[1]};topic={dom[da]};topic_cos={best[0]:.3f};random_topic_cos={old:.3f}"))
df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
tc = df.source_note.str.extract(r"topic_cos=([\d.]+);random_topic_cos=([\d.]+)").astype(float)
print("pairs:", len(df), "| mean topic cosine  hard: %.3f  random: %.3f" % (tc[0].mean(), tc[1].mean()))
print("hard > random in", int((tc[0] > tc[1]).sum()), "of 100 pairs; same-book pairs:", int((df.source_note.str.extract(r"srcA=([^;]+);srcB=([^;]+)").pipe(lambda d: d[0] == d[1])).sum()))
