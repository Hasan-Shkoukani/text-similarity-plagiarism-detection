"""Time Word2Vec separately: (a) loading Google News vectors, (b) per-pair inference after loading."""
import re, time, numpy as np, pandas as pd, gensim.downloader as api
p = pd.read_csv("data/pairs.csv"); a, b = p.text_a.tolist(), p.text_b.tolist()
t0 = time.perf_counter(); kv = api.load("word2vec-google-news-300"); load_s = time.perf_counter() - t0
def emb(t):
    vs = [kv[w] if w in kv else kv[w.lower()] for w in re.findall(r"[A-Za-z']+", t) if w in kv or w.lower() in kv]
    return np.mean(vs, axis=0) if vs else np.zeros(kv.vector_size)
def cos(x, y):
    x, y = np.vstack(x), np.vstack(y); n = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return (x * y).sum(1) / np.where(n == 0, 1, n)
runs = []
for _ in range(5):
    t0 = time.perf_counter(); cos([emb(t) for t in a], [emb(t) for t in b]); runs.append((time.perf_counter() - t0) / len(a) * 1000)
print(f"load_s={load_s:.2f}  infer_ms_per_pair runs={[round(r,3) for r in runs]} median={np.median(runs):.3f}")
