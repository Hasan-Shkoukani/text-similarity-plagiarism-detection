"""Cosine similarity per pair for TF-IDF, Word2Vec, BERT, SBERT + average time per pair."""
import argparse, re, time
from pathlib import Path
import numpy as np, pandas as pd


def cos_rows(A, B):
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    d = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    return np.where(d > 0, (A * B).sum(1) / np.where(d > 0, d, 1), 0.0)


def tfidf(a, b, _):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    v = TfidfVectorizer().fit(a + b)  # fit on the evaluated corpus (unsupervised, no labels used)
    A, B = normalize(v.transform(a)), normalize(v.transform(b))
    return np.asarray(A.multiply(B).sum(1)).ravel()


def word2vec(a, b, args):
    import gensim.downloader as api
    kv = api.load(args.w2v_name)  # default word2vec-google-news-300 (~1.6 GB, cached after first download)
    def emb(t):
        vs = [kv[w] if w in kv else kv[w.lower()] for w in re.findall(r"[A-Za-z']+", t) if w in kv or w.lower() in kv]
        return np.mean(vs, axis=0) if vs else np.zeros(kv.vector_size)
    return cos_rows([emb(t) for t in a], [emb(t) for t in b])


def bert(a, b, args):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, m = AutoTokenizer.from_pretrained("bert-base-uncased"), AutoModel.from_pretrained("bert-base-uncased").eval()
    def emb(texts):
        out = []
        for i in range(0, len(texts), args.batch):
            x = tok(texts[i:i + args.batch], padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                h = m(**x).last_hidden_state
            mask = x["attention_mask"].unsqueeze(-1)
            out.append(((h * mask).sum(1) / mask.sum(1)).numpy())  # mean pool, ignoring padding
        return np.vstack(out)
    return cos_rows(emb(a), emb(b))


def sbert(a, b, args):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(args.sbert_name)
    return cos_rows(m.encode(a, batch_size=args.batch), m.encode(b, batch_size=args.batch))


METHODS = dict(tfidf=tfidf, word2vec=word2vec, bert=bert, sbert=sbert)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--out", default="results/embedding_scores.csv")
    ap.add_argument("--methods", default="tfidf,word2vec,bert,sbert")
    ap.add_argument("--w2v-name", default="word2vec-google-news-300")
    ap.add_argument("--sbert-name", default="all-MiniLM-L6-v2")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    df = pd.read_csv(args.pairs)
    a, b = df.text_a.tolist(), df.text_b.tolist()
    res, timing = df[["pair_id", "label"]].copy(), []
    for name in args.methods.split(","):
        t0 = time.perf_counter()  # includes model loading/fitting, so it is end-to-end cost
        res[name] = METHODS[name](a, b, args)
        dt = time.perf_counter() - t0
        timing.append(dict(method=name, total_s=dt, avg_ms_per_pair=1000 * dt / len(df)))
        print(f"{name}: {dt:.1f}s total, {1000 * dt / len(df):.2f} ms/pair")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    pd.DataFrame(timing).to_csv(Path(args.out).with_name("embedding_timing.csv"), index=False)
