"""Build data/pairs.csv from a PAN-PC-11 folder.

Labels
  plagiarized : annotation obfuscation == "none"                (verbatim copy)
  paraphrased : obfuscation in --para-obfuscation               (default low,high,simulated = automatic + crowd paraphrase)
  unrelated   : source passage of annotation i + suspicious passage of an unrelated annotation j
Translation / summary cases are skipped (cross-language pairs break monolingual embeddings).
"""
import argparse, random, re, sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import pandas as pd


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip()) if s]


def passage(text, k, max_chars):
    """First k sentences of a span, cut at max_chars on a word boundary."""
    out = re.sub(r"^[\W_]+", "", " ".join(sentences(text)[:k]))  # spans often start on a stray "." / quote
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0]
    return out


def load_annotations(root):
    """One dict per plagiarism feature that has a source document."""
    src = {p.name: p for p in root.rglob("source-document*.txt")}
    sus = {p.name: p for p in root.rglob("suspicious-document*.txt")}
    anns = []
    for xml in root.rglob("suspicious-document*.xml"):
        doc = ET.parse(xml).getroot()
        sname = doc.get("reference", xml.stem + ".txt")
        for f in doc.iter("feature"):
            if f.get("name") != "plagiarism" or not f.get("source_reference"):
                continue
            if f.get("this_language", "en") != "en" or f.get("source_language", "en") != "en":
                continue
            if sname not in sus or f.get("source_reference") not in src:
                continue
            # crowd paraphrases have no obfuscation attribute, only type="simulated"
            anns.append(dict(obf=f.get("obfuscation") or f.get("type", "none"), sus=sus[sname], src=src[f.get("source_reference")],
                             to=int(f.get("this_offset")), tl=int(f.get("this_length")),
                             so=int(f.get("source_offset")), sl=int(f.get("source_length"))))
    return anns


_cache = {}
def read(p):
    if p not in _cache:
        if len(_cache) > 200:
            _cache.clear()
        _cache[p] = p.read_text(encoding="utf-8", errors="replace")
    return _cache[p]


def passages(a, k, max_chars):
    s = passage(read(a["src"])[a["so"]:a["so"] + a["sl"]], k, max_chars)
    t = passage(read(a["sus"])[a["to"]:a["to"] + a["tl"]], k, max_chars)
    return s, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="extracted PAN-PC-11 folder")
    ap.add_argument("--out", default="data/pairs.csv")
    ap.add_argument("--sample-size", type=int, default=300, help="total pairs, split evenly over 3 labels")
    ap.add_argument("--para-obfuscation", default="low,high,simulated")
    ap.add_argument("--max-sentences", type=int, default=3)
    ap.add_argument("--max-chars", type=int, default=500)
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    anns = load_annotations(Path(a.corpus))
    print("English annotations by obfuscation:", dict(Counter(x["obf"] for x in anns)))
    para = set(a.para_obfuscation.split(","))
    n = a.sample_size // 3
    rows = []

    def make(pool, label, count, tag):
        rng.shuffle(pool)
        got = 0
        for x in pool:
            s, t = passages(x, rng.randint(1, a.max_sentences), a.max_chars)
            if min(len(s), len(t)) < a.min_chars:
                continue
            rows.append(dict(text_a=s, text_b=t, label=label,
                             source_note=f"obf={x['obf']};src={x['src'].name};susp={x['sus'].name}"))
            got += 1
            if got == count:
                return
        print(f"WARNING: only {got}/{count} usable '{label}' pairs", file=sys.stderr)

    make([x for x in anns if x["obf"] == "none"], "plagiarized", n, "p")
    make([x for x in anns if x["obf"] in para], "paraphrased", n, "q")

    # unrelated: source passage of one annotation + suspicious passage of another (different docs)
    pool = anns[:]; rng.shuffle(pool); got = 0
    for x, y in zip(pool[::2], pool[1::2]):
        if x["src"] == y["src"] or x["sus"] == y["sus"] or x["src"] == y["sus"]:
            continue
        k = rng.randint(1, a.max_sentences)
        s, _ = passages(x, k, a.max_chars); _, t = passages(y, k, a.max_chars)
        if min(len(s), len(t)) < a.min_chars:
            continue
        rows.append(dict(text_a=s, text_b=t, label="unrelated",
                         source_note=f"src={x['src'].name};susp={y['sus'].name}"))
        got += 1
        if got == n:
            break
    if got < n:
        print(f"WARNING: only {got}/{n} usable 'unrelated' pairs", file=sys.stderr)

    df = pd.DataFrame(rows).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    df.insert(0, "pair_id", [f"p{i:05d}" for i in range(len(df))])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.label.value_counts().to_string(), f"\nwrote {len(df)} pairs -> {a.out}")


if __name__ == "__main__":
    main()
