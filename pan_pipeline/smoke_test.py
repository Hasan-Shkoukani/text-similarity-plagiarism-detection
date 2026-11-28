"""End-to-end smoke test on SYNTHETIC data (random pseudo-words). Checks that the plumbing runs; the numbers it prints mean nothing.
LLM calls go to a local mock server; survey answers are simulated noisy copies of the gold label. No network, no API key.
Usage: python smoke_test.py [--methods tfidf,word2vec,bert,sbert]   (default tfidf only, so no model downloads)
"""
import argparse, json, os, random, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import pandas as pd

W = Path("smoke_out")
rng = random.Random(1)
VOCAB = ["".join(rng.choice("abcdefghijklmnoprstuvz") for _ in range(rng.randint(3, 9))) for _ in range(400)]
SYN = {w: VOCAB[(i * 7 + 3) % 400] for i, w in enumerate(VOCAB)}  # fixed "synonym" map


def sent(n=12): return (" ".join(rng.choice(VOCAB) for _ in range(n)).capitalize()) + "."


def make_corpus(root):
    (root / "src").mkdir(parents=True); (root / "sus").mkdir()
    srcs = []
    for i in range(30):
        s = [sent() for _ in range(20)]; srcs.append(s)
        (root / "src" / f"source-document{i:05d}.txt").write_text(" ".join(s))
    for j in range(25):
        text, feats = "", []
        for k in range(3):
            text += " ".join(sent() for _ in range(5)) + " "
            si = rng.randrange(30); seg = " ".join(srcs[si][2:6])
            obf = ["none", "low", "high"][k]
            out = seg if obf == "none" else " ".join(SYN[w] if (w in SYN and rng.random() < (.4 if obf == "low" else .8)) else w
                                                    for w in seg.lower().split())
            full = " ".join(srcs[si]); so = full.index(seg)
            feats.append(f'<feature name="plagiarism" obfuscation="{obf}" this_language="en" this_offset="{len(text)}" '
                         f'this_length="{len(out)}" source_reference="source-document{si:05d}.txt" source_language="en" '
                         f'source_offset="{so}" source_length="{len(seg)}"/>')
            text += out + " "
        (root / "sus" / f"suspicious-document{j:05d}.txt").write_text(text)
        (root / "sus" / f"suspicious-document{j:05d}.xml").write_text(
            f'<document reference="suspicious-document{j:05d}.txt">{"".join(feats)}</document>')


class Mock(BaseHTTPRequestHandler):  # fake OpenAI endpoint: label from word overlap
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]
        a = set(body.split("Text A:")[1].split("Text B:")[0].lower().split()); b = set(body.split("Text B:")[1].split("Reply with")[0].lower().split())
        j = len(a & b) / max(1, len(a | b))
        lab = "plagiarized" if j > .8 else "paraphrased" if j > .1 else "unrelated"
        txt = json.dumps({"reasoning": "mock", "label": lab}) if rng.random() > .05 else "I cannot decide"
        r = json.dumps({"choices": [{"message": {"content": txt}}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(r))); self.end_headers(); self.wfile.write(r)
    def log_message(self, *a): pass


def run(*args): subprocess.run([sys.executable, *map(str, args)], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--methods", default="tfidf"); m = ap.parse_args().methods
    if W.exists(): import shutil; shutil.rmtree(W)
    make_corpus(W / "corpus")
    pairs, res = W / "pairs.csv", W / "results"
    run("build_dataset.py", "--corpus", W / "corpus", "--out", pairs, "--sample-size", 60, "--min-chars", 20)
    run("score_embeddings.py", "--pairs", pairs, "--out", res / "embedding_scores.csv", "--methods", m)
    srv = HTTPServer(("127.0.0.1", 0), Mock); threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.environ["OPENAI_API_KEY"] = "dummy"
    run("llm_judge.py", "--pairs", pairs, "--out", res / "llm_labels.csv", "--api-base", f"http://127.0.0.1:{srv.server_port}/v1", "--model", "mock")
    run("make_survey.py", "--pairs", pairs, "--outdir", W / "survey", "--participants", 5, "--per-participant", 12, "--shared", 4)
    gold = pd.read_csv(pairs).set_index("pair_id").label; L = ["plagiarized", "paraphrased", "unrelated"]; rows = []
    for f in sorted((W / "survey").glob("assignment_*.csv")):  # simulated annotators: 80% correct
        for pid in pd.read_csv(f).pair_id:
            rows.append(dict(participant_id=f.stem[-3:], pair_id=pid, seconds=300,
                             label=gold[pid] if rng.random() < .8 else rng.choice(L)))
    for f in sorted((W / "survey").glob("assignment_*.csv")):  # Google-Forms-style wide export for one respondent each
        a = pd.read_csv(f); g = [gold[p] if rng.random() < .8 else rng.choice(L) for p in a.pair_id]
        pd.DataFrame([["2026-01-01 10:00"] + g], columns=["Timestamp"] + [f"[{p}] Text A: {x}" for p, x in zip(a.pair_id, a.text_a)]).to_csv(W / f"forms_{f.stem[-3:]}.csv", index=False)
    rows = []  # long-format file now only carries the speeder; real answers come from the wide files
    rows.append(dict(participant_id="SPEEDER", pair_id=gold.index[0], seconds=5, label="unrelated"))
    pd.DataFrame(rows).to_csv(W / "responses.csv", index=False)
    run("analyze_survey.py", "--responses", W / "responses.csv", *sorted(W.glob("forms_*.csv")), "--pairs", pairs, "--out", res / "human_labels.csv", "--min-seconds", 60)
    run("evaluate.py", "--embeddings", res / "embedding_scores.csv", "--llm", res / "llm_labels.csv",
        "--human", res / "human_labels.csv", "--outdir", res, "--boot", 200)
    print("\nSMOKE TEST PASSED (plumbing only; numbers above are from synthetic/mock data)")
