"""Zero-shot LLM judge via an OpenAI-compatible chat API. Key is read from $OPENAI_API_KEY (never hard-code it)."""
import argparse, json, os, re, time
from pathlib import Path
import pandas as pd, requests

LABELS = ["plagiarized", "paraphrased", "unrelated"]
PROMPT = """You are judging a pair of text passages.
Classify their relationship as exactly one of:
- plagiarized: Text B is a verbatim or near-verbatim copy of Text A.
- paraphrased: Text B expresses the same content as Text A in different words.
- unrelated: the passages do not share the same content.

Text A: {a}

Text B: {b}

Reply with only a JSON object: {{"reasoning": "<one or two sentences>", "label": "<plagiarized|paraphrased|unrelated>"}}"""


def parse(raw):
    """Return a valid label or None. No guessing: anything unparseable is a failure."""
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        lab = str(json.loads(m.group(0)).get("label", "")).strip().lower() if m else ""
    except json.JSONDecodeError:
        lab = ""
    return lab if lab in LABELS else None


TOK = {"in": 0, "out": 0}
MODELS = set()  # model strings actually returned by the API  # running token totals, so you can see real spend


def ask(args, key, a, b):
    for attempt in range(4):
        try:
            r = requests.post(args.api_base.rstrip("/") + "/chat/completions", timeout=120,
                              headers={"Authorization": f"Bearer {key}"},
                              json=dict(model=args.model, **({"max_completion_tokens": args.max_tokens} if args.max_tokens else {}), **({"temperature": args.temperature} if args.temperature is not None else {}),
                                        messages=[{"role": "user", "content": PROMPT.format(a=a, b=b)}]))
            r.raise_for_status()
            j = r.json()
            MODELS.add(j.get("model"))
            u = j.get("usage", {})
            TOK["in"] += u.get("prompt_tokens", 0); TOK["out"] += u.get("completion_tokens", 0)
            return j["choices"][0]["message"]["content"] or ""
        except Exception as e:
            err = str(e)
            time.sleep(2 ** attempt)
    return f"REQUEST_ERROR: {err}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--out", default="results/llm_labels.csv")
    ap.add_argument("--model", default="gpt-5.4-nano")
    ap.add_argument("--api-base", default="https://api.openai.com/v1")
    ap.add_argument("--max-tokens", type=int, default=None, help="cap output (incl. hidden reasoning) per call; too low => empty reply => logged as FAILED")
    ap.add_argument("--max-pairs", type=int, default=None, help="only judge the first N pairs (cheap trial)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=None, help="omit by default: newer reasoning models reject custom temperatures; run-to-run variation comes from default sampling")
    args = ap.parse_args()
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("set OPENAI_API_KEY in your environment")
    df = pd.read_csv(args.pairs).head(args.max_pairs)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows, failures = [], 0
    with open(out.with_name("llm_raw.jsonl"), "w") as raw_f, open(out.with_name("llm_failures.log"), "w") as fail_f:
        for _, r in df.iterrows():
            row = dict(pair_id=r.pair_id, label=r.label)
            for k in range(1, args.runs + 1):
                raw = ask(args, key, r.text_a, r.text_b)
                lab = parse(raw)
                raw_f.write(json.dumps(dict(pair_id=r.pair_id, run=k, raw=raw)) + "\n")
                if lab is None:
                    failures += 1
                    fail_f.write(f"{r.pair_id}\trun{k}\t{raw!r}\n")
                row[f"llm_label_{k}"] = lab or "FAILED"  # explicit marker, evaluate.py counts it as wrong
            rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"model string(s) returned by API: {sorted(map(str, MODELS))}")
    print(f"tokens used: {TOK['in']} in, {TOK['out']} out\n{len(df)} pairs x {args.runs} runs, {failures} unparseable/failed (see llm_failures.log) -> {out}")
