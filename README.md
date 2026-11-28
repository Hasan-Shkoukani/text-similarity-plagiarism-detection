# Text similarity vs. LLM judges vs. human raters on PAN-PC-11 pairs

Code and results for a comparison study of four text-similarity methods (TF-IDF, Word2Vec, BERT, Sentence-BERT), LLM zero-shot judges (OpenAI gpt-6-luna and Anthropic Claude Haiku, Sonnet, Opus) and human raters on 300 text pairs derived from PAN-PC-11 (100 plagiarized, 100 paraphrased, 100 unrelated). A 20-pair subset was also rated by seven human participants.

## What is and is not in this repo
- **Included:** pipeline code, every results CSV used in the paper, the per-chunk raw Claude labels, the list of the 300 pair IDs (`pan_pipeline/data/pair_ids.csv`).
- **Not included:** the PAN-PC-11 corpus and the pair texts (they derive from it; get the corpus from the original distribution below). Also not included: the raw per-respondent survey exports (only the per-pair human-majority labels, `results/human_labels.csv`).
- **Secrets:** no API keys are stored. `llm_judge.py` reads `OPENAI_API_KEY` from the environment.

## 1. Get PAN-PC-11 and rebuild the 300-pair subset
Download the PAN plagiarism corpus 2011 from https://zenodo.org/records/3250095 and extract it. Then, from `pan_pipeline/`:
```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
python build_dataset.py --corpus /path/to/pan-plagiarism-corpus-2011 --sample-size 300 --seed 0   # -> data/pairs.csv
```
With the default seed this reproduced the study's `pairs.csv` byte for byte when checked against the full corpus. `data/pair_ids.csv` lists each pair's ID, label and source/suspicious document file names so the subset can be checked.

## 2. Run the methods
```bash
python score_embeddings.py                 # results/embedding_scores.csv, embedding_timing.csv (downloads Word2Vec 1.6 GB, BERT, SBERT on first use)
export OPENAI_API_KEY=...                  # never commit it
python llm_judge.py --model <gpt model id> --runs 3   # results/llm_labels.csv, llm_raw.jsonl, llm_failures.log
```
- **GPT** was called through the OpenAI chat-completions API, three runs per pair, temperature left at the provider default, 600 completion-token cap (18 of 900 calls returned empty and are counted as wrong). The API's response model string was not logged.
- **Claude judges (Haiku, Sonnet, Opus) were not called through the Anthropic API.** They were run as Claude Code sub-agent sessions (model alias haiku/sonnet/opus), three runs each on 2026-11-27, 50 pairs per agent call, each told to judge by reading the pair with no scripts or string matching. Sampling temperature could not be set and exact version strings were not logged. The raw per-chunk outputs are in `results/rerun/<model>_r<run>_c<chunk>.csv`; `results/rerun3/claude_<model>.csv` merges them into the format `evaluate.py` expects (majority of 3). To reproduce, give an agent session each 50-pair chunk of the (non-distributed) pair texts and the classification instruction printed in the paper's Appendix C.
- **Fable** was run once (16 Nov 2026), is kept only in the `rerun3/` and older files, and is **not reported in the paper**.
- `results/claude_*.csv` (top level) are the original single-run labels, kept for the record. They are superseded; the original Sonnet labels used a string-matching rule for some pairs.

## 3. Statistics and tables (paper numbers)
```bash
cd pan_pipeline
python evaluate_full.py --claude results/rerun3/claude_haiku.csv results/rerun3/claude_sonnet.csv results/rerun3/claude_opus.csv --outdir results/nofable
python evaluate.py --llm results/llm_labels.csv results/rerun3/claude_haiku.csv results/rerun3/claude_sonnet.csv results/rerun3/claude_opus.csv --outdir results/nofable
python ../paper_scripts/mcnemar300.py       # exact McNemar + Holm on all 300 pairs
python ../paper_scripts/figs.py             # Figures 1 and 2
```
Embedding methods use 5-fold CV thresholds; an LLM label is the majority of 3 runs and failed or tied outputs count as wrong.

## Test area (web page)
Two ways to use it. **Locally with a `.env`:** `cp .env.example .env`, fill in the model(s) and key(s) you want, run `python server.py`, open http://127.0.0.1:8000. The server (standard library only, localhost only) makes the LLM calls, so keys and models never reach the browser. **Static (GitHub Pages or `docs/index.html`):** enter the endpoint, model and key in the page.


`docs/index.html` is a static page: paste up to 20 pairs (500 characters per text), run them through your own LLMs (any OpenAI-compatible endpoint, including local Ollama, or Anthropic), or answer them yourself, then download a CSV. It uses the same judge prompt as the study. API keys stay in the browser tab and go only to the endpoint you enter. Open `docs/index.html` locally, or use the GitHub Pages site if enabled. Logic tests: `node docs/judge.test.js`.

Not included: connecting to MCP servers. MCP servers expose tools rather than a text-classification call, and a static page cannot launch local (stdio) servers, so the page talks to model APIs directly instead.

## Which file produces what in the paper
| Paper item | Source |
|---|---|
| Table 3 (300-pair macro metrics + bootstrap CIs) | `results/nofable/full_n300_table.csv` (`evaluate_full.py`) |
| Per-class tables, confusion matrices | `results/nofable/per_category_breakdown.csv`, `evaluate_full.py` output |
| Table 4 (20-pair subset incl. humans) and its McNemar/Holm tests | `results/nofable/summary_table.csv`, `results/nofable/mcnemar_pairwise.csv` (`evaluate.py`) |
| 300-pair McNemar + Holm (Section 4.2) | `extra_results/mcnemar_n300_nofable.csv` (`paper_scripts/mcnemar300.py`) |
| Three-run majority labels | `extra_results/{haiku,sonnet,opus}_maj3.csv` |
| Figures 1 and 2 | `paper_scripts/figs.py` |
| Inference-time figure | `results/embedding_timing.csv` |
| Human majority labels / agreement | `results/human_labels.csv`, `analyze_survey.py` |
| Manuscript editing script | `paper_scripts/edit_docx.py` (specific to the author's .docx; hard-coded local paths, not needed to reproduce results) |

`results/prelim/`, `results/final/` and `extra_results/mcnemar_n300.csv`, `mcnemar_n300_3run.csv` are earlier analyses (before dropping Fable / rerunning Claude) kept for transparency.

## Known caveat
A sanity check found that only 58 of the 100 paraphrased pairs have Sentence-BERT cosine similarity ≥ 0.5 after the 1–3 sentence truncation, so the paraphrased class contains pairs that are not recognizable paraphrases.

## License
Code: MIT (see `LICENSE`). Result files (`results/`, `extra_results/`, `pair_ids.csv`): CC BY 4.0. The PAN-PC-11 corpus is not part of this repo and keeps its own license; check it at https://zenodo.org/records/3250095 before reusing the text pairs.
