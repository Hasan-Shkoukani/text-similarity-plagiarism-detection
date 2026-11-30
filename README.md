# Text similarity vs. LLM judges vs. human raters on PAN-PC-11 pairs

Code and results for a comparison study of four text-similarity methods (TF-IDF, Word2Vec, BERT, Sentence-BERT), an LLM zero-shot judge (OpenAI gpt-6-luna) and human raters on 300 text pairs derived from PAN-PC-11 (100 plagiarized, 100 paraphrased, 100 unrelated). A 20-pair subset was also rated by seven human participants.

## What is and is not in this repo
- **Included:** pipeline code, every results file used in the paper, the raw GPT outputs, the list of the 300 pair IDs (`pan_pipeline/data/pair_ids.csv`).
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
python llm_judge.py --model gpt-6-luna --runs 1 --max-tokens 2000 --out results/gpt/r1/llm_labels.csv   # repeat for r2, r3
python ../paper_scripts/calc_gpt_only.py   # merges the 3 runs -> results/gpt/llm_labels.csv, McNemar + Holm on all 300 pairs
```
- **GPT** was called through the OpenAI chat-completions API (model string returned by the API: `gpt-6-luna`), three runs per pair on 2026-12-01, one pair per call, 2000 completion-token cap, temperature left at the provider default (the model rejects `temperature=0` with HTTP 400). No call failed (0 of 900); the three runs agree on 285 of 300 pairs. Raw outputs are in `results/gpt/r1..r3/` (`llm_raw.jsonl`, `llm_failures.log`).

## 3. Statistics and tables (paper numbers)
```bash
cd pan_pipeline
python evaluate_full.py --gpt results/gpt/llm_labels.csv --outdir results/gpt_only_n300
python evaluate.py --llm results/gpt/llm_labels.csv --outdir results/gpt_only_n20     # 20-pair subset incl. humans
python ../paper_scripts/calc_gpt_only.py     # exact McNemar + Holm on all 300 pairs
python ../paper_scripts/figs_gpt_only.py     # Figures 1 and 2
```
Embedding methods use 5-fold CV thresholds; an LLM label is the majority of 3 runs and failed or tied outputs count as wrong.

## Test area (web page)
Two ways to use it. **Locally with a `.env`:** `cp .env.example .env`, fill in the model(s) and key(s) you want, run `python server.py`, open http://127.0.0.1:8000. The server (standard library only, localhost only) makes the LLM calls, so keys and models never reach the browser. **Static (GitHub Pages or `docs/index.html`):** enter the endpoint, model and key in the page.


`docs/index.html` is a static page: paste up to 20 pairs (500 characters per text), run them through your own LLMs (any OpenAI-compatible endpoint, including local Ollama, or Anthropic), or answer them yourself, then download a CSV. It uses the same judge prompt as the study. API keys stay in the browser tab and go only to the endpoint you enter. Open `docs/index.html` locally, or use the GitHub Pages site if enabled. Logic tests: `node docs/judge.test.js`.

Not included: connecting to MCP servers. MCP servers expose tools rather than a text-classification call, and a static page cannot launch local (stdio) servers, so the page talks to model APIs directly instead.

## Extra analysis: same-topic unrelated pairs (paper Section 4.6)
The 100 random unrelated pairs were re-built with a same-topic passage B (topics from an LDA model on whole source books; passage A unchanged). The pair texts derive from PAN-PC-11 and are not included; `pan_pipeline/data/hard_negatives_ids.csv` lists each pair's ID, the two source books and the topic.
```bash
cd pan_pipeline
python ../paper_scripts/build_hard_negatives.py /path/to/pan-plagiarism-corpus-2011/external-detection-corpus/source-document   # -> data/hard_negatives.csv
export OPENAI_API_KEY=...
python llm_judge.py --pairs data/hard_negatives.csv --model gpt-6-luna --runs 1 --max-tokens 2000 --out results/hard_negatives/gpt/r1/llm_labels.csv   # r2, r3 likewise; merge into results/hard_negatives/gpt/llm_labels.csv
python ../paper_scripts/eval_hard_negatives.py   # -> results/hard_negatives/hard_negative_results.csv (Table 8)
```
Needs `torch`, `transformers`, `sentence-transformers` and `gensim` (see `requirements.txt`). The build script may pick slightly different passages on another machine if library versions differ.

## Which file produces what in the paper
| Paper item | Source |
|---|---|
| Table 3 (300-pair macro metrics + bootstrap CIs) | `results/gpt_only_n300/full_n300_table.csv` (`evaluate_full.py`) |
| Per-class tables, confusion matrices | `results/gpt_only_n300/per_category_breakdown.csv`, `evaluate_full.py` output |
| Table 4 (20-pair subset incl. humans) and its McNemar/Holm tests | `results/gpt_only_n20/summary_table.csv`, `results/gpt_only_n20/mcnemar_pairwise.csv` (`evaluate.py`) |
| 300-pair McNemar + Holm (Section 4.2) | `results/gpt/mcnemar_n300_gptonly.csv` (`paper_scripts/calc_gpt_only.py`) |
| Figures 1 and 2 | `paper_scripts/figs_gpt_only.py` |
| Table 8 (same-topic unrelated pairs) | `results/hard_negatives/hard_negative_results.csv` (`paper_scripts/eval_hard_negatives.py`) |
| Inference-time figure | `results/embedding_timing.csv` |
| Word2Vec load vs. inference timing | `results/word2vec_timing.txt` (`time_w2v.py`) |
| Human majority labels / agreement | `results/human_labels.csv`, `analyze_survey.py` |

Earlier versions of this repository also contained results for other LLM judges; they are not part of the paper and were removed (they remain in the git history).

## Known caveat
A sanity check found that only 58 of the 100 paraphrased pairs have Sentence-BERT cosine similarity ≥ 0.5 after the 1–3 sentence truncation, so the paraphrased class contains pairs that are not recognizable paraphrases.

## License
Code: MIT (see `LICENSE`). Result files (`results/`, `pair_ids.csv`): CC BY 4.0. The PAN-PC-11 corpus is not part of this repo and keeps its own license; check it at https://zenodo.org/records/3250095 before reusing the text pairs.
