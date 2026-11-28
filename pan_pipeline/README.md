# Text-similarity vs LLM vs human plagiarism judgement (PAN-PC-11)

## Setup
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...        # only for llm_judge.py; never put the key in a file
```

## 0. Smoke test (synthetic data, no downloads, no network)
```bash
python smoke_test.py                       # TF-IDF only
python smoke_test.py --methods tfidf,word2vec,bert,sbert   # also exercises the model downloads
```
Builds a fake PAN-style corpus, mocks the LLM API, simulates survey answers, runs every script. Output goes to `smoke_out/`.

## Run order on real data
```bash
python build_dataset.py --corpus /path/to/pan-plagiarism-corpus-2011 --sample-size 300   # data/pairs.csv
python score_embeddings.py                                                              # results/embedding_scores.csv, embedding_timing.csv
python llm_judge.py --model gpt-5.4-nano --runs 3                                         # results/llm_labels.csv (+ llm_raw.jsonl, llm_failures.log)
python make_survey.py --participants 5 --per-participant 15 --shared 5 --pool 60                  # survey/assignment_Pxx.csv + form_Pxx.html
#   ... Google Forms: see 'Google Forms workflow' below ...
python analyze_survey.py --responses forms_exports/*.csv            # results/human_labels.csv
python evaluate.py                                                                       # results/summary_table.csv, mcnemar_pairwise.csv
```

## Things to check/know
- `build_dataset.py` prints the obfuscation values it finds. Default mapping: `none` -> plagiarized; `low,high,simulated` -> paraphrased (use `--para-obfuscation`). Translation cases are skipped. Verify these names against your actual XML files.
- Passages are the first 1-3 sentences of each annotated span. For paraphrases the first sentences of source and suspicious spans are only approximately aligned.
- Survey response format: `analyze_survey.py` accepts Google Forms CSV exports directly (and long CSVs `participant_id,pair_id,label,seconds`). Gold labels are never in the assignment files.
- `evaluate.py` compares all methods on the pairs common to all of them, so the human subset sets n. Embedding predictions are out-of-fold (5-fold CV thresholds, chosen to maximize macro-F1). LLM label = majority of runs; `FAILED`/no-majority counts as wrong. Survey ties are excluded, not broken.
- TF-IDF is fit on the evaluated pairs (unsupervised). Timing includes model loading/fitting.
- Word2Vec default is the 1.6 GB Google News model via `gensim.downloader`; BERT/SBERT download on first use.

## Google Forms workflow
1. `make_survey.py` writes `survey/create_forms.gs`. Open script.google.com, new project, paste it, run `createForms`, authorize. It creates one Form per version (P01, P02, ...), one required multiple-choice question per pair, titled `[pair_id] Text A: ... Text B: ...`. The `[pair_id]` prefix is how responses are matched back, so don't edit it. (Not tested against a live Google account, so run it with 2 participants first.)
2. Send each version to one or more people (several people may share a version; each is a separate row). Versions overlap in pairs, and the first `--shared` pairs are in every version, which is what makes the kappa agreement scores possible.
3. For each Form: Responses > Download (.csv) into `forms_exports/`. Each row = one participant (id = filename + row number).
4. **Google Forms records no time spent**, so `--min-seconds` is skipped with a warning. Options: add a "seconds" column to the export by hand, or exclude people by their own checks (e.g. gold-obvious pairs answered wrong).

## Keeping LLM token spend low
`llm_judge.py` prints total tokens used. Cheap trial first: `--max-pairs 20 --runs 1 --max-tokens 400`. Then scale up. `--max-tokens` caps output per call (including hidden reasoning); if too low the reply is empty and is logged as FAILED, never guessed.
