300 pairs common to all 9 methods

**Macro-averaged metrics, 95% bootstrap CI (n=300, 1000 resamples)**

| method | precision | recall | f1 | accuracy |
|---|---|---|---|---|
| tfidf | 0.844 [0.801, 0.884] | 0.847 [0.806, 0.885] | 0.844 [0.800, 0.884] | 0.847 [0.803, 0.887] |
| word2vec | 0.678 [0.627, 0.728] | 0.673 [0.622, 0.719] | 0.667 [0.615, 0.715] | 0.673 [0.623, 0.723] |
| bert | 0.739 [0.693, 0.786] | 0.740 [0.692, 0.785] | 0.738 [0.689, 0.783] | 0.740 [0.690, 0.787] |
| sbert | 0.823 [0.776, 0.866] | 0.827 [0.782, 0.867] | 0.823 [0.775, 0.864] | 0.827 [0.780, 0.870] |
| LLM gpt | 0.825 [0.788, 0.860] | 0.730 [0.705, 0.755] | 0.672 [0.618, 0.717] | 0.730 [0.677, 0.777] |
| LLM claude-haiku | 0.951 [0.928, 0.972] | 0.943 [0.919, 0.967] | 0.943 [0.914, 0.968] | 0.943 [0.917, 0.967] |
| LLM claude-sonnet | 0.951 [0.929, 0.971] | 0.943 [0.920, 0.966] | 0.943 [0.915, 0.967] | 0.943 [0.917, 0.967] |
| LLM claude-opus | 0.970 [0.950, 0.986] | 0.967 [0.944, 0.985] | 0.967 [0.944, 0.984] | 0.967 [0.943, 0.983] |
| LLM claude-fable | 0.981 [0.965, 0.994] | 0.980 [0.963, 0.994] | 0.980 [0.963, 0.994] | 0.980 [0.963, 0.993] |

**Pairwise exact McNemar tests (Holm-adjusted)**

| method_a | method_b | a_only_correct | b_only_correct | p_raw | p_holm |
|---|---|---|---|---|---|
| tfidf | word2vec | 61 | 9 | 0.0 | 0.0 |
| tfidf | bert | 46 | 14 | 0.0 | 0.0006 |
| tfidf | sbert | 19 | 13 | 0.3771 | 1.0 |
| tfidf | LLM gpt | 54 | 19 | 0.0001 | 0.0007 |
| tfidf | LLM claude-haiku | 8 | 37 | 0.0 | 0.0002 |
| tfidf | LLM claude-sonnet | 8 | 37 | 0.0 | 0.0002 |
| tfidf | LLM claude-opus | 3 | 39 | 0.0 | 0.0 |
| tfidf | LLM claude-fable | 1 | 41 | 0.0 | 0.0 |
| word2vec | bert | 28 | 48 | 0.0286 | 0.229 |
| word2vec | sbert | 13 | 59 | 0.0 | 0.0 |
| word2vec | LLM gpt | 38 | 55 | 0.0966 | 0.5537 |
| word2vec | LLM claude-haiku | 2 | 83 | 0.0 | 0.0 |
| word2vec | LLM claude-sonnet | 5 | 86 | 0.0 | 0.0 |
| word2vec | LLM claude-opus | 3 | 91 | 0.0 | 0.0 |
| word2vec | LLM claude-fable | 1 | 93 | 0.0 | 0.0 |
| bert | sbert | 20 | 46 | 0.0019 | 0.0167 |
| bert | LLM gpt | 44 | 41 | 0.8284 | 1.0 |
| bert | LLM claude-haiku | 4 | 65 | 0.0 | 0.0 |
| bert | LLM claude-sonnet | 8 | 69 | 0.0 | 0.0 |
| bert | LLM claude-opus | 4 | 72 | 0.0 | 0.0 |
| bert | LLM claude-fable | 1 | 73 | 0.0 | 0.0 |
| sbert | LLM gpt | 50 | 21 | 0.0008 | 0.0092 |
| sbert | LLM claude-haiku | 5 | 40 | 0.0 | 0.0 |
| sbert | LLM claude-sonnet | 7 | 42 | 0.0 | 0.0 |
| sbert | LLM claude-opus | 3 | 45 | 0.0 | 0.0 |
| sbert | LLM claude-fable | 0 | 46 | 0.0 | 0.0 |
| LLM gpt | LLM claude-haiku | 1 | 65 | 0.0 | 0.0 |
| LLM gpt | LLM claude-sonnet | 1 | 65 | 0.0 | 0.0 |
| LLM gpt | LLM claude-opus | 0 | 71 | 0.0 | 0.0 |
| LLM gpt | LLM claude-fable | 0 | 75 | 0.0 | 0.0 |
| LLM claude-haiku | LLM claude-sonnet | 7 | 7 | 1.0 | 1.0 |
| LLM claude-haiku | LLM claude-opus | 3 | 10 | 0.0923 | 0.5537 |
| LLM claude-haiku | LLM claude-fable | 0 | 11 | 0.001 | 0.0107 |
| LLM claude-sonnet | LLM claude-opus | 1 | 8 | 0.0391 | 0.2734 |
| LLM claude-sonnet | LLM claude-fable | 0 | 11 | 0.001 | 0.0107 |
| LLM claude-opus | LLM claude-fable | 1 | 5 | 0.2188 | 0.875 |
