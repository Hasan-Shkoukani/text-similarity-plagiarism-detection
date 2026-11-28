n = 300 pairs (class counts: {'unrelated': 100, 'paraphrased': 100, 'plagiarized': 100}); no human row (humans rated a 20-pair subset)

### Macro-averaged metrics, n=300, 95% bootstrap CI (1000 resamples)

| method | precision | recall | f1 | accuracy |
|---|---|---|---|---|
| tfidf | 0.844 [0.801, 0.884] | 0.847 [0.806, 0.885] | 0.844 [0.800, 0.884] | 0.847 [0.803, 0.887] |
| word2vec | 0.678 [0.627, 0.728] | 0.673 [0.622, 0.719] | 0.667 [0.615, 0.715] | 0.673 [0.623, 0.723] |
| bert | 0.739 [0.693, 0.786] | 0.740 [0.692, 0.785] | 0.738 [0.689, 0.783] | 0.740 [0.690, 0.787] |
| sbert | 0.823 [0.776, 0.866] | 0.827 [0.782, 0.867] | 0.823 [0.775, 0.864] | 0.827 [0.780, 0.870] |
| GPT (majority of 3 runs) | 0.825 [0.788, 0.860] | 0.730 [0.705, 0.755] | 0.672 [0.618, 0.717] | 0.730 [0.677, 0.777] |
| Claude haiku | 0.951 [0.928, 0.972] | 0.943 [0.919, 0.967] | 0.943 [0.914, 0.968] | 0.943 [0.917, 0.967] |
| Claude sonnet | 0.951 [0.929, 0.971] | 0.943 [0.920, 0.966] | 0.943 [0.915, 0.967] | 0.943 [0.917, 0.967] |
| Claude opus | 0.970 [0.950, 0.986] | 0.967 [0.944, 0.985] | 0.967 [0.944, 0.984] | 0.967 [0.943, 0.983] |
| Claude fable | 0.981 [0.965, 0.994] | 0.980 [0.963, 0.994] | 0.980 [0.963, 0.994] | 0.980 [0.963, 0.993] |

### Per-class (one-vs-rest) precision / recall / F1

| method | class | precision | recall | f1 |
|---|---|---|---|---|
| tfidf | unrelated | 0.888 | 0.95 | 0.918 |
| tfidf | paraphrased | 0.8 | 0.72 | 0.758 |
| tfidf | plagiarized | 0.845 | 0.87 | 0.857 |
| word2vec | unrelated | 0.711 | 0.91 | 0.798 |
| word2vec | paraphrased | 0.521 | 0.5 | 0.51 |
| word2vec | plagiarized | 0.803 | 0.61 | 0.693 |
| bert | unrelated | 0.723 | 0.81 | 0.764 |
| bert | paraphrased | 0.62 | 0.57 | 0.594 |
| bert | plagiarized | 0.875 | 0.84 | 0.857 |
| sbert | unrelated | 0.862 | 0.94 | 0.9 |
| sbert | paraphrased | 0.779 | 0.67 | 0.72 |
| sbert | plagiarized | 0.829 | 0.87 | 0.849 |
| GPT (majority of 3 runs) | unrelated | 0.8 | 1.0 | 0.889 |
| GPT (majority of 3 runs) | paraphrased | 1.0 | 0.19 | 0.319 |
| GPT (majority of 3 runs) | plagiarized | 0.676 | 1.0 | 0.806 |
| Claude haiku | unrelated | 0.862 | 1.0 | 0.926 |
| Claude haiku | paraphrased | 1.0 | 0.83 | 0.907 |
| Claude haiku | plagiarized | 0.99 | 1.0 | 0.995 |
| Claude sonnet | unrelated | 0.862 | 1.0 | 0.926 |
| Claude sonnet | paraphrased | 1.0 | 0.83 | 0.907 |
| Claude sonnet | plagiarized | 0.99 | 1.0 | 0.995 |
| Claude opus | unrelated | 0.909 | 1.0 | 0.952 |
| Claude opus | paraphrased | 1.0 | 0.9 | 0.947 |
| Claude opus | plagiarized | 1.0 | 1.0 | 1.0 |
| Claude fable | unrelated | 0.952 | 1.0 | 0.976 |
| Claude fable | paraphrased | 1.0 | 0.94 | 0.969 |
| Claude fable | plagiarized | 0.99 | 1.0 | 0.995 |

### Confusion matrices (rows = gold, columns = predicted)

**tfidf**

|  | pred unrelated | pred paraphrased | pred plagiarized |
|---|---|---|---|
| gold unrelated | 95 | 5 | 0 |
| gold paraphrased | 12 | 72 | 16 |
| gold plagiarized | 0 | 13 | 87 |

**word2vec**

|  | pred unrelated | pred paraphrased | pred plagiarized |
|---|---|---|---|
| gold unrelated | 91 | 9 | 0 |
| gold paraphrased | 35 | 50 | 15 |
| gold plagiarized | 2 | 37 | 61 |

**bert**

|  | pred unrelated | pred paraphrased | pred plagiarized |
|---|---|---|---|
| gold unrelated | 81 | 19 | 0 |
| gold paraphrased | 31 | 57 | 12 |
| gold plagiarized | 0 | 16 | 84 |

**sbert**

|  | pred unrelated | pred paraphrased | pred plagiarized |
|---|---|---|---|
| gold unrelated | 94 | 6 | 0 |
| gold paraphrased | 15 | 67 | 18 |
| gold plagiarized | 0 | 13 | 87 |

**GPT (majority of 3 runs)**

|  | pred unrelated | pred paraphrased | pred plagiarized | pred invalid/FAILED |
|---|---|---|---|---|
| gold unrelated | 100 | 0 | 0 | 0 |
| gold paraphrased | 25 | 19 | 48 | 8 |
| gold plagiarized | 0 | 0 | 100 | 0 |

**Claude haiku**

|  | pred unrelated | pred paraphrased | pred plagiarized |
|---|---|---|---|
| gold unrelated | 100 | 0 | 0 |
| gold paraphrased | 16 | 83 | 1 |
| gold plagiarized | 0 | 0 | 100 |

**Claude sonnet**

|  | pred unrelated | pred paraphrased | pred plagiarized |
|---|---|---|---|
| gold unrelated | 100 | 0 | 0 |
| gold paraphrased | 16 | 83 | 1 |
| gold plagiarized | 0 | 0 | 100 |

**Claude opus**

|  | pred unrelated | pred paraphrased | pred plagiarized |
|---|---|---|---|
| gold unrelated | 100 | 0 | 0 |
| gold paraphrased | 10 | 90 | 0 |
| gold plagiarized | 0 | 0 | 100 |

**Claude fable**

|  | pred unrelated | pred paraphrased | pred plagiarized |
|---|---|---|---|
| gold unrelated | 100 | 0 | 0 |
| gold paraphrased | 5 | 94 | 1 |
| gold plagiarized | 0 | 0 | 100 |

### Hardware (for captioning embedding_timing.csv)
- platform: Linux-7.1.5+kali-amd64-x86_64-with-glibc2.43
- processor: n/a
- GPU used: False (torch.cuda.is_available())

| method | total_s | avg_ms_per_pair |
|---|---|---|
| tfidf | 0.85 | 2.83 |
| word2vec | 454.79 | 1515.98 |
| bert | 186.39 | 621.31 |
| sbert | 14.8 | 49.34 |
