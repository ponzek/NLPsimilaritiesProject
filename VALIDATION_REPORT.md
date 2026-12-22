# Before-and-After Scientific Validation Report

**Baseline Snapshot:** Git tag `v0-audit-baseline` (`baseline/original`)  
**Corrected Branch:** `fix/audit-remediation` (Phases 1–3; Phase 4 not implemented)  
**Machine-Readable Results:** [samples/validation-comparison.json](samples/validation-comparison.json)  
**Preserved Baseline Metrics:** [samples/metrics-baseline.json](samples/metrics-baseline.json)

---

## 1. Methodology & Safeguards

- Both `v0-audit-baseline` (exported via `git archive` into an isolated temp directory) and `fix/audit-remediation` were executed in separate clean subprocesses using the same Python `3.13.5` `.venv` and pinned `all-MiniLM-L6-v2` weights (`c9745ed1d9f207416be6d2e6f8de32d1f16199bf`).
- Original evaluation datasets ([samples/pairs.csv](samples/pairs.csv) and `paws.csv`) were **not modified**, and no thresholds were tuned on held-out test splits.
- Wall-clock runtimes were measured in uninstrumented warm passes; memory consumption (`tracemalloc` peak Python allocations and `psutil` process RSS / RSS delta) was measured in separate dedicated passes so allocation tracing did not distort timings.

---

## 2. Pairwise Text-Reuse & Paraphrase Benchmarks (Held-Out Test Splits)

Because Phase 4 (semantic model upgrade / cross-encoder reranking) was **not approved**, `all-MiniLM-L6-v2` embeddings and the validation-calibrated cutoffs (`0.63` on `samples/pairs.csv`; `0.99` on `paws.csv`) are unchanged. The corrected `evaluate.py` adds **FNR**, **95% Wilson score confidence intervals**, **ROC-AUC**, and **PR-AUC** to expose statistical uncertainty.

### 2.1 Synthetic Benchmark ([samples/pairs.csv](samples/pairs.csv), Test $N = 6$: 3 Pos / 3 Neg)

| Metric | Baseline Exact ($n=8$) | Corrected Exact ($n=8$) | Baseline MiniLM ($t=0.63$) | Corrected MiniLM ($t=0.63$) |
|---|---:|---:|---:|---:|
| Precision | 1.0000 | 1.0000 (95% CI: [0.3424, 1.0000]) | 0.6667 | 0.6667 (95% CI: [0.2077, 0.9385]) |
| Recall | 0.6667 | 0.6667 (95% CI: [0.2077, 0.9385]) | 0.6667 | 0.6667 (95% CI: [0.2077, 0.9385]) |
| F1 | 0.8000 | 0.8000 | 0.6667 | 0.6667 |
| FPR | 0.0000 | 0.0000 | 0.3333 | 0.3333 |
| FNR | 0.3333 | 0.3333 | 0.3333 | 0.3333 |
| Test ROC-AUC / PR-AUC | — | — | Not reported | **0.6667 / 0.7556** |
| Runtime (s) | — | — | 29.9565* | 30.0697* |

*\*Includes cold PyTorch + MiniLM initialization on the first call.*

### 2.2 Public PAWS Adversarial Sample (`paws.csv`, Val $N = 91$, Test $N = 93$: 35 Pos / 58 Neg)

| Metric | Baseline Exact ($n=8$) | Corrected Exact ($n=8$) | Baseline MiniLM ($t=0.99$) | Corrected MiniLM ($t=0.99$) |
|---|---:|---:|---:|---:|
| Precision | 0.4500 | 0.4500 (95% CI: [0.3071, 0.6017]) | 0.4444 | 0.4444 (95% CI: [0.2759, 0.6269]) |
| Recall | 0.5143 | 0.5143 (95% CI: [0.3557, 0.6701]) | 0.3429 | 0.3429 (95% CI: [0.2083, 0.5085]) |
| F1 | 0.4800 | 0.4800 | 0.3871 | 0.3871 |
| FPR | 0.3793 | 0.3793 | 0.2586 | 0.2586 |
| FNR | 0.4857 | 0.4857 | 0.6571 | 0.6571 |
| Val ROC-AUC / PR-AUC | — | — | Not reported | **0.7185 / 0.7333** |
| Test ROC-AUC / PR-AUC | — | — | Not reported | **0.5650 / 0.4829** |
| Runtime (s) | — | — | 4.1681 | 4.2902 |

**Scientific Interpretation:** On `samples/pairs.csv`, the wide 95% Wilson CIs (`[0.2077, 0.9385]`) demonstrate that $N=6$ has virtually no statistical power. On `paws.csv`, MiniLM's test ROC-AUC (`0.5650`) is barely above random chance (`0.50`) because PAWS negatives are word-order/entity swaps with high token overlap that defeat mean-pooled bi-encoders.

---

## 3. End-to-End Document Extraction & Coverage Accuracy

Evaluated on 4 constructed academic manuscript scenarios (all `semantic=True`):
1. `ieee_two_col`: 2-page US Letter IEEE two-column PDF with full-width title, overflowing left-column line, running headers/footers, numbered citation `[1]`, `"I evaluated..."`, `"2024 experiments..."`, and self + external matches.
2. `springer_double_spaced`: 12 pt double-spaced PDF (24 pt leading) with `"100 references were audited..."`, prose `"where n = 100 samples..."`, equations (`alpha = 0.05`, `y = 2.5x + 1.0.`), `Declarations`, `Funding`, and `References`.
3. `latex_manuscript`: `.tex` with `\documentclass[12pt]{article}`, `\usepackage[utf8]{inputenc}`, nested `\begin{cases}` in `\begin{equation}`, inline `$x = 2$`, and `\cite{smith2021}`.
4. `multi_source_overlap`: Overlapping matches from 2 self + external references plus paraphrase/negation pairs.

| Document / Metric | Baseline (`v0-audit-baseline`) | Corrected (`fix/audit-remediation`) |
|---|---:|---:|
| `ieee_two_col` eligible words (truth: `59`) | `49` (`83.05%` acc, **8.30 pp** exact error, false section `"I evaluated thermal drift across six basins."`) | **`59` (`100.00%` acc, 0.00 pp error)** |
| `springer_double_spaced` eligible words (truth: `25`) | `10` (`40.00%` acc, **60.00 pp** exact error — `"100 references..."` hijacked `references`!) | **`25` (`100.00%` acc, 0.00 pp error)** |
| `latex_manuscript` eligible words (truth: `17`) | `22` (`70.59%` acc, **16.04 pp** exact error — leaked `12pt`, `article`, `utf8`, `inputenc`, `gamma`) | **`17` (`100.00%` acc, 0.00 pp error)** |
| `multi_source_overlap` eligible words (truth: `25`) | `25` (`100.00%` acc, `0.00 pp` error) | **`25` (`100.00%` acc, 0.00 pp error)** |
| **Mean word extraction accuracy** | **0.7341 (73.41%)** | **1.0000 (100.00%)** |
| **Exact coverage MAE (pp)** | **21.0861 pp** | **0.0000 pp** |
| Passage checks (`N=11`, 5 pos / 6 neg) P / R / F1 / FPR / FNR | 1.00 / 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 1.00 / 0.00 / 0.00 (95% CI: [0.5655, 1.0000]) |
| Document suite runtime (s) | 1.1337 s | **1.0690 s** |
| Document suite `tracemalloc` peak (MB) | 0.546 MB | 0.556 MB |
| Document suite RSS / RSS delta (MB) | 589.238 MB (`+4.684 MB`) | 585.539 MB (`+1.977 MB`) |

---

## 4. Realistic Corpus Scale Stress Test (6,020 Target Words vs. 98,500 Reference Words)

| Metric | Baseline (`v0-audit-baseline`) | Corrected (`fix/audit-remediation`) |
|---|---:|---:|
| Target / reference words | 6,020 / 98,500 | 6,020 / 98,500 |
| Ingestion time (s) | 5.4541 s | **5.1005 s** |
| Analysis time (s, `semantic=True`) | 3.7143 s | 3.9508 s |
| Total wall-clock runtime (s) | 9.1684 s | **9.0513 s** |
| `tracemalloc` peak Python memory (MB) | 51.877 MB | **51.874 MB** |
| Process RSS / RSS delta (MB) | 663.848 MB (`+34.156 MB`) | **663.324 MB (`+33.961 MB`)** |

**Summary:** Fixing all critical ingestion, citation, equation, and chunking defects reduced exact-coverage MAE on realistic document layouts from **21.09 pp to 0.00 pp** and raised word extraction accuracy from **73.41% to 100.00%**, with **zero runtime or memory penalty** (`9.05 s` vs `9.17 s`, `51.87 MB` peak Python memory). Semantic paraphrase detection accuracy remains unchanged pending future evaluation/approval of Phase 4.
