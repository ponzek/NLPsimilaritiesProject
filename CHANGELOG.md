# Audit Remediation Change Log (Phases 1–3)

Baseline preserved at local Git branch `baseline/original` and tag `v0-audit-baseline`.  
All fixes below are implemented on branch `fix/audit-remediation` (Phase 4 semantic model replacement excluded by user directive).

## Critical Defects Fixed

- **C1 — Silent prose deletion & `references` section hijacking** ([analyzer/ingest.py](analyzer/ingest.py)):
  - Replaced permissive case-insensitive `HEADING` regex with strict three-path classification (`CANONICAL_HEADING`, explicit LaTeX/Markdown headings, and `NUMBERED_PREFIX` gated by uppercase title start, `<= 10` words, no trailing sentence punctuation, and `base != "references"`).
  - Sentences beginning with `"I "`, `"I.e."`, years (`"2024 experiments..."`), numbers (`"100 references..."`, `"50 patients..."`), or surnames (`"Li et al."`) are never deleted and never trigger `base = "references"`.
  - Bibliography entries such as `Li X (2021)` remain isolated in `references`; canonical post-bibliography headings (e.g., `Appendix A`) cleanly exit `references`.
  - Added `declarations` exclusion kind covering Springer back-matter (`Declarations`, `Funding`, `Competing Interests`, `Conflict of Interest`, `Ethics Approval`, `Data Availability`, `Code Availability`, `Author Contributions`, `Supplementary Information`).
  - **Regression tests:** `test_springer_single_column_and_declarations`, `test_sentences_with_numbers_years_and_first_person_i`, `test_roman_numeral_headings_and_bibliography_isolation`.

- **C2 — Double-spaced PDF paragraph shattering** ([analyzer/ingest.py](analyzer/ingest.py)):
  - Replaced hardcoded `y > previous + 7` break heuristic in `pdf_lines()` with adaptive per-column median line height and `normal_gap` estimation. Double-spaced 12 pt review manuscripts (`24 pt` leading) reconstruct contiguous paragraphs and preserve cross-line hyphenation (`inter-\nnational`).
  - **Regression test:** `test_double_spaced_pdf_paragraph_reconstruction`.

- **C3 — IEEE two-column PDF column interleaving** ([analyzer/ingest.py](analyzer/ingest.py)):
  - Added `_split_line_segments()` to separate PyMuPDF merged spans across horizontal column gaps `> max(1.4 * size, 12.0)`.
  - Replaced fixed `page.rect.width / 2 ± 2` check with adaptive gutter search (`[0.35W, 0.65W]` maximizing vertical left/right overlap minus crossings) and strict `is_separator()` requiring zero vertically overlapping neighbor lines plus centered or deep-right span extent.
  - **Regression test:** `test_ieee_two_column_pdf_with_overflow_and_asymmetric_gutter`.

## High-Priority Defects Fixed

- **H1 — Evaluation rigor, XML safety & PAN adapter** ([evaluate.py](evaluate.py), [requirements-core.txt](requirements-core.txt)):
  - Switched XML parsing from `xml.etree.ElementTree` to `defusedxml.ElementTree` (added `defusedxml>=0.7,<1` to `requirements-core.txt`).
  - Added `false_negative_rate`, 95% Wilson confidence intervals (`precision_ci95`, `recall_ci95`), `roc_auc`, and `pr_auc` to `evaluate()`.
  - Fixed PAN source matching (`source-document00001` vs `source-document000010` collision) via `<feature source_reference>` / exact stem match, added optional semantic PAN evaluation, `granularity`, and official `plagdet`.
  - Added `evaluate_documents()` for end-to-end `analyze()` accuracy, runtime, and memory benchmarking.
  - **Regression test:** `test_pan_disambiguation_and_plagdet`.

- **H2 — Uncalibrated/undocumented thresholds & corpus-local caveats** ([README.md](README.md), [VALIDATION_REPORT.md](VALIDATION_REPORT.md), [app.py](app.py)):
  - Documented exact uncertainty bounds and AUC metrics on `samples/pairs.csv` and `paws.csv`; preserved baseline cutoffs without tuning on held-out test sets; added prominent banner warning in `app.py` when `Abstract only` references are included.

- **H3 — Citation bleed, tokenized citations, equations & LaTeX macros** ([analyzer/ingest.py](analyzer/ingest.py), [analyzer/engine.py](analyzer/engine.py)):
  - Added `citations` to `KINDS` (excluding numeric `[1]`, `[1, 2]` and author-year `(Smith et al., 2020)` spans from eligible word counts and match text).
  - Scoped `passage()` `CITE.search` window to the target/reference paragraph boundary (`_paragraph_bounds()`), eliminating cross-section citation bleed (e.g., `Introduction` in `journal.txt`).
  - Fixed display equation stack tracking (`gather`, `multline`, nested `\begin{cases}`), `_is_display_equation()` (allows decimals/trailing period while rejecting prose like `"where n = 100 samples..."`), LaTeX optional arguments (`\documentclass[12pt]{article}`, `\includegraphics[width=\linewidth]{fig1.pdf}`), and sentence-preserving inline math/citation tagging.
  - **Regression tests:** `test_equations_and_latex_macros`, `test_citations_exclusion_and_paragraph_scope`, `test_demo`, `test_exports`, `test_dashboard`.

- **H4 — Academic API failures, null crashes & deduplication** ([analyzer/search.py](analyzer/search.py)):
  - Added polite `User-Agent` (with optional `CONTACT_EMAIL`), exponential-backoff retries on HTTP `429`/`5xx`, `404` DOI handling on Semantic Scholar (empty result rather than provider failure), and `normalize_doi()` for `https://doi.org/` / `doi:` prefixes.
  - Added null-safe author/title parsing for OpenAlex, Crossref, and Semantic Scholar, two-key SQLite deduplication (`doi_key` OR normalized `title_key`) with author backfill and deduplicated `origin`, OpenAlex `locations[]` + arXiv PDF derivation, Crossref `link[]` PDF check, and optional `Europe PMC` provider.
  - **Regression test:** `test_search_null_fields_dedup_and_404_429`.

## Medium & Low-Priority Defects Fixed

- **M1 — False `"Possible paraphrase"` on short verbatim matches** ([analyzer/engine.py](analyzer/engine.py)):
  - Required token-set containment `< 0.85` and `>= 5` tokens on both chunks before labeling `"Possible paraphrase"`.
- **M2 — Silent MiniLM token truncation** ([analyzer/engine.py](analyzer/engine.py)):
  - Added `_split_by_tokens()` (`max_words=100`, `max_tokens=240` WordPiece tokens) so long technical sentences split cleanly without truncating inside `all-MiniLM-L6-v2` (`max_seq_length=256`).
  - **Regression test:** `test_semantic_token_splitting_and_paraphrase_label`.
- **M3 — Per-search consent persistence** ([app.py](app.py)):
  - Rotated search form/checkbox keys on every submission so consent resets to `False` per query.
  - **Regression test:** `test_consent_resets_per_submission`.
- **M4 / M5 — Remote PDF safeguards & API redirects** ([analyzer/search.py](analyzer/search.py), [app.py](app.py)):
  - Allowed safe API redirects, increased download redirect hop limit to 6, added PyMuPDF `max_pages=250` cap and explicit error messages surfaced in the UI.
  - **Regression test:** `test_download_safeguards`.
- **L4 — Cosine clamping** ([analyzer/engine.py](analyzer/engine.py)):
  - Clamped FAISS `IndexFlatIP` scores to `[-1.0, 1.0]`.
- **Additional Windows Runtime Fix — `faiss` DLL load order** ([analyzer/\_\_init\_\_.py](analyzer/__init__.py), [analyzer/model.py](analyzer/model.py), [analyzer/engine.py](analyzer/engine.py), [tests/test_analyzer.py](tests/test_analyzer.py)):
  - Preloaded `faiss` prior to `pymupdf`/`onnxruntime`/`torch` to prevent Windows `0xc0000008` (`STATUS_INVALID_HANDLE`) fatal exceptions in `swigfaiss.py` when `faiss` initializes after other native DLLs.

## Post-Audit Phase A Extraction Refinements

- **Mixed-layout single-column Springer PDF handling, wrapped headings & DOI unwrapping** ([analyzer/ingest.py](analyzer/ingest.py), [tests/test_analyzer.py](tests/test_analyzer.py)):
  - Prevented false two-column detection on single-column pages containing tables, equations, or justified URLs by requiring `cross <= 0.30 * len(lines)`, `(len(left) + len(right)) >= 2 * cross`, and persistent column-margin alignment (`>= 3` lines within `25 pt` on each side).
  - Tightened `_split_line_segments()` horizontal gap threshold to `max(1.8 * size, 18.0)` so stretched justified prose/URLs stay intact while overflowing two-column lines stay separated.
  - Added wrapped multi-line section heading reconstruction and rejected all-lowercase standalone `CANONICAL_HEADING` false positives (e.g., wrapped `"experiment"`/`"results"` tokens inside justified back matter).
  - Added `Statements and Declarations` and `Use of Artificial Intelligence Tools` under `declarations`.
  - Added `extract_dois()` to unwrap DOIs split across PDF line/blank-line breaks after `/`, `-`, and `.`.
  - **Regression tests:** `test_single_column_springer_mixed_layout_url_and_ai_disclosure`, `test_wrapped_heading_reconstruction_and_doi_unwrapping` (26/26 tests passing standalone with `-p no:faulthandler`).
