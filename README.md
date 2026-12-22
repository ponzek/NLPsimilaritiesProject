# Academic Manuscript Similarity Analyzer

A local Streamlit tool for comparing an extended manuscript with earlier publications and selected literature. Review evidence with a subject expert. No percentage establishes misconduct or satisfies a journal policy on its own.

## Windows 11

Use 64-bit Python 3.11+ (tested environment in [tested-windows.txt](tested-windows.txt); baseline snapshot in [baseline-dependencies.txt](baseline-dependencies.txt)). From this directory in PowerShell run the following. If `py` cannot find Python, use the absolute path to `python.exe` with the PowerShell call operator.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m analyzer.model
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open `http://127.0.0.1:8501`. On the prepared workstation the environment and model already exist. For minimal storage install `requirements-core.txt` instead, skip the model command and run the same app. Only the full environment needs PyTorch, FAISS and sentence-transformers. Model setup downloads a pinned MiniLM snapshot with one weight file (about 91 MB). After provisioning, analysis works offline. Copy `models/` with the project when moving offline. Avoid copying virtual environments. For a matching Windows interpreter use `pip install -r tested-windows.txt` to replay the tested dependency versions.

## First comparison

1. Select **Try the synthetic example**, then **Analyze manuscripts**. Or upload the journal draft as target and conference paper plus other sources as references. Enter reliable titles, authors, DOIs and scope. Check **Self** for your publications. The tool never infers identity from surnames.
2. Review exclusions and set a screening threshold (default 25%, entirely user-defined). The default 0.80 cosine filter is exploratory. Inspect before and after, including eligible word counts and sections. Changes to input settings require a fresh analysis.
3. Inspect paired excerpts by source or method. Exact values are word counts. MinHash reports estimated Jaccard and other sentence methods report cosine. Use the page and character spans to check the originals. A citation cue calls for checking attribution and quotation boundaries.
4. Prepare HTML, PDF, JSON or CSV under Reports. Exports include both stages and all matches regardless of display filters. CSV stores evidence and metadata as JSON fields with offsets. JSON stores the full numeric results. HTML and PDF highlight excerpts in color. Downloads contain sensitive text. Clear the session and close the server when finished.

### Optional public literature

Enter a public title, keywords, abstract terms or DOI (bare `10.xxxx/...`, `doi:...`, or `https://doi.org/...`). **Consent resets on every form submission.** The submitted string goes to [OpenAlex](https://developers.openalex.org/), [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/), [Semantic Scholar](https://api.semanticscholar.org/api-docs/graph/), and optionally [Europe PMC](https://europepmc.org/RestfulWebService) when selected. Never paste confidential text. Set `OPENALEX_API_KEY`, `S2_API_KEY`, and optionally `CONTACT_EMAIL` (for a polite `User-Agent`) in the process environment if needed. Provider availability, authentication and rate limits vary; transient HTTP 429/5xx responses are retried briefly with backoff and Semantic Scholar HTTP 404 DOI lookups are treated as empty results. Up to five records per service are requested and merged by normalized DOI or normalized alphanumeric title when DOI is missing. Search results are metadata until you add an abstract or explicitly request a provider-designated OA PDF. That request contacts the displayed third-party host and up to six HTTPS redirects. Check the license and source identity. Maximum remote PDF size is 25 MB and maximum page count is 250 pages. No login, paywall bypass or proprietary index access. Supply a lawful local copy when extraction or access fails.

### Privacy and deployment

Run only on a trusted local machine with trusted documents and links. The server binds to loopback and Streamlit usage statistics are disabled. No application database on disk, submitted documents, query history or saved reports are created by default. SQLite metadata is in memory. Streamlit sessions, browser downloads, OS swap, error logs and crash dumps can retain data outside this guarantee. Clear session releases application references, without secure memory erasure. The model cache contains weights only. Keep the app private. URL checks are defense in depth, not a sandbox for malicious PDFs, redirects or DNS changes.

Docker with a CPU build and host-only port binding:

~~~sh
docker build -t manuscript-local .
docker run --rm -p 127.0.0.1:8501:8501 manuscript-local
~~~

Add `--build-arg SEMANTIC=0` to `docker build` for the smaller lexical image. Inspect dependency licenses, including PyMuPDF (AGPL-3.0), before distributing.

For Google Colab use only public samples or approved data. Hosted runtimes send files to a third party. Copy the project source into the runtime and change directory to its root. Run `%pip install -r requirements.txt` then `!python -m analyzer.model` and open `methodology.ipynb` or execute `!python evaluate.py --semantic`. Restart the runtime if already imported scientific libraries change. Local Jupyter users can install `jupyterlab` separately. No public tunnel is required.

## Measurement protocol

- **PDF extraction**: `pdf_lines()` splits merged multi-column spans across large horizontal gaps, adaptively detects two-column gutters (`0.35W–0.65W`) via vertical line overlap, isolates full-width separators only when no parallel column lines overlap vertically, and detects paragraph boundaries relative to each column's adaptive median inter-line spacing (supporting double-spaced 12 pt review manuscripts). DOCX uses paragraphs, tables and explicit or rendered breaks. TXT and TeX use UTF-8 and form-feed pages. Page 1 is a logical page where pagination is unavailable. Offsets are zero-based half-open Python Unicode indices in extracted text, not original file bytes. JSON includes SHA-256 of extracted strings. Use `analyzer.ingest.read(name, bytes).text` to reproduce coordinates.
- **Section & exclusion classification**: Canonical headings, explicit LaTeX `\section`/`\subsection` or DOCX `#` headings, and strict numbered/uppercase Roman-numeral headings (outside `references`) label sections and are omitted in both stages without silently dropping prose beginning with `"I "`, years, or numbers. Case folding, Unicode compatibility decomposition, removal of combining marks, punctuation splitting, whitespace normalization and line-break dehyphenation yield word positions. Excludable kinds (`KINDS`) are `references`, `acknowledgments`, `declarations` (Springer/journal back matter such as Declarations, Funding, Competing Interests, Ethics Approval, Data/Code Availability, Author Contributions), `equations` (including nested LaTeX display math and standalone display equations), `citations` (numeric `[1]`, `[1, 2]` and author-year `(Author, 2020)` spans), `headers`, and `footers`. Excluded words break exact runs.
- **Exact coverage**: For each reference a suffix automaton finds the longest contiguous sequence and maximal normalized runs covering all shared n-grams (5–15). One witness suffices for each run. `Exact percentage = 100 × union of matched eligible target positions divided by eligible target positions`. Self and external use separate unions, each with the same denominator. Section percentages use eligible words in that section. No eligible words yields `N/A`.
- **Lexical & semantic chunking**: Offline NLTK Punkt splits within extracted paragraphs without breaking sentences across inline math or inline citations. Eligible words per sentence are chunked to at most 100 words and (in semantic mode) split below 240 WordPiece tokens so MiniLM (`max_seq_length=256`) does not silently truncate long technical sentences. TF-IDF fits eligible chunks jointly using words and bigrams, retaining the best source chunk per target and source at cosine `>= 0.45`. Seeded 64-permutation MinHash LSH retrieves bigram candidates with estimated Jaccard `>= 0.5`.
- **Semantic similarity**: Optional MiniLM (`all-MiniLM-L6-v2`) uses normalized CPU embeddings with FAISS `IndexFlatIP` per source (clamped to `[-1, 1]`). The histogram shows each target chunk's best available cosine. Mean source cosine includes all eligible target chunks. A semantic hit is labeled `"Possible paraphrase"` only when it lacks a shared n-gram `< n`, differs from the source string, has `>= 5` tokens per side, and has `< 0.85` token containment overlap. Only exact positions affect coverage.
- **Manual review caveats**: Review accents, non-English text, scientific notation, equations, LaTeX macros, unusual headings, repeated boilerplate, figures, tables, scanned pages and complex columns manually. No OCR or TeX compilation. MiniLM can confuse negation, antonyms, and reordered roles (`"increased"` vs `"decreased"`). Citation cues are scoped to the enclosing paragraph/sentence, yet indirect attribution still requires human judgment. Unchecked authorship and incomplete corpora bias results. No equivalence to Turnitin or iThenticate.

## Validation

~~~powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python evaluate.py --semantic
.\.venv\Scripts\python fetch_paws.py
.\.venv\Scripts\python evaluate.py --pairs paws.csv --semantic
.\.venv\Scripts\python evaluate.py --pan C:\data\pan13-text-alignment
~~~

See [samples/metrics-baseline.json](samples/metrics-baseline.json), [samples/validation-comparison.json](samples/validation-comparison.json), and [VALIDATION_REPORT.md](VALIDATION_REPORT.md) for measured baseline and post-remediation evaluations. Synthetic labels mean textual or semantic reuse, including a properly cited quote, independent of misconduct. `evaluate.py` reports precision, recall, F1, false-positive rate, false-negative rate, 95% Wilson confidence intervals, ROC-AUC, and PR-AUC. Calibration maximizes validation F1 over 0 to 1 in 0.01 increments, choosing the highest tied cutoff without ever touching test data. Pair classification does not validate end-to-end retrieval; use `evaluate_documents()` for document-level ingestion and exact-coverage verification.

[PAWS](https://huggingface.co/datasets/google-research-datasets/paws) is an adversarial word-scrambling stress test where MiniLM achieves near-chance ROC-AUC (`0.565` on the 93-pair test split) and is **not** a representative calibration benchmark for academic text reuse.

[PAN 2013 Text Alignment](https://pan.webis.de/clef13/pan13-web/text-alignment.html) requires separately obtained corpus files. Point `--pan` at extracted pair XML and matching `suspicious-document*.txt` and `source-document*.txt` files (parsed safely with `defusedxml`). Pass `--semantic` to include semantic hits alongside exact runs; the adapter reports micro target-character precision, recall, F1, FPR, FNR, `granularity`, and `plagdet`.

Precision = `TP/(TP+FP)`, recall = `TP/(TP+FN)`, F1 = `2TP/(2TP+FP+FN)`, FPR = `FP/(FP+TN)`, FNR = `FN/(FN+TP)`. Undefined denominators return zero. No test result is a journal acceptance prediction.
