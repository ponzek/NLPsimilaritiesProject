# Academic Manuscript Similarity Analyzer

A local Streamlit tool for comparing an extended manuscript with earlier publications and selected literature. Review evidence with a subject expert. No percentage establishes misconduct or satisfies a journal policy on its own.

## Windows 11

Use 64-bit Python 3.11+ (tested environment in tested-windows.txt). From this directory in PowerShell run the following. If py cannot find Python, use the absolute path to python.exe with the PowerShell call operator.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m analyzer.model
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open http://127.0.0.1:8501. On the prepared workstation the environment and model already exist. For minimal storage install requirements-core.txt instead, skip the model command and run the same app. Only the full environment needs PyTorch, FAISS and sentence-transformers. Model setup downloads a pinned MiniLM snapshot with one weight file (about 91 MB). After provisioning, analysis works offline. Copy models/ with the project when moving offline. Avoid copying virtual environments. For a matching Windows interpreter use pip install -r tested-windows.txt to replay the tested dependency versions.

## First comparison

1. Select **Try the synthetic example**, then **Analyze manuscripts**. Or upload the journal draft as target and conference paper plus other sources as references. Enter reliable titles, authors, DOIs and scope. Check **Self** for your publications. The tool never infers identity from surnames.
2. Review exclusions and set a screening threshold (default 25%, entirely user-defined). The default 0.80 cosine filter is exploratory. Inspect before and after, including eligible word counts and sections. Changes to input settings require a fresh analysis.
3. Inspect paired excerpts by source or method. Exact values are word counts. MinHash reports estimated Jaccard and other sentence methods report cosine. Use the page and character spans to check the originals. A citation cue calls for checking attribution and quotation boundaries.
4. Prepare HTML, PDF, JSON or CSV under Reports. Exports include both stages and all matches regardless of display filters. CSV stores evidence and metadata as JSON fields with offsets. JSON stores the full numeric results. HTML and PDF highlight excerpts in color. Downloads contain sensitive text. Clear the session and close the server when finished.

### Optional public literature

Enter a public title, keywords, abstract terms or bare DOI. Consent is required per form submission. The submitted string goes to [OpenAlex](https://developers.openalex.org/), [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) and [Semantic Scholar](https://api.semanticscholar.org/api-docs/graph). Never paste confidential text. Set OPENALEX_API_KEY and S2_API_KEY in the process environment if needed. Provider availability, authentication and rate limits vary. Up to five records per service are requested and merged by DOI or exact folded title when absent. Search results are metadata until you add an abstract or explicitly request a provider-designated OA PDF. That request contacts the displayed third-party host and any accepted redirects. Check the license and source identity. Maximum remote PDF size is 25 MB. No login, paywall bypass or proprietary index access. Supply a lawful local copy when extraction or access fails.

### Privacy and deployment

Run only on a trusted local machine with trusted documents and links. The server binds to loopback and Streamlit usage statistics are disabled. No application database on disk, submitted documents, query history or saved reports are created by default. SQLite metadata is in memory. Streamlit sessions, browser downloads, OS swap, error logs and crash dumps can retain data outside this guarantee. Clear session releases application references, without secure memory erasure. The model cache contains weights only. Keep the app private. URL checks are defense in depth, not a sandbox for malicious PDFs, redirects or DNS changes.

Docker with a CPU build and host-only port binding

~~~sh
docker build -t manuscript-local .
docker run --rm -p 127.0.0.1:8501:8501 manuscript-local
~~~

Add --build-arg SEMANTIC=0 to docker build for the smaller lexical image. Inspect dependency licenses, including PyMuPDF, before distributing.

For Google Colab use only public samples or approved data. Hosted runtimes send files to a third party. Copy the project source into the runtime and change directory to its root. Run %pip install -r requirements.txt then !python -m analyzer.model and open methodology.ipynb or execute !python evaluate.py --semantic. Restart the runtime if already imported scientific libraries change. Local Jupyter users can install jupyterlab separately. No public tunnel is required.

## Measurement protocol

- PDF text lines are ordered using a midpoint column heuristic and full-width separators. DOCX uses paragraphs, tables and explicit or rendered breaks. TXT and TeX use UTF-8 and form-feed pages. Page 1 is a logical page where pagination is unavailable. Offsets are zero-based half-open Python Unicode indices in extracted text, not original file bytes. JSON includes SHA-256 of extracted strings. Use analyzer.ingest.read(name, bytes).text to reproduce coordinates.
- Headings label sections and are omitted in both stages. Case folding, Unicode compatibility decomposition, removal of combining marks, punctuation splitting, whitespace normalization and line-break dehyphenation yield word positions. Numbers including citation numbers count. Repeated marginal lines, display equations, references and acknowledgments use heuristics. Excluded words break runs. Results before exclusions still reflect extraction and normalization.
- For each reference a suffix automaton finds the longest contiguous sequence and maximal normalized runs covering all shared n-grams (5–15). One witness suffices for each run. Exact percentage = 100 × union of matched eligible target positions divided by eligible target positions. Self and external use separate unions, each with the same denominator. Section percentages use eligible words in that section. No eligible words yields N/A.
- Offline NLTK Punkt splits within extracted paragraphs. Chunks hold 3–120 words. TF-IDF fits eligible chunks jointly using words and bigrams, retaining the best source chunk per target and source at cosine ≥0.45. Seeded 64-permutation MinHash LSH retrieves bigram candidates with estimated Jaccard ≥0.5. Approximate retrieval can miss matches.
- Optional MiniLM uses normalized CPU embeddings with FAISS IndexFlatIP per source. The histogram shows each target chunk's best available cosine. Mean source cosine includes all eligible target chunks. A semantic hit lacking a shared n-gram and with different normalized wording is a possible paraphrase. These methods can describe the same evidence repeatedly. Only exact positions affect coverage.
- Review accents, non-English text, scientific notation, equations, LaTeX macros, unusual headings, repeated boilerplate, figures, tables, scanned pages and complex columns manually. No OCR or TeX compilation. Short or repeated lines can be misclassified. Page breaks and headings may be imperfect. MiniLM may truncate subwords and confuse negation, technical terms and reordered roles. Citation patterns within 100 characters can include neighboring material or miss indirect attribution. Unchecked authorship and incomplete corpora bias the results. No equivalence to Turnitin or iThenticate.

## Validation

~~~powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python evaluate.py --semantic
.\.venv\Scripts\python fetch_paws.py
.\.venv\Scripts\python evaluate.py --pairs paws.csv --semantic
.\.venv\Scripts\python evaluate.py --pan C:\data\pan13-text-alignment
~~~

See samples/metrics.json for recorded metrics. Synthetic labels mean textual or semantic reuse, including a properly cited quote, independent of misconduct. For custom CSV use the samples/pairs.csv schema, UTF-8, one 3–120 word chunk per side and independent validation/test groups containing both binary labels. Calibration maximizes validation F1 over 0 to 1 in 0.01 increments, choosing the highest tied cutoff. Enter the resulting cutoff in the sidebar only if appropriate for your task. Pair classification does not validate end-to-end retrieval. Review false positives and select operating points on representative, independently annotated data before production use.

[PAWS](https://huggingface.co/datasets/google-research-datasets/paws) is an adversarial paraphrase stress test. The explicit fetch script requests the first 100 labeled_final rows per split and retains single-chunk pairs. This convenience sample is biased toward high lexical overlap. PAWS negatives can genuinely share long verbatim spans. Exact matching measures overlap and does not infer meaning.

[ PAN 2013 Text Alignment ](https://pan.webis.de/clef13/pan13-web/text-alignment.html) requires separately obtained corpus files. Point --pan at extracted pair XML and matching suspicious-document*.txt and source-document*.txt files. The adapter evaluates annotated pairs using micro target-character precision, recall, F1 and false-positive rate for exact runs. It is not the official plagdet metric. Only the fixture was exercised unless explicitly documented. Keep different corpus splits in separate roots.

Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), false positive rate = FP/(FP+TN). Undefined denominators return zero. No test result is a journal acceptance prediction.
