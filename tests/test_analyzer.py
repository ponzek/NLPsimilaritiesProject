import io
import json
import random
from pathlib import Path
from difflib import SequenceMatcher

try:
    import faiss  # noqa: F401 - load FAISS before pymupdf/torch on Windows
except ImportError:
    pass

import pymupdf
import pytest
from docx import Document
from analyzer.engine import analyze, sentences, sequences
from analyzer.ingest import extract_dois, read
from analyzer.model import ROOT, encoder
from analyzer.reports import export
from analyzer.search import download, normalize_doi, search
from evaluate import evaluate, evaluate_documents, pan


def paper(text, **kw):
    return read("paper.txt", text.encode(), **kw)


def sample():
    return [read(p, (Path("samples") / p).read_bytes(), own=p == "conference.txt")
            for p in ["journal.txt", "conference.txt", "external.txt"]]


def test_demo():
    a, b, c = sample()
    r = analyze(a, [b, c, c])
    assert (r["after"]["matched"], r["after"]["eligible"]) == (19, 26)
    assert (r["before"]["matched"], r["before"]["eligible"]) == (28, 36)
    assert r["after"]["exact"] == 73.0769
    assert r["after"]["self_similarity"] == 38.4615
    assert r["after"]["external"] == 34.6154
    assert r["after"]["sections"]["Methods"] == 100.0
    assert r["after"]["sections"]["Results"] == 0
    intro_hits = [h for h in r["after"]["hits"] if h["target"]["section"] == "Introduction"]
    method_hits = [h for h in r["after"]["hits"] if h["target"]["section"] == "Methods"]
    assert intro_hits and all(not h["target"]["cited"] for h in intro_hits)
    assert method_hits and all(h["target"]["cited"] for h in method_hits)
    assert {"MinHash", "TF-IDF", "Exact words"} <= {h["method"] for h in r["before"]["hits"]}


def test_union():
    p = paper("a b c d e f g h")
    r = analyze(p, [paper("a b c d e f", own=True), paper("c d e f g h")], 5)["after"]
    assert r["exact"] == 100 and r["external"] == r["self_similarity"] == 75


def test_overlapping_multi_source_union():
    p = paper("alpha beta gamma delta epsilon zeta eta theta iota kappa")
    r1 = paper("alpha beta gamma delta epsilon", own=True)
    r2 = paper("gamma delta epsilon zeta eta", own=True)
    r3 = paper("epsilon zeta eta theta iota", own=False)
    res = analyze(p, [r1, r2, r3], n=5)["after"]
    assert res["eligible"] == 10
    assert res["matched"] == 9
    assert res["exact"] == 90.0
    assert res["self_similarity"] == 70.0
    assert res["external"] == 50.0


def test_random_runs():
    rng = random.Random(7)
    for _ in range(150):
        a, b = (rng.choices("abc", k=40) for _ in range(2))
        longest, runs = sequences(a, b, 5)
        assert longest == SequenceMatcher(None, a, b, autojunk=False).find_longest_match().size
        assert all(a[i:i + n] == b[j:j + n] for i, j, n in runs)
        assert {k for i, j, n in runs for k in range(i, i + n)} == {
            k for i in range(len(a) - 4) if "".join(a[i:i + 5]) in "".join(b) for k in range(i, i + 5)
        }


def test_offsets_and_sections():
    p = read(
        "a.tex",
        b"\\section{Methods}\nAn inter-\nnational study % a comment\nuses five remote sensors \\cite{old}.\n\nx = y + z\n\\section{References}\nWork cited here.",
    )
    assert p.words[1].value == "international"
    assert p.text[p.words[1].start:p.words[1].end] == "inter-\nnational"
    assert p.text[p.words[3].start:p.words[3].end] == "uses"
    assert {"Methods", "References"} == {w.section for w in p.words}
    assert {w.kind for w in p.words} == {"", "equations", "references"}
    assert analyze(p, [p], 5)["after"]["eligible"] == 7
    assert analyze(paper("References\nOnly bibliography"), [p])["after"]["exact"] is None


def test_pdf_columns():
    with pymupdf.open() as pdf:
        for _ in range(2):
            page = pdf.new_page()
            page.insert_text((60, 30), "Running head")
            for j in range(4):
                for x, s in [(50, "left"), (350, "right")]:
                    page.insert_text((x, 100 + 15 * j), f"{s} line {j}")
        p = read("sample.pdf", pdf.tobytes())
    assert p.words[-1].page == 2
    assert p.words[0].kind == "headers"
    assert p.text.index("left line 3") < p.text.index("right line 0")


def test_ieee_two_column_pdf_with_overflow_and_asymmetric_gutter():
    with pymupdf.open() as pdf:
        for page_idx in range(2):
            page = pdf.new_page(width=612, height=792)
            page.insert_text((45, 28), "IEEE Transactions Running Header", fontsize=8)
            page.insert_text((110, 60), "Full Width Manuscript Title Spanning Both Columns", fontsize=13)
            # Asymmetric gutter around x=292 (left x=45..272, right x=315..555)
            for j in range(5):
                page.insert_text((45, 110 + 13 * j), f"Left column p{page_idx} line {j} normal.", fontsize=10)
                page.insert_text((315, 110 + 13 * j), f"Right column p{page_idx} line {j} normal.", fontsize=10)
            # Left column line overflowing past mid/gutter (reaches ~310) without colliding into right column
            page.insert_text((45, 110 + 13 * 5), "Left col line_overflowing_past_gutter_x292", fontsize=10)
            page.insert_text((315, 110 + 13 * 5), f"Right column p{page_idx} line 5 parallel.", fontsize=10)
            for j in range(6, 9):
                page.insert_text((45, 110 + 13 * j), f"Left column p{page_idx} line {j} tail.", fontsize=10)
                page.insert_text((315, 110 + 13 * j), f"Right column p{page_idx} line {j} tail.", fontsize=10)
            page.insert_text((295, 760), str(page_idx + 1), fontsize=9)
        p = read("ieee_two_col.pdf", pdf.tobytes())
    assert p.text.index("Full Width Manuscript Title") < p.text.index("Left column p0 line 0")
    assert p.text.index("Left column p0 line 8 tail.") < p.text.index("Right column p0 line 0")
    assert p.text.index("Left col line_overflowing_past_gutter_x292") < p.text.index("Right column p0 line 0")
    assert any(w.kind == "headers" and w.value == "ieee" for w in p.words)
    assert any(w.kind == "footers" and w.value == "1" for w in p.words)


def test_springer_single_column_and_declarations():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        y = 70
        lines = [
            "Abstract",
            "We investigate automated manuscript screening reliability across academic corpora.",
            "1. Introduction",
            "Open access literature continues to grow rapidly across scientific fields.",
            "Acknowledgments",
            "We thank the laboratory staff for technical assistance.",
            "Declarations",
            "Not applicable for this study.",
            "Funding",
            "Supported by Grant 12345.",
            "Competing Interests",
            "The authors declare no competing interests.",
            "Data Availability",
            "All synthetic datasets are included in the repository.",
            "References",
            "1. Smith J (2020) Automated text alignment.",
            "Appendix A: Proofs",
            "Supplementary proof details appear here.",
        ]
        for ln in lines:
            page.insert_text((65, y), ln, fontsize=11)
            y += 18
        p = read("springer.pdf", pdf.tobytes())
    by_sec = {w.section: w.kind for w in p.words}
    assert by_sec["Abstract"] == ""
    assert by_sec["1. Introduction"] == ""
    assert by_sec["Acknowledgments"] == "acknowledgments"
    assert by_sec["Declarations"] == "declarations"
    assert by_sec["Funding"] == "declarations"
    assert by_sec["Competing Interests"] == "declarations"
    assert by_sec["Data Availability"] == "declarations"
    assert by_sec["References"] == "references"
    assert by_sec["Appendix A: Proofs"] == ""
    res = analyze(p, [p], n=5)["after"]
    # Only Abstract + Introduction + Appendix A should be eligible
    assert "Declarations" not in res["sections"]
    assert "References" not in res["sections"]


def test_double_spaced_pdf_paragraph_reconstruction():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        y = 72
        para1 = [
            "1. Introduction",
            "Deep neural networks have achieved remarkable performance across inter-",
            "national scientific domains in recent years. Transformer architectures",
            "enable robust representation learning over structured academic manuscripts.",
        ]
        for ln in para1:
            page.insert_text((72, y), ln, fontsize=12)
            y += 24  # 12pt double-spaced
        y += 18  # extra paragraph gap
        page.insert_text((72, y), "Second paragraph starts cleanly after double spacing.", fontsize=12)
        p = read("double_spaced.pdf", pdf.tobytes())
    intro_words = [w for w in p.words if w.section == "1. Introduction"]
    assert any(w.value == "international" and p.text[w.start:w.end] == "inter-\nnational" for w in intro_words)
    assert len({w.paragraph for w in intro_words}) == 2
    assert len(list(sentences(p))) == 3


def test_sentences_with_numbers_years_and_first_person_i():
    txt = (
        "1. Introduction\n"
        "I evaluated the proposed architecture on three benchmark datasets.\n"
        "I.e., the detector stabilized after warm-up calibration.\n"
        "2024 experiments showed that our method outperforms prior baselines by 12 percent.\n"
        "100 references were audited in this review.\n"
        "50 patients completed the clinical trial without adverse events.\n"
        "Li et al. proposed a similar regularization scheme for sparse graphs.\n"
    )
    p = read("prose.txt", txt.encode())
    kept = [w.value for w in p.words if w.kind == ""]
    for token in ("evaluated", "stabilized", "2024", "100", "50", "li", "regularization"):
        assert token in kept
    assert {w.section for w in p.words} == {"1. Introduction"}


def test_roman_numeral_headings_and_bibliography_isolation():
    txt = (
        "I. INTRODUCTION\n"
        "River ecosystems respond rapidly to thermal fluctuations.\n"
        "II. RELATED WORK\n"
        "Prior monitoring studies examined hourly sensor streams.\n"
        "IV. EXPERIMENTAL RESULTS\n"
        "Dissolved oxygen remained stable across all six stations.\n"
        "References\n"
        "1. Smith J (2020) River sensors.\n"
        "Li X (2021) Hydrological modeling of alpine basins.\n"
        "2. Jones A (2022) Unrelated reference entry.\n"
    )
    p = read("roman.txt", txt.encode())
    assert {"I. INTRODUCTION", "II. RELATED WORK", "IV. EXPERIMENTAL RESULTS", "References"} == {w.section for w in p.words}
    ref_words = [w.value for w in p.words if w.kind == "references"]
    assert "smith" in ref_words and "li" in ref_words and "jones" in ref_words
    assert all(w.kind == "references" for w in p.words if w.section == "References")


def test_equations_and_latex_macros():
    txt = (
        "Methods\n"
        "We set alpha = 0.05 for all hypothesis tests.\n"
        "alpha = 0.05\n"
        "y = 2.5x + 1.0.\n"
        "where n = 100 samples were collected without replacement\n"
    )
    p_txt = read("eqs.txt", txt.encode())
    body_vals = [w.value for w in p_txt.words if w.kind == ""]
    eq_vals = [w.value for w in p_txt.words if w.kind == "equations"]
    assert "where" in body_vals and "replacement" in body_vals and "we" in body_vals
    assert "alpha" in eq_vals and "2" in eq_vals and "5x" in eq_vals

    tex = (
        br"\documentclass[12pt]{article}" + b"\n"
        br"\usepackage[utf8]{inputenc}" + b"\n"
        br"\begin{document}" + b"\n"
        br"\section{Methods}" + b"\n"
        br"We set $x = 2$ for all subjects in the study." + b"\n"
        br"\begin{figure}[htbp]" + b"\n"
        br"\includegraphics[width=\linewidth]{fig1.pdf}" + b"\n"
        br"\caption{Overview of the architecture.}" + b"\n"
        br"\end{figure}" + b"\n"
        br"\begin{equation}" + b"\n"
        br"f(x) = \begin{cases} 1 & x > 0 \\ 0 & x \le 0 \end{cases}" + b"\n"
        br"+ \gamma x" + b"\n"
        br"\end{equation}" + b"\n"
        br"\end{document}"
    )
    p_tex = read("edge.tex", tex)
    kept = [w.value for w in p_tex.words if w.kind == ""]
    for leaked in ("12pt", "article", "utf8", "inputenc", "htbp", "width", "fig1", "pdf", "gamma"):
        assert leaked not in kept
    assert kept == ["we", "set", "for", "all", "subjects", "in", "the", "study", "overview", "of", "the", "architecture"]
    # Inline math keeps sentence unified
    we_sent = next(w.sentence for w in p_tex.words if w.value == "we")
    study_sent = next(w.sentence for w in p_tex.words if w.value == "study")
    assert we_sent == study_sent


def test_citations_exclusion_and_paragraph_scope():
    target_txt = (
        "Introduction\n"
        "River sensors record temperature every hour throughout the winter.\n"
        "Unmatched calibration note closes the introduction cleanly.\n\n"
        "Methods\n"
        "We measured dissolved oxygen at six stations along the river [1, 2].\n"
        "Sampling frequency followed prior protocol (Smith et al., 2020).\n"
    )
    ref_txt = (
        "River sensors record temperature every hour throughout the winter.\n"
        "We measured dissolved oxygen at six stations along the river.\n"
        "Sampling frequency followed prior protocol.\n"
    )
    t = read("target.txt", target_txt.encode())
    r = read("ref.txt", ref_txt.encode())
    res = analyze(t, [r], n=5)["after"]
    assert res["exact"] == round(100 * 24 / 31, 4)
    intro_hits = [h for h in res["hits"] if h["target"]["section"] == "Introduction"]
    method_hits = [h for h in res["hits"] if h["target"]["section"] == "Methods"]
    assert intro_hits and all(not h["target"]["cited"] for h in intro_hits)
    assert method_hits and all(h["target"]["cited"] for h in method_hits)
    assert all("[" not in h["target"]["text"] for h in method_hits)


def test_docx():
    d = Document()
    d.add_heading("Study design", 1)
    d.add_paragraph("First paragraph.")
    d.add_page_break()
    d.add_paragraph("Second paragraph.")
    f = io.BytesIO()
    d.save(f)
    p = read("paper.docx", f.getvalue())
    assert p.words[-1].page == 2 and p.words[0].section == "Study design"


def test_inline_equation_and_numbered_reference():
    p = read("a.tex", br"\section{Methods} We set $x = 2$ for all subjects.")
    assert [w.value for w in p.words if w.kind == "equations"] == ["x", "2"]
    assert p.words[0].value == "we" and p.words[-1].section == "Methods"
    assert len({w.sentence for w in p.words}) == 1
    assert all(w.kind == "references" for w in paper("References\n1. Author and title").words)


def test_exports():
    a, b, c = sample()
    a.title = "<script>bad()</script>"
    r = analyze(a, [b, c])
    assert b"<script>" not in export(r, "HTML")
    assert json.loads(export(r, "JSON"))["after"]["matched"] == 19
    assert b"Exact words" in export(r, "CSV")
    with pymupdf.open(stream=export(r, "PDF"), filetype="pdf") as pdf:
        text = "".join(p.get_text() for p in pdf)
        assert "73.08%" in text and "dissolved oxygen" in text


def test_privacy(monkeypatch):
    import requests
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "results": [dict(title="Test", authorships=[], doi="https://doi.org/10.1234/test",
                                     abstract_inverted_index={"word": [1], "first": [0]})],
                    "message": {"items": [{"title": ["Test"], "DOI": "10.1234/test"}]},
                    "data": [dict(title="Test", authors=[], externalIds={"DOI": "10.1234/test"}, isOpenAccess=True,
                                  openAccessPdf={"url": "https://example.org/a.pdf"})],
                }

        return Response()

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(ValueError):
        search("test", False)
    with pytest.raises(PermissionError):
        download("https://example.org", False)
    with pytest.raises(ValueError):
        download("https://127.0.0.1/paper.pdf", True)
    assert not calls
    rows, errors = search("test", True)
    assert not errors and len(rows) == 1 and len(calls) == 3
    assert rows[0]["abstract"] == "first word" and rows[0]["pdf"].endswith(".pdf")


def test_search_null_fields_dedup_and_404_429(monkeypatch):
    import requests
    assert normalize_doi("https://doi.org/10.1038/nature14539") == "10.1038/nature14539"
    assert normalize_doi("doi: 10.48550/arXiv.1706.03762") == "10.48550/arXiv.1706.03762"

    def get(url, **kwargs):
        class R:
            def __init__(self, status, payload):
                self.status_code = status
                self._payload = payload
                self.headers = {}

            def raise_for_status(self):
                if self.status_code >= 400:
                    err = requests.HTTPError(f"HTTP {self.status_code}")
                    err.response = self
                    raise err

            def json(self):
                return self._payload

        if "openalex" in url:
            return R(200, {"results": [
                {"title": "Attention Is All You Need", "authorships": [{"author": {"display_name": None}}, {"author": {"display_name": "Ashish Vaswani"}}],
                 "doi": "https://doi.org/10.48550/arxiv.1706.03762", "abstract_inverted_index": {"attention": [0]}, "best_oa_location": None},
            ]})
        if "crossref" in url:
            return R(200, {"message": {"items": [
                {"title": ["Attention Is All You Need."], "author": None,
                 "link": [{"content-type": "application/pdf", "URL": "https://example.org/cr.pdf"}]},
            ]}})
        return R(404, {"error": "not found"})

    monkeypatch.setattr(requests, "get", get)
    rows, errors = search("https://doi.org/10.48550/arxiv.1706.03762", True)
    assert not errors  # S2 404 on DOI is empty, not failure
    assert len(rows) == 1  # Deduped across OpenAlex (with DOI) and Crossref (no DOI + trailing period)
    assert rows[0]["pdf"] == "https://arxiv.org/pdf/1706.03762"
    assert rows[0]["authors"] == "Ashish Vaswani"
    assert rows[0]["origin"] == "OpenAlex, Crossref"

    def get_429(url, **kwargs):
        class R429:
            status_code = 429
            headers = {"Retry-After": "0"}
            def raise_for_status(self):
                err = requests.HTTPError("429")
                err.response = self
                raise err
            def json(self):
                return {}
        return R429()

    monkeypatch.setattr(requests, "get", get_429)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    _, errs = search("attention", True)
    assert len(errs) == 3 and all("429" in e for e in errs)


def test_download_safeguards(monkeypatch):
    import requests
    monkeypatch.setattr("socket.getaddrinfo", lambda host, port: [(2, 1, 6, "", ("93.184.216.34", 443))])

    def fake_html(url, **kwargs):
        class Resp:
            status_code = 200
            is_redirect = False
            headers = {}
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def raise_for_status(self): pass
            def iter_content(self, _): yield b"<html>paywall</html>"
        return Resp()

    monkeypatch.setattr(requests, "get", fake_html)
    with pytest.raises(ValueError, match="PDF file"):
        download("https://example.org/paper.pdf", True)

    with pymupdf.open() as pdf:
        for _ in range(5):
            pdf.new_page()
        five_pages = pdf.tobytes()

    def fake_pdf(url, **kwargs):
        class Resp:
            status_code = 200
            is_redirect = False
            headers = {}
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def raise_for_status(self): pass
            def iter_content(self, _): yield five_pages
        return Resp()

    monkeypatch.setattr(requests, "get", fake_pdf)
    with pytest.raises(ValueError, match="exceeds 3 pages"):
        download("https://example.org/big.pdf", True, max_pages=3)


@pytest.mark.skipif(not (ROOT / "model.safetensors").exists(), reason="MiniLM not installed")
def test_semantic():
    a, b, c = sample()
    r = analyze(a, [b, c], semantic=True)
    assert max(r["after"]["semantic_cosines"]) > .99
    assert max(r["after"]["semantic_cosines"]) <= 1.0
    assert any(h["method"] == "Semantic" for h in r["after"]["hits"])
    ev = evaluate("samples/pairs.csv", True)
    assert ev["semantic_test"]["tp"] >= 1
    assert "test_roc_auc" in ev and "false_negative_rate" in ev["semantic_test"]


@pytest.mark.skipif(not (ROOT / "model.safetensors").exists(), reason="MiniLM not installed")
def test_semantic_token_splitting_and_paraphrase_label():
    tok = encoder().tokenizer
    long_sent = " ".join(
        ["electroencephalographic", "photoplethysmography", "pharmacokinetics", "magnetohydrodynamics"] * 30
    ) + "."
    d = paper(long_sent)
    chunks = list(sentences(d, tokenizer=tok))
    assert len(chunks) >= 2
    assert all(len(tok.encode(text, add_special_tokens=True)) <= 240 for _, text in chunks)

    t_short = paper("We analyzed six river stations [1].")
    r_short = paper("We analyzed six river stations.")
    hits_before = analyze(t_short, [r_short], n=8, semantic=True)["before"]["hits"]
    sem_hits = [h for h in hits_before if h["method"] in ("Semantic", "Possible paraphrase")]
    assert sem_hits and all(h["method"] == "Semantic" for h in sem_hits)

    t_para = paper("Patients who received the therapy stayed in hospital for fewer days.")
    r_para = paper("The treatment substantially shortened the duration of inpatient admission.")
    hits_para = analyze(t_para, [r_para], n=8, semantic=True, cutoff=0.5)["after"]["hits"]
    assert any(h["method"] == "Possible paraphrase" for h in hits_para)


def test_pan_disambiguation_and_plagdet(tmp_path):
    s = "one two three four five six seven eight"
    for name in ["suspicious-document00001", "source-document00001", "source-document000010"]:
        (tmp_path / (name + ".txt")).write_text(s if name != "source-document00001" else "completely unrelated text here")
    (tmp_path / "suspicious-document00001-source-document000010.xml").write_text(
        f'<document reference="suspicious-document00001.txt"><feature source_reference="source-document000010.txt" this_offset="0" this_length="{len(s)}"/></document>'
    )
    res = pan(tmp_path)
    assert res["f1"] == 1.0 and res["plagdet"] == 1.0 and res["granularity"] == 1.0
    doc_eval = evaluate_documents([
        {"name": "t.txt", "data": b"one two three four five six seven eight.",
         "refs": [("r.txt", b"one two three four five six seven eight.", False)],
         "expected_words": 8, "expected_exact": 100.0}
    ])
    assert doc_eval["exact_coverage_mae_pp"] == 0.0 and doc_eval["mean_word_extraction_ratio"] == 1.0


def test_dashboard():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=120).run()
    assert not app.exception
    next(c for c in app.checkbox if c.label.startswith("Try")).check().run()
    next(b for b in app.button if b.label == "Analyze manuscripts").click().run()
    assert not app.exception and app.metric[0].value == "73.08%"


def test_single_column_springer_mixed_layout_url_and_ai_disclosure():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=595.3, height=841.9)
        y = 60
        for i in range(18):
            page.insert_text((70, y), f"Full width single column prose sentence number {i} discussing quantum kernel scaling across frameworks.", fontsize=10)
            y += 14
        # Add small right-aligned fragments & table-like entries that previously triggered false two-column mode
        for i in range(5):
            page.insert_text((70, y), f"Metric {i}", fontsize=9)
            page.insert_text((320, y), f"0.9{i}2", fontsize=9)
            page.insert_text((420, y), f"0.1{i}4", fontsize=9)
            y += 13
        page.insert_text((70, y + 10), "Use of Artificial Intelligence Tools", fontsize=11)
        page.insert_text((70, y + 26), "No AI generated empirical data were used in this study.", fontsize=10)
        page.insert_text((70, y + 48), "Code Availability", fontsize=11)
        page.insert_text((70, y + 64), "The benchmark is available at", fontsize=10)
        page.insert_text((310, y + 64), "https://github.com/example/ExtendedRepo", fontsize=10)
        page.insert_text((70, y + 86), "Author Contributions", fontsize=11)
        page.insert_text((70, y + 102), "Author A performed methodology, software, validation, and writing.", fontsize=10)
        p = read("single_col_mixed.pdf", pdf.tobytes())
    assert p.text.index("https://github.com/example/ExtendedRepo") < p.text.index("Author Contributions")
    ai_words = [w for w in p.words if w.section == "Use of Artificial Intelligence Tools"]
    assert ai_words and all(w.kind == "declarations" for w in ai_words)
    code_words = [w for w in p.words if w.section == "Code Availability"]
    assert any(w.value == "extendedrepo" for w in code_words)


def test_wrapped_heading_reconstruction_and_doi_unwrapping():
    txt = (
        "2.2 Data Preprocessing and Feature Scaling for Quantum\n"
        "Feature Maps\n"
        "Feature scaling determines rotation angles inside quantum encoding circuits.\n"
    )
    p = read("wrapped_heading.txt", txt.encode())
    assert {w.section for w in p.words} == {"2.2 Data Preprocessing and Feature Scaling for Quantum Feature Maps"}
    assert p.words[0].value == "feature" and p.words[1].value == "scaling"

    ref_text = (
        "Havlicek et al. Nature 2019 https://doi.org/10.1038/\n"
        "s41586-019-0980-2.\n"
        "Slabbert and Petruccione 2025 https:\n"
        "//doi.org/10.1116/5.0261885)\n"
        "Slysz et al. 2023 https://doi.org/\n"
        "10.1007/978-3-031-36030-5_15,\n"
    )
    assert extract_dois(ref_text) == [
        "10.1038/s41586-019-0980-2",
        "10.1116/5.0261885",
        "10.1007/978-3-031-36030-5_15",
    ]


def test_consent_resets_per_submission(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no network")))
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=120).run()
    consent_box = next(c for c in app.checkbox if "consent" in c.label.lower())
    consent_box.check()
    txt_box = next(t for t in app.text_input if "Public title" in t.label)
    txt_box.set_value("   ")
    search_btn = next(b for b in app.button if b.label == "Search")
    search_btn.click().run()
    consent_after = next(c for c in app.checkbox if "consent" in c.label.lower())
    assert consent_after.value is False
