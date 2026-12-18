import io
import json
import random
from pathlib import Path
from difflib import SequenceMatcher

import pymupdf
import pytest
from docx import Document
from analyzer.engine import analyze, sequences
from analyzer.ingest import read
from analyzer.model import ROOT
from analyzer.reports import export
from analyzer.search import search,download
from evaluate import evaluate,pan


def paper(text,**kw):
    return read("paper.txt",text.encode(),**kw)


def sample():
    return [read(p,(Path("samples")/p).read_bytes(),own=p=="conference.txt")
            for p in ["journal.txt","conference.txt","external.txt"]]


def test_demo():
    a,b,c = sample()
    r = analyze(a,[b,c,c])
    assert (r["after"]["matched"],r["after"]["eligible"])==(19,27)
    assert (r["before"]["matched"],r["before"]["eligible"])==(28,36)
    assert r["after"]["exact"]==70.3704
    assert r["after"]["self_similarity"]==37.037
    assert r["after"]["external"]==33.3333
    assert r["after"]["sections"]["Results"]==0
    assert any(h["target"]["cited"] for h in r["after"]["hits"])
    assert {"MinHash","TF-IDF","Exact words"} <= {h["method"] for h in r["before"]["hits"]}


def test_union():
    p = paper("a b c d e f g h")
    r = analyze(p,[paper("a b c d e f",own=True),paper("c d e f g h")],5)["after"]
    assert r["exact"]==100 and r["external"]==r["self_similarity"]==75


def test_random_runs():
    rng = random.Random(7)
    for _ in range(150):
        a,b = (rng.choices("abc",k=40) for i in range(2))
        longest,runs = sequences(a,b,5)
        assert longest==SequenceMatcher(None,a,b,autojunk=False).find_longest_match().size
        assert all(a[i:i+n]==b[j:j+n] for i,j,n in runs)
        assert {k for i,j,n in runs for k in range(i,i+n)}=={
            k for i in range(len(a)-4) if "".join(a[i:i+5]) in "".join(b) for k in range(i,i+5)}


def test_offsets_and_sections():
    p = read("a.tex",b"\\section{Methods}\nAn inter-\nnational study % a comment\nuses five remote sensors \\cite{old}.\n\nx = y + z\n\\section{References}\nWork cited here.")
    assert p.words[1].value=="international"
    assert p.text[p.words[1].start:p.words[1].end]=="inter-\nnational"
    assert p.text[p.words[3].start:p.words[3].end]=="uses"
    assert {"Methods","References"}=={w.section for w in p.words}
    assert {w.kind for w in p.words}=={"","equations","references"}
    assert analyze(p,[p],5)["after"]["eligible"]==7
    assert analyze(paper("References\nOnly bibliography"),[p])["after"]["exact"] is None


def test_pdf_columns():
    with pymupdf.open() as pdf:
        for i in range(2):
            page = pdf.new_page()
            page.insert_text((60,30),"Running head")
            for j in range(4):
                for x,s in [(50,"left"),(350,"right")]:
                    page.insert_text((x,100+15*j),f"{s} line {j}")
        p = read("sample.pdf",pdf.tobytes())
    assert p.words[-1].page==2
    assert p.words[0].kind=="headers"
    assert p.text.index("left line 3")<p.text.index("right line 0")


def test_docx():
    d = Document()
    d.add_heading("Study design",1)
    d.add_paragraph("First paragraph.")
    d.add_page_break()
    d.add_paragraph("Second paragraph.")
    f = io.BytesIO()
    d.save(f)
    p = read("paper.docx",f.getvalue())
    assert p.words[-1].page==2 and p.words[0].section=="Study design"


def test_inline_equation_and_numbered_reference():
    p = read("a.tex",br"\section{Methods} We set $x = 2$ for all subjects.")
    assert [w.value for w in p.words if w.kind=="equations"]==["x","2"]
    assert p.words[0].value=="we" and p.words[-1].section=="Methods"
    assert all(w.kind=="references" for w in paper("References\n1. Author and title").words)


def test_exports():
    a,b,c = sample()
    a.title="<script>bad()</script>"
    r = analyze(a,[b,c])
    assert b"<script>" not in export(r,"HTML")
    assert json.loads(export(r,"JSON"))["after"]["matched"]==19
    assert b"Exact words" in export(r,"CSV")
    with pymupdf.open(stream=export(r,"PDF"),filetype="pdf") as pdf:
        text = "".join(p.get_text() for p in pdf)
        assert "70.37%" in text and "dissolved oxygen" in text


def test_privacy(monkeypatch):
    import requests
    calls = []
    def get(url,**kwargs):
        calls.append((url,kwargs))
        class Response:
            def raise_for_status(self): pass
            def json(self):
                return {"results":[dict(title="Test",authorships=[],doi="https://doi.org/10.1234/test",
                    abstract_inverted_index={"word":[1],"first":[0]})],
                    "message":{"items":[{"title":["Test"],"DOI":"10.1234/test"}]},
                    "data":[dict(title="Test",authors=[],externalIds={"DOI":"10.1234/test"},isOpenAccess=True,
                                 openAccessPdf={"url":"https://example.org/a.pdf"})]}
        return Response()
    monkeypatch.setattr(requests,"get",get)
    with pytest.raises(ValueError):
        search("test",False)
    with pytest.raises(PermissionError):
        download("https://example.org",False)
    with pytest.raises(ValueError):
        download("https://127.0.0.1/paper.pdf",True)
    assert not calls
    rows,errors = search("test",True)
    assert not errors and len(rows)==1 and len(calls)==3
    assert rows[0]["abstract"]=="first word" and rows[0]["pdf"].endswith(".pdf")


@pytest.mark.skipif(not (ROOT/"model.safetensors").exists(),reason="MiniLM not installed")
def test_semantic():
    a,b,c = sample()
    r = analyze(a,[b,c],semantic=True)
    assert max(r["after"]["semantic_cosines"])>.99
    assert any(h["method"]=="Semantic" for h in r["after"]["hits"])
    assert evaluate("samples/pairs.csv",True)["semantic_test"]["tp"]>=1


def test_pan(tmp_path):
    s = "one two three four five six seven eight"
    for name in ["suspicious-document00001","source-document00002"]:
        (tmp_path/(name+".txt")).write_text(s)
    (tmp_path/"suspicious-document00001-source-document00002.xml").write_text(
        f'<document reference="suspicious-document00001.txt"><feature source_reference="source-document00002.txt" this_offset="0" this_length="{len(s)}"/></document>')
    assert pan(tmp_path)["f1"]==1


def test_dashboard():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path("app.py").resolve()),default_timeout=120).run()
    assert not app.exception
    next(c for c in app.checkbox if c.label.startswith("Try")).check().run()
    next(b for b in app.button if b.label=="Analyze manuscripts").click().run()
    assert not app.exception and app.metric[0].value=="70.37%"

