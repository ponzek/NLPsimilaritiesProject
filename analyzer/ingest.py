import io
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from nltk.tokenize import PunktSentenceTokenizer

KINDS = ["references", "acknowledgments", "equations", "headers", "footers"]
CITE = re.compile(r"\[\s*\d+(?:[\s,;–-]+\d+)*\]|\([^()]{0,100}\b(?:19|20)\d\d[a-z]?\)|\\cite\w*\{")
HEADING = re.compile(r"(?:(?:[IVXL]+|\d+(?:\.\d+)*)\.?\s+.{2,85}|abstract|introduction|background|related work|materials and methods|methods?|methodology|results?(?: and discussion)?|discussion|conclusions?|references|bibliography|acknowledg[e]?ments?|appendix.*)", re.I)
SPLIT = PunktSentenceTokenizer()


@dataclass(frozen=True)
class Word:
    value: str
    start: int
    end: int
    page: int
    section: str
    kind: str
    paragraph: int
    sentence: int


@dataclass
class Paper:
    title: str
    text: str
    words: list[Word]
    authors: str = ""
    doi: str = ""
    scope: str = "Uploaded full text"
    own: bool = False
    origin: str = "Local"


def pdf_lines(page):
    import pymupdf
    lines = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            x, y, right, bottom = line["bbox"]
            s = "".join(span["text"] for span in line["spans"]).strip()
            if s:
                lines.append((y, x, right, bottom, s))
    mid = page.rect.width / 2
    left = [l for l in lines if l[2] <= mid + 2]
    right = [l for l in lines if l[1] >= mid - 2]
    columns = min(len(left), len(right)) >= 3
    pending = []
    def flush():
        previous = None
        for y, x, _, bottom, s in sorted(pending, key=lambda l: (columns and l[1] >= mid-2, l[0], l[1])):
            if previous and (y < previous-20 or y > previous+7):
                yield ""
            yield s
            previous = bottom
        pending.clear()
    for line in sorted(lines):
        if columns and line[1] < mid-2 and line[2] > mid+2:
            yield from flush()
            yield line[4]
        else:
            pending.append(line)
    yield from flush()


def extract(name, data):
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return "\f".join("\n".join(pdf_lines(p)) for p in doc)
    if ext == ".docx":
        doc = Document(io.BytesIO(data))
        parts = []
        for section in doc.sections:
            for area in ("header", "footer"):
                for p in getattr(section, area).paragraphs:
                    if p.text:
                        parts.append(f"@{area} "+p.text)
        for block in doc.iter_inner_content():
            if hasattr(block, "rows"):
                parts.extend(" ".join(c.text for c in r.cells) for r in block.rows)
            else:
                prefix = "# " if block.style.name.startswith("Heading") else ""
                from docx.oxml.ns import qn
                parts.append(prefix + "".join(
                    "\f" if node.tag == qn("w:lastRenderedPageBreak") or
                    (node.tag == qn("w:br") and node.get(qn("w:type")) == "page")
                    else node.text or "" if node.tag == qn("w:t") else " "
                    if node.tag in (qn("w:tab"), qn("w:br")) else ""
                    for node in block._p.iter()))
        return "\n\n".join(parts)
    if ext not in (".txt", ".tex", ".latex"):
        raise ValueError("Unsupported document format")
    return data.decode("utf-8-sig")


def tokens(s, offset):
    chars, positions = [], []
    for m in re.finditer(r"(?<=\w)[‐\u00ad-][ \t]*\r?\n[ \t]*(?=\w)|.|\n", s):
        if len(m[0]) > 1 or m[0] == "\u00ad":
            continue
        for c in unicodedata.normalize("NFKD", m[0]).casefold():
            if not unicodedata.combining(c):
                chars.append(c)
                positions.append(offset + m.start())
    for m in re.finditer(r"[^\W_]+", "".join(chars)):
        yield m[0], positions[m.start()], positions[m.end()-1]+1


def read(name, data, **metadata):
    raw = extract(name, data)
    tex = name.lower().endswith((".tex", ".latex"))
    edges = defaultdict(set)
    rows = []
    pos = 0
    for page, body in enumerate(raw.split("\f"), 1):
        lines = body.split("\n")
        indices = [i for i, l in enumerate(lines) if l.strip()]
        for i, line in enumerate(lines):
            edge = "headers" if i in indices[:2] else "footers" if i in indices[-2:] else ""
            key = (edge, line.strip())
            if edge:
                edges[key].add(page)
            rows.append((pos, page, line, key))
            pos += len(line)+1
    words = []
    section, base, math = "Front matter", "", False
    paragraph = sentence = 0
    groups = []
    boundary = True
    for start, page, line, key in rows:
        if tex:
            line = re.split(r"(?<!\\)%", line)[0].ljust(len(line))
        s = line.strip()
        if not s:
            boundary = True
            continue
        kind = base
        if s.startswith(("@header ", "@footer ")):
            kind = s[1:7]+"s"
            line = " "*8 + line[8:]
        elif key[0] and (len(edges[key]) >= 2 and len(s)<120 and not HEADING.fullmatch(s) or s.isdigit()):
            kind = key[0]
        elif math or re.match(r"^(?:\\begin\{(?:equation|align|displaymath)|\\\[|\$\$)|^.{1,40}=\s*[^.]{1,100}$", s) and not (tex and "$" in s and not s.startswith("$$")):
            kind = "equations"
            if s == "$$":
                math = not math
            else:
                math = (math or s.startswith(("\\begin", "\\[", "$$"))) and not re.search(r"\\end|\\\]|\$\$.+\$\$", s)
        else:
            h = re.match(r"\\(?:sub)*section\*?\{(.+?)\}|#+\s+(.+)", s)
            if h or (HEADING.fullmatch(s.rstrip(":")) and not (base=="references" and s[0].isdigit())) or s.startswith(r"\begin{thebibliography}"):
                section = (h[1] or h[2]) if h else s
                base = ("references" if re.search("references|bibliography", section, re.I)
                        else "acknowledgments" if re.search("acknowledg", section, re.I) else "")
                boundary = True
                if not h or not s[h.end():].strip():
                    continue
                kind = base
                end = line.index(s) + h.end()
                line = " "*end + line[end:]
        if tex:
            line = re.sub(r"\\(?:begin|end|label|ref|cite\w*|documentclass|usepackage)\{[^}]*\}|\\[a-zA-Z]+\*?", lambda m:" "*len(m[0]), line)
        if boundary or not groups or groups[-1][:3] != [page, section, kind]:
            groups.append([page, section, kind, start, []])
        groups[-1][-1].append(line)
        boundary = False
    for paragraph, (page, section, kind, start, lines) in enumerate(groups):
        body = "\n".join(lines)
        spans = []
        cursor = 0
        if tex and not kind:
            for match in re.finditer(r"(?<!\\)\$[^$\n]+\$|\\\(.+?\\\)", body):
                spans.extend([(cursor, match.start(), kind), (match.start(), match.end(), "equations")])
                cursor = match.end()
        spans.append((cursor, len(body), kind))
        for left, right, category in spans:
            for a, b in SPLIT.span_tokenize(body[left:right]):
                sentence += 1
                for value, lo, hi in tokens(body[left+a:left+b], start+left+a):
                    words.append(Word(value, lo, hi, page, section, category, paragraph, sentence))
    if not words:
        raise ValueError(f"No readable words in {name}. Scans need OCR.")
    return Paper(metadata.pop("title", name), raw, words, **metadata)


