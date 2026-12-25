import io
import re
import statistics
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from nltk.tokenize import PunktSentenceTokenizer

KINDS = ["references", "acknowledgments", "declarations", "equations", "citations", "headers", "footers"]
CITE = re.compile(
    r"\[\s*\d+(?:\s*[,;\u2013\u2014-]\s*\d+)*\s*\]"
    r"|\([^()]{0,120}\b(?:19|20)\d\d[a-z]?[^()]{0,40}\)"
    r"|\\cite\w*(?:\[[^\]]*\])*\{[^}]*\}"
)

CANONICAL_HEADING = re.compile(
    r"(?:"
    r"abstract|introduction|background|related work|literature review|"
    r"materials and methods|methods?|methodology|experimental setup|experiments?|"
    r"results?(?: and discussion)?|discussion|conclusions?|concluding remarks|"
    r"references|bibliography|works cited|acknowledg[e]?ments?|"
    r"statements? and declarations?|declarations?|funding|competing interests?|conflicts? of interest|"
    r"use of artificial intelligence(?: tools)?|"
    r"ethics? approval|ethical approval|consent to participate|consent for publication|"
    r"data availability|code availability|author contributions?|supplementary information|"
    r"appendix(?:\s+[a-z0-9]+)?(?:\s*[:.\-].{0,60})?"
    r")",
    re.I,
)
NUMBERED_PREFIX = re.compile(r"^(?:(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV)\.|[1-9]\d?(?:\.\d+)*\.?)\s+(.+)$")
REF_HEADING = re.compile(
    r"^(?:(?:[IVXL]+\.|[1-9]\d?(?:\.\d+)*\.?)\s+)?(?:references|bibliography|works cited)$",
    re.I,
)
DECL_HEADING = re.compile(
    r"^(?:(?:[IVXL]+\.|[1-9]\d?(?:\.\d+)*\.?)\s+)?(?:"
    r"statements? and declarations?|declarations?|funding|competing interests?|conflicts? of interest|"
    r"use of artificial intelligence(?: tools)?|"
    r"ethics? approval|ethical approval|consent to participate|consent for publication|"
    r"data availability|code availability|author contributions?|supplementary information)$",
    re.I,
)

MATH_ENV = r"(?:equation|align|alignat|gather|multline|eqnarray|flalign|displaymath)\*?"
MATH_BEGIN = re.compile(rf"\\begin\{{({MATH_ENV})\}}")
MATH_END = re.compile(rf"\\end\{{({MATH_ENV})\}}")
PROSE_EQ_START = re.compile(
    r"^(?:where|when|while|for|with|we|our|this|these|those|if|since|because|"
    r"assuming|setting|suppose|let|note|here|table|figure|fig\.?|eq\.?)\b",
    re.I,
)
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


def _is_heading_line(s, base):
    stripped = s.rstrip(":").strip()
    if not stripped or len(stripped) > 95:
        return False
    if CANONICAL_HEADING.fullmatch(stripped):
        if stripped.islower():
            return False
        return True
    if base == "references":
        return False
    m = NUMBERED_PREFIX.fullmatch(stripped)
    if not m:
        return False
    title = m[1].strip()
    if len(title) < 2 or len(title) > 70 or len(title.split()) > 10:
        return False
    if not title[0].isupper() or title[-1] in ".,;?!":
        return False
    return True


def _is_display_equation(s):
    if len(s) > 140 or not re.search(r"[=\u2248\u2264\u2265\u2211\u222b]", s):
        return False
    if PROSE_EQ_START.match(s):
        return False
    long_words = re.findall(r"\b[A-Za-z]{4,}\b", s)
    return len(long_words) <= 3


def _join_spans(spans):
    parts = []
    prev_x1 = None
    prev_size = 10.0
    for span in spans:
        txt = span.get("text", "")
        if not txt:
            continue
        bbox = span.get("bbox")
        size = float(span.get("size") or prev_size or 10.0)
        if bbox and prev_x1 is not None and parts:
            gap = bbox[0] - prev_x1
            if gap > 0.15 * max(size, prev_size, 6.0) and not parts[-1][-1:].isspace() and not txt[:1].isspace():
                parts.append(" ")
        parts.append(txt)
        if bbox:
            prev_x1 = bbox[2]
        prev_size = size
    return "".join(parts).strip()


def _split_line_segments(line):
    spans = [sp for sp in line.get("spans", []) if sp.get("text")]
    if not spans:
        return []
    groups = [[spans[0]]]
    for sp in spans[1:]:
        prev = groups[-1][-1]
        pb, sb = prev.get("bbox"), sp.get("bbox")
        size = max(float(sp.get("size") or 10.0), float(prev.get("size") or 10.0), 8.0)
        if pb and sb and (sb[0] - pb[2]) > max(1.8 * size, 18.0):
            groups.append([sp])
        else:
            groups[-1].append(sp)
    out = []
    for grp in groups:
        txt = _join_spans(grp)
        if not txt:
            continue
        x0 = min(sp["bbox"][0] for sp in grp if sp.get("bbox"))
        y0 = min(sp["bbox"][1] for sp in grp if sp.get("bbox"))
        x1 = max(sp["bbox"][2] for sp in grp if sp.get("bbox"))
        y1 = max(sp["bbox"][3] for sp in grp if sp.get("bbox"))
        out.append((y0, x0, x1, y1, txt, max(y1 - y0, 1.0)))
    return out


def pdf_lines(page):
    import pymupdf
    lines = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            lines.extend(_split_line_segments(line))
    if not lines:
        return
    width = float(page.rect.width or 600.0)
    mid = width / 2.0
    columns = False
    best_gutter = mid
    if len(lines) >= 6:
        best_score = None
        step_xs = sorted({mid, *(round((l[2] + o[1]) / 2.0, 1) for l in lines for o in lines
                                  if 0.35 * width <= (l[2] + o[1]) / 2.0 <= 0.65 * width and l[2] <= o[1] + 6)})
        if len(step_xs) > 30:
            step_xs = [mid] + [0.35 * width + k * (0.30 * width / 24) for k in range(25)]
        for gx in step_xs:
            left = [l for l in lines if l[2] <= gx + 4]
            right = [l for l in lines if l[1] >= gx - 4]
            if min(len(left), len(right)) < 3:
                continue
            y_overlap = sum(
                1 for l in left
                if any(r[0] < l[3] + l[5] and l[0] < r[3] + r[5] for r in right)
            )
            if y_overlap < 2:
                continue
            cross = sum(1 for l in lines if l[1] < gx - 4 and l[2] > gx + 4)
            if cross > 0.30 * len(lines) or (len(left) + len(right)) < 2 * cross:
                continue
            left_aligned = max(sum(1 for o in left if abs(o[1] - l[1]) <= 25.0) for l in left)
            right_aligned = max(sum(1 for o in right if abs(o[1] - l[1]) <= 25.0) for l in right)
            if left_aligned < 3 or right_aligned < 3:
                continue
            score = (y_overlap - 2 * cross, min(len(left), len(right)), -abs(gx - mid))
            if best_score is None or score > best_score:
                best_score = score
                best_gutter = gx
                columns = True

    right_xs = [l[1] for l in lines if l[1] >= best_gutter - 4] if columns else []
    right_x0 = min(right_xs) if right_xs else best_gutter
    right_x1 = max((l[2] for l in lines if l[1] >= best_gutter - 4), default=width)
    right_w = max(1.0, right_x1 - right_x0)

    def is_separator(line):
        if not columns:
            return False
        y0, x0, x1, y1, _, _ = line
        if not (x0 < best_gutter - 5 and x1 > best_gutter + 5):
            return False
        if any(o is not line and o[0] < y1 - 2 and y0 < o[3] - 2 for o in lines):
            return False
        centered = abs((x0 + x1) / 2.0 - mid) < 0.15 * width
        deep_right = x1 > right_x0 + 0.25 * right_w
        return centered or deep_right

    pending = []

    def emit_column(col_lines):
        if not col_lines:
            return
        med_h = statistics.median(l[5] for l in col_lines)
        gaps = [
            col_lines[i][0] - col_lines[i - 1][3]
            for i in range(1, len(col_lines))
            if -2.0 <= col_lines[i][0] - col_lines[i - 1][3] <= 2.5 * med_h
        ]
        normal_gap = statistics.median(gaps) if gaps else 0.35 * med_h
        break_gap = max(normal_gap + 0.35 * med_h, normal_gap * 1.45, 4.0)
        left_margin = min(l[1] for l in col_lines)
        max_w = max((l[2] - l[1] for l in col_lines), default=0.0)
        prev_bottom = None
        prev_text = ""
        for y0, x0, x1, bottom, s, _ in col_lines:
            if prev_bottom is not None:
                gap = y0 - prev_bottom
                indented = (x0 - left_margin > 0.8 * med_h) and prev_text.rstrip().endswith((".", "!", "?", ":"))
                short_prev = (len(prev_text) > 0 and max_w > 0 and
                              prev_text.rstrip().endswith((".", "!", "?")) and
                              gap > normal_gap + 1.5)
                if y0 < prev_bottom - med_h or (gap > break_gap and gap > normal_gap + 2.5) or indented or short_prev:
                    yield ""
            yield s
            prev_bottom = bottom
            prev_text = s

    def flush():
        if not pending:
            return
        ordered = sorted(pending, key=lambda l: (columns and l[1] >= best_gutter - 5, l[0], l[1]))
        pending.clear()
        if not columns:
            yield from emit_column(ordered)
            return
        col0 = [l for l in ordered if l[1] < best_gutter - 5]
        col1 = [l for l in ordered if l[1] >= best_gutter - 5]
        yield from emit_column(col0)
        if col0 and col1:
            yield ""
        yield from emit_column(col1)

    for line in sorted(lines):
        if is_separator(line):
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
                        parts.append(f"@{area} " + p.text)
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
        yield m[0], positions[m.start()], positions[m.end() - 1] + 1


def extract_dois(text):
    """Unwrap line-broken DOIs from extracted PDF/text content and return unique normalized DOIs."""
    s = re.sub(r"(https?:)[ \t]*\r?\n[ \t]*(//(?:dx\.)?doi\.org/)", r"\1\2", text, flags=re.I)
    s = re.sub(r"(https?://(?:dx\.)?doi\.org/)[ \t]*\r?\n[ \t]*", r"\1", s, flags=re.I)
    s = re.sub(r"(10\.\d{4,9}/)[ \t]*\r?\n[ \t]*", r"\1", s)
    s = re.sub(r"(10\.\d{4,9}/[^\s,;)\]>\"']*-)[ \t]*\r?\n\s*([^\s,;)\]>\"']+)", r"\1\2", s)
    s = re.sub(r"(10\.\d{4,9}/[^\s,;)\]>\"']*\.)[ \t]*\r?\n\s*(\d+)", r"\1\2", s)
    found = []
    seen = set()
    for m in re.finditer(r"10\.\d{4,9}/[^\s,;)\]>\"']+", s):
        doi = m[0].rstrip(".,;:)]}>")
        key = doi.casefold()
        if doi and key not in seen:
            seen.add(key)
            found.append(doi)
    return found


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
            pos += len(line) + 1
    words = []
    section, base, math_env = "Front matter", "", None
    sentence = 0
    groups = []
    boundary = True
    pending_heading_page = None
    for start, page, line, key in rows:
        if tex:
            line = re.split(r"(?<!\\)%", line)[0].ljust(len(line))
        s = line.strip()
        if not s:
            boundary = True
            pending_heading_page = None
            continue
        if (
            pending_heading_page == page
            and base == ""
            and not s.startswith(("@header ", "@footer "))
            and not (key[0] and (len(edges[key]) >= 2 and len(s) < 120 or s.isdigit()))
            and not _is_display_equation(s)
            and not _is_heading_line(s, base)
            and 1 <= len(s.split()) <= 5
            and len(s) <= 55
            and s[0].isupper()
            and s[-1] not in ".?!;:"
        ):
            section = f"{section} {s}"
            pending_heading_page = None
            boundary = True
            continue
        pending_heading_page = None
        kind = base
        if s.startswith(("@header ", "@footer ")):
            kind = s[1:7] + "s"
            line = " " * 8 + line[8:]
        elif key[0] and (len(edges[key]) >= 2 and len(s) < 120 and not _is_heading_line(s, base) or s.isdigit()):
            kind = key[0]
        elif math_env is not None:
            kind = "equations"
            if math_env == "$$":
                if "$$" in s:
                    math_env = None
            elif math_env == "\\[":
                if "\\]" in s:
                    math_env = None
            else:
                m_end = MATH_END.search(s)
                if m_end and m_end[1] == math_env:
                    math_env = None
        else:
            m_begin = MATH_BEGIN.match(s) if tex else None
            if m_begin:
                kind = "equations"
                m_end = MATH_END.search(s, m_begin.end())
                if not (m_end and m_end[1] == m_begin[1]):
                    math_env = m_begin[1]
            elif s.startswith("\\["):
                kind = "equations"
                if "\\]" not in s[2:]:
                    math_env = "\\["
            elif s.startswith("$$"):
                kind = "equations"
                if not re.search(r"\$\$.+\$\$", s):
                    math_env = "$$"
            elif not (tex and "$" in s) and _is_display_equation(s):
                kind = "equations"
            else:
                h = re.match(r"\\(?:sub)*section\*?\{(.+?)\}|#+\s+(.+)", s)
                heading_match = h or _is_heading_line(s, base) or s.startswith(r"\begin{thebibliography}")
                if heading_match:
                    section = (h[1] or h[2]) if h else s
                    sec_clean = section.rstrip(":").strip()
                    if REF_HEADING.fullmatch(sec_clean) or s.startswith(r"\begin{thebibliography}"):
                        base = "references"
                    elif "acknowledg" in sec_clean.casefold():
                        base = "acknowledgments"
                    elif DECL_HEADING.fullmatch(sec_clean):
                        base = "declarations"
                    else:
                        base = ""
                    boundary = True
                    if not h or not s[h.end():].strip():
                        if not h and base == "" and not s.endswith(":"):
                            pending_heading_page = page
                        continue
                    kind = base
                    end = line.index(s) + h.end()
                    line = " " * end + line[end:]
        if tex:
            line = re.sub(
                r"\\(?:begin|end|label|eqref|pageref|ref|cite\w*|documentclass|usepackage|includegraphics|bibliographystyle|bibliography)\*?(?:\[[^\]]*\])?\{[^}]*\}(?:\[[^\]]*\])?|\\[a-zA-Z]+\*?",
                lambda m: " " * len(m[0]),
                line,
            )
        if boundary or not groups or groups[-1][:3] != [page, section, kind]:
            groups.append([page, section, kind, start, []])
        groups[-1][-1].append(line)
        boundary = False

    for paragraph, (page, section, kind, start, lines) in enumerate(groups):
        body = "\n".join(lines)
        inline_spans = []
        if not kind:
            if tex:
                for match in re.finditer(r"(?<!\\)\$[^$\n]+\$|\\\(.+?\\\)", body):
                    inline_spans.append((match.start(), match.end(), "equations"))
            for match in CITE.finditer(body):
                inline_spans.append((match.start(), match.end(), "citations"))
        for a, b in SPLIT.span_tokenize(body):
            sentence += 1
            for value, lo, hi in tokens(body[a:b], start + a):
                rel_lo, rel_hi = lo - start, hi - start
                w_kind = kind
                for s_lo, s_hi, tag in inline_spans:
                    if rel_lo < s_hi and rel_hi > s_lo:
                        w_kind = tag
                        if tag == "equations":
                            break
                words.append(Word(value, lo, hi, page, section, w_kind, paragraph, sentence))
    if not words:
        raise ValueError(f"No readable words in {name}. Scans need OCR.")
    return Paper(metadata.pop("title", name), raw, words, **metadata)
