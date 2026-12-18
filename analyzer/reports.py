import csv
import io
import json
from html import escape
import pymupdf

METHOD = ("Exact coverage counts distinct eligible target word positions in contiguous normalized runs "
          "at least n words long. A suffix automaton finds the longest runs and a source witness. "
          "Self and external sets can overlap. Sentence chunks of 3–120 words use unigram/bigram TF-IDF cosine, "
          "bigram MinHash LSH and optionally normalized MiniLM FAISS nearest neighbors per source. "
          "Semantic values are cosines, never plagiarism percentages. Citation cues within 100 characters require review.")
LIMITS = ("Only listed sources were compared. Abstracts omit most text. No proprietary database access or equivalence "
          "to Turnitin or iThenticate. Common language, quotes, extraction order, excluded sections, model bias and "
          "missed citations affect results. Ownership is user supplied. Screening cannot determine misconduct.")


def percent(x):
    return "N/A" if x is None else f"{x:.2f}%"


def summary(r):
    flag = {None:"Insufficient text", True:"At or above threshold", False:"Below threshold"}[r["review"]]
    return (f"{percent(r['exact'])} exact ({r['matched']} of {r['eligible']} words) · "
            f"Self {percent(r['self_similarity'])} · External {percent(r['external'])} · {flag}")


def location(p):
    return (f"p. {p['page']}–{p['end_page']} · {p['section']} → {p['end_section']} · "
            f"chars [{p['start']}, {p['end']}) · " + ("Citation cue" if p['cited'] else "No citation cue"))


def highlight(hit, key):
    p = hit[key]
    color = {"Exact words":"#ffe6a1","Possible paraphrase":"#cfdefc"}.get(hit["method"],"#bdeee4")
    return f'<small>{escape(location(p))}</small><p><span style="background-color:{color};color:#142538">{escape(p["text"])}</span></p>'


def html(report):
    out = ["<html><head><meta charset='utf-8'><style>body{font-family:sans-serif;max-width:850px;margin:auto;color:#183548;line-height:1.45}h2{color:#087568}article{border-top:1px solid #ccc}p{overflow-wrap:anywhere}</style></head><body>",
           "<h1>Manuscript similarity</h1>", "<h2>"+escape(report["target"]["title"])+"</h2>",
           "<p>"+summary(report["after"])+"</p>", "<p>"+METHOD+"</p><p>"+LIMITS+"</p>"]
    for key in ("settings","versions","target"):
        out.append("<p>"+escape(key+" · "+json.dumps(report[key],ensure_ascii=False))+"</p>")
    for stage in ("after","before"):
        r = report[stage]
        out.append(f"<h2>{stage.title()} exclusions</h2><p>{summary(r)}</p>")
        out.append("<p>"+escape(" · ".join(f"{s} {percent(v)}" for s,v in r["sections"].items()))+"</p>")
        for s in r["sources"]:
            out.append("<p>"+escape(f"#{s['id']} {s['title']} · {s['authors']} · DOI {s['doi'] or 'unavailable'} · {s['origin']} · {s['scope']} · "
                                   f"{'Self' if s['own'] else 'External'} · {percent(s['exact'])} · longest {s['longest']} words · mean cosine {s['semantic_mean']}")+"</p>")
        for h in r["hits"]:
            out.append(f"<article><h3>#{h['source']} · {h['method']} · {h['value']}</h3>Target "
                       +highlight(h,"target")+"Reference "+highlight(h,"reference")+"</article>")
    return "".join(out)+"</body></html>"


def export(report, fmt):
    if fmt == "JSON":
        return json.dumps(dict(report,methodology=METHOD,limitations=LIMITS),ensure_ascii=False,indent=2).encode()
    if fmt == "CSV":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["stage","record","source_id","method","value","target_evidence","source_evidence","details"])
        for k,v in dict(methodology=METHOD,limitations=LIMITS,settings=report["settings"],versions=report["versions"],target=report["target"]).items():
            writer.writerow(["both",k,"","","","","",json.dumps(v,ensure_ascii=False)])
        for stage in ("before","after"):
            r = report[stage]
            writer.writerow([stage,"summary","","",summary(r),"","",json.dumps(r["sections"],ensure_ascii=False)])
            for s in r["sources"]:
                writer.writerow([stage,"source",s["id"],"",s["exact"],"","",json.dumps(s,ensure_ascii=False)])
            for h in r["hits"]:
                writer.writerow([stage,"match",h["source"],h["method"],h["value"],
                                 json.dumps(h["target"],ensure_ascii=False),json.dumps(h["reference"],ensure_ascii=False),""])
        return buf.getvalue().encode("utf-8-sig")
    markup = html(report)
    if fmt == "HTML":
        return markup.encode()
    if fmt != "PDF":
        raise ValueError(fmt)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    story = pymupdf.Story(html=markup, em=10)
    box = pymupdf.paper_rect("a4")
    story.write(writer, lambda *args: (box, box+(40,40,-40,-40), None))
    writer.close()
    return buf.getvalue()
