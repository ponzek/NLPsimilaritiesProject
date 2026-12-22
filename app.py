from pathlib import Path
import hashlib
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import pandas as pd
import plotly.express as px
import streamlit as st
from analyzer.ingest import read, KINDS
from analyzer.engine import analyze
from analyzer.model import ROOT
from analyzer.reports import percent, summary, highlight, export, LIMITS, METHOD
from analyzer.search import search, download, PROVIDERS, ALL_PROVIDERS

st.set_page_config(page_title="Academic Manuscript Similarity Analyzer",layout="wide")
st.title("Academic Manuscript Similarity Analyzer")
st.caption("Local comparison   /   Exact word coverage and sentence similarity   /   Human review required")
state = st.session_state
state.setdefault("library",{})
state.setdefault("generation",0)
if st.sidebar.button("Clear session",use_container_width=True):
    generation = state.generation+1
    state.clear()
    state.generation = generation
    st.rerun()
st.sidebar.header("Comparison settings")
n = st.sidebar.slider("Minimum exact run · words",5,15,8)
threshold = st.sidebar.slider("Journal screening threshold · %",0,100,25)
exclude = st.sidebar.multiselect("Exclude from both sides",KINDS,default=KINDS)
ready = (ROOT/"model.safetensors").exists()
semantic = st.sidebar.toggle("Semantic analysis",value=ready,disabled=not ready)
if not ready:
    st.sidebar.caption("Install semantic dependencies and run python -m analyzer.model to enable MiniLM.")
cutoff = st.sidebar.slider("Semantic cosine cutoff",0.,1.,.80,.01,disabled=not semantic)
st.sidebar.caption("The cutoff is adjustable. Verify it on representative labeled data. The journal threshold is a screening preference.")

with st.expander("Discover literature · optional network access"):
    st.write("Only the query below goes to selected public providers (OpenAlex, Crossref, Semantic Scholar, and optionally Europe PMC). Use public terms. Do not paste unpublished text.")
    search_seq = state.setdefault("search_seq",0)
    with st.form(f"search_{state.generation}_{search_seq}",clear_on_submit=True):
        query = st.text_input("Public title, keywords, abstract terms or DOI",max_chars=600)
        include_epmc = st.checkbox("Include Europe PMC (OA full-text/abstracts)")
        consent = st.checkbox("I consent to sending this query to the selected providers.",key=f"consent_{state.generation}_{search_seq}")
        if st.form_submit_button("Search",disabled=False):
            state.search_seq = search_seq + 1
            if consent and query.strip():
                providers = ALL_PROVIDERS if include_epmc else PROVIDERS
                state.results, state.failures = search(query,consent,providers=providers)
                state.pop("search_warning",None)
            else:
                state.search_warning = "Enter a query and give consent."
            st.rerun()
    if state.get("search_warning"):
        st.warning(state["search_warning"])
    for provider in state.get("failures",[]):
        st.warning(provider+" unavailable. Check credentials or rate limits.")
    for i,row in enumerate(state.get("results",[])):
        st.text(row["title"]+" · "+row["origin"]+" · "+row["doi"])
        st.text(row["authors"])
        meta = {k:row[k] for k in ("title","authors","doi","origin")}
        a,b = st.columns(2)
        if a.button("Add abstract",key=f"a{i}",disabled=not row["abstract"]):
            try:
                state.library[row["id"]] = read("abstract.txt",row["abstract"].encode(),scope="Abstract only",**meta)
            except ValueError as e:
                st.warning(str(e))
        if row["pdf"]:
            b.text(row["pdf"])
            if b.button("Request and add OA PDF",key=f"p{i}"):
                try:
                    state.library[row["id"]] = read("article.pdf",download(row["pdf"],True),scope="OA full text",**meta)
                except Exception as err:
                    st.warning(f"Could not retrieve readable open-access text ({err}). Use the abstract if available.")
        elif not row["abstract"]:
            b.caption("Metadata only · excluded")

demo = st.checkbox("Try the synthetic example")
types = ["pdf","docx","txt","tex","latex"]
left,right = st.columns(2)
target = left.file_uploader("Target manuscript",types,key=f"t{state.generation}",disabled=demo)
files = right.file_uploader("Reference documents",types,accept_multiple_files=True,key=f"r{state.generation}",disabled=demo)
def sample(name):
    return name,(Path(__file__).parent/"samples"/name).read_bytes()
if demo:
    primary = sample("journal.txt")
    uploads = [sample("conference.txt"),sample("external.txt")]
else:
    primary = (target.name,target.getvalue()) if target else None
    uploads = [(f.name,f.getvalue()) for f in files]
specs = []
if uploads or state.library:
    with st.expander("Source metadata and authorship",expanded=True):
        for i,(name,data) in enumerate(uploads):
            key = str(i)+hashlib.sha256(data).hexdigest()+str(state.generation)
            a,b,c,d,e = st.columns([3,2,2,2,1])
            title = a.text_input("Source title",name,key="title"+key)
            authors = b.text_input("Authors",key="authors"+key)
            doi = c.text_input("DOI",key="doi"+key)
            scope = d.selectbox("Scope",["Uploaded full text","Abstract only","Excerpt"],key="scope"+key)
            own = e.checkbox("Self",demo and i==0,key="own"+key)
            specs.append((name,data,dict(title=title,authors=authors,doi=doi,scope=scope,own=own)))
        for key,doc in list(state.library.items()):
            a,b,c = st.columns([5,1,1])
            a.text(doc.title+" · "+doc.scope)
            doc.own = b.checkbox("Self",key="lib"+key)
            if c.button("Remove",key="del"+key):
                del state.library[key]
                st.rerun()
        st.caption("Mark your earlier publications as Self. Unchecked references count as external.")
fingerprint = hashlib.sha256(repr((n,exclude,semantic,cutoff,threshold,[(d.title,d.scope,d.own,hash(d.text)) for d in state.library.values()],
                                  [(name,hash(data),meta) for name,data,meta in specs],(primary[0],hash(primary[1])) if primary else None)).encode()).digest()
if state.get("fingerprint") != fingerprint:
    state.pop("report",None)
    state.pop("artifact",None)
if st.button("Analyze manuscripts",type="primary",disabled=not(primary and (specs or state.library))):
    try:
        with st.spinner("Extracting passages and computing coverage…"):
            refs = [read(name,data,**meta) for name,data,meta in specs]+list(state.library.values())
            state.report = analyze(read(*primary),refs,n,exclude,semantic,cutoff,threshold)
            state.fingerprint = fingerprint
            state.pop("artifact",None)
    except Exception as err:
        st.error(f"Analysis failed ({type(err).__name__}). Check readable text, document format and model installation.")
        if isinstance(err,ValueError):
            st.text(str(err))
if "report" not in state:
    st.info("Add a target and at least one reference, or try the synthetic example.")
    st.stop()
report = state.report
st.divider()
stage = st.radio("Coverage",["after","before"],format_func=lambda v:v.title()+" exclusions",horizontal=True)
r = report[stage]
for col,label,key in zip(st.columns(3),["Exact coverage","Self-similarity","External coverage"],["exact","self_similarity","external"]):
    col.metric(label,percent(r[key]))
(st.warning if r["review"] else st.info)(summary(r))
abstract_count = sum(s["scope"] == "Abstract only" for s in r["sources"])
st.caption(f"{len(r['sources'])} sources · {abstract_count} abstract only · Overlapping self and external percentages need not add up.")
if abstract_count:
    st.info("Some compared references are Abstract only. Full-text body sections of those works were not screened.")
overview,review,exports = st.tabs(["Corpus & sections","Passage review","Reports"])
with overview:
    frame = pd.DataFrame(r["sources"])
    st.dataframe(frame[["id","title","own","scope","exact","matched","longest","semantic_mean","authors","doi","origin","eligible"]],hide_index=True)
    if r["sections"]:
        heat = pd.DataFrame({f"#{s['id']}":s["sections"] for s in r["sources"]})
        st.plotly_chart(px.imshow(heat,text_auto=".1f",color_continuous_scale="Teal",zmin=0,zmax=100,aspect="auto",title="Exact coverage by section and source (%)"))
    if r["semantic_cosines"]:
        st.plotly_chart(px.histogram(x=r["semantic_cosines"],nbins=30,range_x=[-1,1],labels={"x":"Nearest cosine"},title="Best reference match per target sentence chunk"))
    else:
        st.caption("No semantic distribution available. Enable MiniLM and include passages of at least three words.")
    st.write(METHOD)
    st.write(LIMITS)
with review:
    titles = {s["id"]:s["title"] for s in r["sources"]}
    a,b,c = st.columns(3)
    src = a.selectbox("Source",[0,*titles],format_func=lambda i:f"#{i} {titles[i]}" if i else "All")
    method = b.selectbox("Detection method",["All",*sorted({h["method"] for h in r["hits"]})])
    cited = c.checkbox("Target citation cues only")
    hits = [h for h in r["hits"] if (not src or h["source"]==src) and method in ("All",h["method"]) and (not cited or h["target"]["cited"])]
    st.caption(f"{len(hits)} evidence records · Gold exact · Blue possible paraphrase · Green other similarity")
    page = int(st.number_input("Page of 10 records",1,max(1,(len(hits)+9)//10),1))
    for h in hits[10*(page-1):10*page]:
        st.text(f"{h['method']} · {h['value']} · #{h['source']} {titles[h['source']]}")
        for col,k in zip(st.columns(2),["target","reference"]):
            col.html(highlight(h,k))
with exports:
    st.write("Both exclusion settings and all evidence are included. Downloads contain manuscript excerpts.")
    fmt = st.selectbox("Format",["HTML","PDF","CSV","JSON"])
    if st.button("Prepare report"):
        state.artifact = fmt,export(report,fmt)
    if state.get("artifact") and state.artifact[0]==fmt:
        st.download_button("Download "+fmt,state.artifact[1],"similarity."+fmt.lower())
