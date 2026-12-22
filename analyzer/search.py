"""No disk cache. Only an explicitly submitted query leaves the application."""
import ipaddress
import os
import re
import socket
import sqlite3
import time
from html import unescape
from urllib.parse import quote, urljoin, urlsplit

import pymupdf
import requests

PROVIDERS = ("OpenAlex", "Crossref", "Semantic Scholar")
ALL_PROVIDERS = ("OpenAlex", "Crossref", "Semantic Scholar", "Europe PMC")
_DOI_RE = re.compile(r"10\.\d{4,9}/\S+")


def normalize_doi(value):
    if not value:
        return None
    s = value.strip()
    s = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", s, flags=re.I).strip()
    m = _DOI_RE.fullmatch(s)
    return m[0] if m else None


def _title_key(title):
    cleaned = unescape(re.sub(r"<[^>]+>", " ", title or ""))
    return re.sub(r"[^a-z0-9]+", " ", cleaned.casefold()).strip()


def _headers(extra=None):
    contact = os.getenv("CONTACT_EMAIL", "").strip()
    ua = "AcademicManuscriptSimilarityAnalyzer/1.1"
    if contact:
        ua += f" (mailto:{contact})"
    hdrs = {"User-Agent": ua}
    if extra:
        hdrs.update(extra)
    return hdrs


def _request_with_retry(url, params=None, headers=None, timeout=15, allow_redirects=True, max_retries=2):
    last_resp = None
    for attempt in range(max_retries + 1):
        resp = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=timeout,
            allow_redirects=allow_redirects,
        )
        status = getattr(resp, "status_code", 200)
        if status not in (429, 500, 502, 503, 504) or attempt == max_retries:
            return resp
        last_resp = resp
        retry_after = getattr(resp, "headers", {}).get("Retry-After")
        try:
            delay = min(5.0, max(0.2, float(retry_after))) if retry_after else 0.8 * (2 ** attempt)
        except ValueError:
            delay = 0.8 * (2 ** attempt)
        time.sleep(delay)
    return last_resp


def _openalex_pdf(work, doi):
    loc = work.get("best_oa_location") or {}
    if loc.get("is_oa") and loc.get("pdf_url"):
        return loc["pdf_url"]
    for item in work.get("locations") or []:
        if item and item.get("is_oa") and item.get("pdf_url"):
            return item["pdf_url"]
    if doi and doi.lower().startswith("10.48550/arxiv."):
        arxiv_id = doi.split("10.48550/arxiv.", 1)[1]
        return f"https://arxiv.org/pdf/{arxiv_id}"
    return ""


def _crossref_pdf(work):
    for link in work.get("link") or []:
        if str(link.get("content-type", "")).lower() == "application/pdf" and link.get("URL"):
            return link["URL"]
    return ""


def lookup(provider, query):
    doi = normalize_doi(query)
    params, headers = {}, _headers()
    allow_redirects = True
    if provider == "OpenAlex":
        url = "https://api.openalex.org/works"
        params = {"per_page": 5, **({"filter": "doi:" + doi} if doi else {"search": query})}
        if os.getenv("OPENALEX_API_KEY"):
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
    elif provider == "Crossref":
        url = "https://api.crossref.org/works"
        params = {"rows": 5, **({"filter": "doi:" + doi} if doi else {"query.bibliographic": query})}
    elif provider == "Europe PMC":
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        params = {
            "query": f'DOI:"{doi}"' if doi else query,
            "format": "json",
            "resultType": "core",
            "pageSize": 5,
        }
    else:
        url = "https://api.semanticscholar.org/graph/v1/paper/"
        url += "DOI:" + quote(doi, safe="/") if doi else "search"
        params = {"fields": "title,authors,abstract,externalIds,openAccessPdf,isOpenAccess"}
        if not doi:
            params.update(query=query, limit=5)
        if os.getenv("S2_API_KEY"):
            headers["x-api-key"] = os.environ["S2_API_KEY"]

    response = _request_with_retry(url, params=params, headers=headers, timeout=15, allow_redirects=allow_redirects)
    if provider == "Semantic Scholar" and doi and getattr(response, "status_code", 200) == 404:
        return
    response.raise_for_status()
    data = response.json()

    if provider == "OpenAlex":
        for w in data.get("results") or []:
            index = w.get("abstract_inverted_index") or {}
            abstract = " ".join(t for _, t in sorted((i, t) for t, ii in index.items() for i in ii))
            authors = ", ".join(
                (a.get("author") or {}).get("display_name") or ""
                for a in (w.get("authorships") or [])
                if a and (a.get("author") or {}).get("display_name")
            )
            w_doi = normalize_doi(w.get("doi")) or (w.get("doi") or "").removeprefix("https://doi.org/").strip()
            yield (w.get("title"), authors, w_doi, abstract, _openalex_pdf(w, w_doi))
    elif provider == "Crossref":
        for w in (data.get("message") or {}).get("items") or []:
            authors = ", ".join(
                ((a.get("given") or "") + " " + (a.get("family") or a.get("name") or "")).strip()
                for a in (w.get("author") or [])
                if a
            )
            title = (w.get("title") or [""])[0]
            abstract = unescape(re.sub(r"<[^>]+>", " ", w.get("abstract") or "")).strip()
            yield (title, authors, normalize_doi(w.get("DOI")) or (w.get("DOI") or ""), abstract, _crossref_pdf(w))
    elif provider == "Europe PMC":
        for w in ((data.get("resultList") or {}).get("result") or []):
            pdf_url = ""
            for ft in ((w.get("fullTextUrlList") or {}).get("fullTextUrl") or []):
                if ft.get("documentStyle") == "pdf" and ft.get("availabilityCode") == "OA" and ft.get("url"):
                    pdf_url = ft["url"]
                    break
            abstract = unescape(re.sub(r"<[^>]+>", " ", w.get("abstractText") or "")).strip()
            yield (w.get("title"), w.get("authorString") or "", normalize_doi(w.get("doi")) or (w.get("doi") or ""), abstract, pdf_url)
    else:
        for w in ([data] if doi else (data.get("data") or [])):
            if not w:
                continue
            authors = ", ".join(a.get("name") or "" for a in (w.get("authors") or []) if a and a.get("name"))
            w_doi = normalize_doi((w.get("externalIds") or {}).get("DOI")) or ((w.get("externalIds") or {}).get("DOI") or "")
            pdf_url = (w.get("openAccessPdf") or {}).get("url") if w.get("isOpenAccess") else ""
            yield (w.get("title"), authors, w_doi, w.get("abstract"), pdf_url)


def _format_failure(provider, err):
    resp = getattr(err, "response", None)
    status = getattr(resp, "status_code", None)
    if status == 429:
        return f"{provider} (HTTP 429 rate limited)"
    if status is not None:
        return f"{provider} (HTTP {status})"
    return f"{provider} ({type(err).__name__})"


def search(query, consent, providers=PROVIDERS):
    if not consent or not query.strip() or len(query) > 600:
        raise ValueError("Consent and a query of 1–600 characters are required.")
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute(
        "create table works(id text primary key,doi_key text,title_key text,"
        "title text,authors text,doi text,abstract text,pdf text,origin text)"
    )
    failures = []
    for provider in providers:
        try:
            for title, authors, doi, abstract, pdf in lookup(provider, query.strip()):
                if not title or not str(title).strip():
                    continue
                clean_title = unescape(re.sub(r"<[^>]+>", " ", str(title))).strip()
                doi_clean = normalize_doi(doi) or (doi or "").strip()
                doi_key = doi_clean.casefold()
                t_key = _title_key(clean_title)
                if not (doi_key or t_key):
                    continue
                existing = None
                if doi_key:
                    existing = db.execute("select * from works where doi_key=?", (doi_key,)).fetchone()
                if existing is None and t_key:
                    existing = db.execute("select * from works where title_key=?", (t_key,)).fetchone()
                if existing is None:
                    db.execute(
                        "insert into works values(?,?,?,?,?,?,?,?,?)",
                        (doi_key or t_key, doi_key, t_key, clean_title, authors or "",
                         doi_clean, abstract or "", pdf or "", provider),
                    )
                else:
                    origins = [o.strip() for o in existing["origin"].split(",") if o.strip()]
                    if provider not in origins:
                        origins.append(provider)
                    db.execute(
                        "update works set doi_key=?, doi=?, authors=?, abstract=?, pdf=?, origin=? where id=?",
                        (
                            existing["doi_key"] or doi_key,
                            existing["doi"] or doi_clean,
                            existing["authors"] or (authors or ""),
                            existing["abstract"] or (abstract or ""),
                            existing["pdf"] or (pdf or ""),
                            ", ".join(origins),
                            existing["id"],
                        ),
                    )
        except (requests.RequestException, KeyError, TypeError, ValueError, AttributeError, IndexError) as err:
            failures.append(_format_failure(provider, err))
    rows = [dict(r) for r in db.execute("select id,title,authors,doi,abstract,pdf,origin from works")]
    db.close()
    return rows, failures


def download(url, consent, max_pages=250):
    if not consent:
        raise PermissionError("PDF request requires consent")
    for _ in range(7):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.username or not parsed.hostname or parsed.port not in (None, 443):
            raise ValueError("Only public HTTPS links are supported")
        if not all(ipaddress.ip_address(a[4][0]).is_global for a in socket.getaddrinfo(parsed.hostname, 443)):
            raise ValueError("Non-public address")
        with requests.get(
            url,
            stream=True,
            timeout=15,
            allow_redirects=False,
            headers=_headers({"Accept": "application/pdf,*/*;q=0.8"}),
        ) as response:
            if response.is_redirect:
                loc = response.headers.get("Location")
                if not loc:
                    raise ValueError("Redirect missing Location header")
                url = urljoin(url, loc)
                continue
            status = getattr(response, "status_code", 200)
            if status in (401, 403):
                raise ValueError(f"Access denied by host (HTTP {status})")
            if status == 429:
                raise ValueError("Remote PDF host rate-limited request (HTTP 429)")
            response.raise_for_status()
            buf = bytearray()
            for chunk in response.iter_content(65536):
                buf.extend(chunk)
                if len(buf) > 25_000_000:
                    raise ValueError("PDF exceeds 25 MB")
            raw = bytes(buf)
            if not raw.startswith(b"%PDF-"):
                raise ValueError("Remote host did not return a PDF file")
            with pymupdf.open(stream=raw, filetype="pdf") as doc:
                if len(doc) > max_pages:
                    raise ValueError(f"Remote PDF exceeds {max_pages} pages")
            return raw
    raise ValueError("Too many redirects while fetching PDF")
