"""No disk cache. Only an explicitly submitted query leaves the application."""
import ipaddress
import os
import re
import socket
import sqlite3
from html import unescape
from urllib.parse import quote, urljoin, urlsplit

import requests

PROVIDERS = ("OpenAlex","Crossref","Semantic Scholar")


def lookup(provider, query):
    doi = re.fullmatch(r"10\.\d{4,9}/\S+",query)
    params, headers = {}, {}
    if provider == "OpenAlex":
        url = "https://api.openalex.org/works"
        params = {"per_page":5, **({"filter":"doi:"+query} if doi else {"search":query})}
        if os.getenv("OPENALEX_API_KEY"):
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
    elif provider == "Crossref":
        url = "https://api.crossref.org/works"
        params = {"rows":5, **({"filter":"doi:"+query} if doi else {"query.bibliographic":query})}
    else:
        url = "https://api.semanticscholar.org/graph/v1/paper/"
        url += "DOI:"+quote(query,safe="/") if doi else "search"
        params = {"fields":"title,authors,abstract,externalIds,openAccessPdf,isOpenAccess"}
        if not doi:
            params.update(query=query,limit=5)
        if os.getenv("S2_API_KEY"):
            headers["x-api-key"] = os.environ["S2_API_KEY"]
    response = requests.get(url,params=params,headers=headers,timeout=15,allow_redirects=False)
    response.raise_for_status()
    data = response.json()
    if provider == "OpenAlex":
        for w in data["results"]:
            index = w.get("abstract_inverted_index") or {}
            abstract = " ".join(t for _,t in sorted((i,t) for t,ii in index.items() for i in ii))
            loc = w.get("best_oa_location") or {}
            yield (w.get("title"),", ".join(a["author"]["display_name"] for a in w["authorships"]),
                   (w.get("doi") or "").removeprefix("https://doi.org/"),abstract,
                   loc.get("pdf_url") if loc.get("is_oa") else "")
    elif provider == "Crossref":
        for w in data["message"]["items"]:
            yield ((w.get("title") or [""])[0],", ".join((a.get("given","")+" "+a.get("family",a.get("name",""))).strip() for a in w.get("author",[])),
                   w.get("DOI"),unescape(re.sub("<[^>]+>"," ",w.get("abstract") or "")),"")
    else:
        for w in ([data] if doi else data.get("data",[])):
            yield (w["title"],", ".join(a["name"] for a in w["authors"]),
                   (w.get("externalIds") or {}).get("DOI"),w.get("abstract"),
                   (w.get("openAccessPdf") or {}).get("url") if w.get("isOpenAccess") else "")


def search(query, consent):
    if not consent or not query.strip() or len(query)>600:
        raise ValueError("Consent and a query of 1–600 characters are required.")
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("create table works(id text primary key,title,authors,doi,abstract,pdf,origin)")
    failures = []
    for provider in PROVIDERS:
        try:
            for title,authors,doi,abstract,pdf in lookup(provider,query.strip()):
                if not title:
                    continue
                db.execute("""insert into works values(?,?,?,?,?,?,?) on conflict(id) do update set
                    abstract=coalesce(nullif(abstract,''),excluded.abstract),
                    pdf=coalesce(nullif(pdf,''),excluded.pdf),origin=origin || ', ' || excluded.origin""",
                    ((doi or title).casefold(),title,authors or "",doi or "",abstract or "",pdf or "",provider))
        except (requests.RequestException,KeyError,TypeError,ValueError,AttributeError,IndexError):
            failures.append(provider)
    rows = [dict(r) for r in db.execute("select * from works")]
    db.close()
    return rows, failures


def download(url, consent):
    if not consent:
        raise PermissionError("PDF request requires consent")
    for _ in range(4):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.username or not parsed.hostname or parsed.port not in (None,443):
            raise ValueError("Only public HTTPS links are supported")
        if not all(ipaddress.ip_address(a[4][0]).is_global for a in socket.getaddrinfo(parsed.hostname,443)):
            raise ValueError("Non-public address")
        with requests.get(url,stream=True,timeout=15,allow_redirects=False) as response:
            if response.is_redirect:
                url = urljoin(url,response.headers["Location"])
                continue
            response.raise_for_status()
            buf = bytearray()
            for chunk in response.iter_content(65536):
                buf.extend(chunk)
                if len(buf)>25_000_000:
                    raise ValueError("PDF exceeds 25 MB")
            if buf.startswith(b"%PDF-"):
                return bytes(buf)
            break
    raise ValueError("No accessible PDF")
