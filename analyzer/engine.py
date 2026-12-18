from collections import defaultdict
from itertools import groupby
from importlib.metadata import version, PackageNotFoundError
import hashlib
import sqlite3
import sys

import numpy as np
from datasketch import MinHash, MinHashLSH
from sklearn.feature_extraction.text import TfidfVectorizer

from .ingest import CITE, KINDS
from .model import encoder, MODEL, REV


def sequences(target, source, n):
    """Suffix automaton. Emit maximal target runs with one source witness each."""
    edges, links, lengths, ends = [{}], [-1], [0], [-1]
    last = 0
    for i, token in enumerate(source):
        cur = len(edges)
        edges.append({})
        links.append(0)
        lengths.append(lengths[last]+1)
        ends.append(i)
        p = last
        while p >= 0 and token not in edges[p]:
            edges[p][token] = cur
            p = links[p]
        if p >= 0:
            q = edges[p][token]
            if lengths[p]+1 == lengths[q]:
                links[cur] = q
            else:
                clone = len(edges)
                edges.append(edges[q].copy())
                links.append(links[q])
                lengths.append(lengths[p]+1)
                ends.append(ends[q])
                while p >= 0 and edges[p].get(token) == q:
                    edges[p][token] = clone
                    p = links[p]
                links[q] = links[cur] = clone
        last = cur
    state = size = longest = 0
    runs = []
    for i, token in enumerate(target):
        while state and token not in edges[state]:
            state = links[state]
            size = lengths[state]
        if token in edges[state]:
            size += 1
            state = edges[state][token]
            longest = max(longest, size)
            if size >= n and (i+1 == len(target) or target[i+1] not in edges[state]):
                runs.append((i+1-size, ends[state]+1-size, size))
    return longest, runs


def sentences(doc):
    for _, group in groupby(enumerate(doc.words), key=lambda p:p[1].sentence):
        pairs = list(group)
        for i in range(0, len(pairs), 120):
            chunk = pairs[i:i+120]
            if len(chunk) >= 3:
                yield [j for j, w in chunk], " ".join(w.value for j, w in chunk)


def signature(text):
    words = text.split()
    h = MinHash(num_perm=64, seed=1)
    h.update_batch([(" ".join(words[i:i+2])).encode() for i in range(len(words)-1)])
    return h


def passage(doc, indices):
    first, last = doc.words[indices[0]], doc.words[indices[-1]]
    a, b = first.start, last.end
    context = doc.text[max(0,a-100):b+100]
    return dict(page=first.page, end_page=last.page, section=first.section,
                end_section=last.section, start=a, end=b, text=doc.text[a:b],
                cited=bool(CITE.search(context)))


def metadata(doc):
    return dict(title=doc.title, authors=doc.authors, doi=doc.doi, scope=doc.scope,
                origin=doc.origin, own=doc.own, words=len(doc.words),
                sha256=hashlib.sha256(doc.text.encode()).hexdigest())


def analyze(target, refs, n=8, exclude=KINDS, semantic=False, cutoff=.8, threshold=25):
    if not refs or not 5 <= n <= 15 or not 0 <= cutoff <= 1:
        raise ValueError("Check references, n-gram length and semantic cutoff.")
    docs = [target, *refs]
    chunks = [list(sentences(d)) for d in docs]
    texts = list(dict.fromkeys(s for group in chunks for _, s in group))
    hashes = {s: signature(s) for s in texts}
    vectors = {}
    if semantic and texts:
        import faiss
        faiss.omp_set_num_threads(2)
        vectors = dict(zip(texts, encoder().encode(texts, normalize_embeddings=True,
                                                   batch_size=32, show_progress_bar=False)))

    def score(excluded):
        allowed = [{i for i,w in enumerate(d.words) if w.kind not in excluded} for d in docs]
        streams = [[w.value if i in keep else None if j == 0 else False
                    for i,w in enumerate(d.words)] for j,(d,keep) in enumerate(zip(docs,allowed))]
        units = [[(ids,s) for ids,s in group if ids[0] in keep]
                 for group,keep in zip(chunks, allowed)]
        flat = [s for group in units for _,s in group]
        if flat:
            matrix = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1,2)).fit_transform(flat)
        count = len(units[0])
        offset = count
        sections = defaultdict(set)
        for i in sorted(allowed[0]):
            sections[target.words[i].section].add(i)
        hits, sources, own, external = [], [], set(), set()
        best = np.full(count, -np.inf)
        def pct(indices, base=None):
            base = allowed[0] if base is None else base
            return round(100*len(indices & base)/len(base), 4) if base else None

        for k, ref in enumerate(refs, 1):
            covered = set()
            longest, runs = sequences(streams[0], streams[k], n)
            def add(method, a, b, value):
                hits.append(dict(source=k, method=method, value=round(float(value),6),
                                 target=passage(target,a), reference=passage(ref,b)))
            for i,j,length in runs:
                covered.update(range(i,i+length))
                add("Exact words", range(i,i+length), range(j,j+length), length)
            (own if ref.own else external).update(covered)
            group = units[k]
            cosines = []
            if count and group:
                lsh = MinHashLSH(threshold=.5, num_perm=64)
                for j, (_,s) in enumerate(group):
                    lsh.insert(j, hashes[s])
                sparse = (matrix[:count] @ matrix[offset:offset+len(group)].T).tocsr()
                if semantic:
                    def embeddings(items):
                        return np.asarray([vectors[s] for _,s in items], dtype="float32")
                    x = embeddings(group)
                    index = faiss.IndexFlatIP(x.shape[1])
                    index.add(x)
                    scores, neighbors = index.search(embeddings(units[0]), 1)
                    best = np.maximum(best, scores[:,0])
                    cosines = scores[:,0].astype(float).tolist()
                for i,(ids,s) in enumerate(units[0]):
                    row = sparse[i:i+1]
                    if row.nnz and row.data.max() >= .45:
                        j = row.indices[row.data.argmax()]
                        add("TF-IDF", ids, group[j][0], row.data.max())
                    candidates = lsh.query(hashes[s])
                    if candidates:
                        est,j = max((hashes[s].jaccard(hashes[group[j][1]]),j) for j in candidates)
                        if est >= .5:
                            add("MinHash", ids, group[j][0], est)
                    if semantic and scores[i,0] >= cutoff:
                        other, t = group[neighbors[i,0]]
                        method = "Possible paraphrase" if sequences(s.split(), t.split(), n)[0] < n and s != t else "Semantic"
                        add(method, ids, other, scores[i,0])
            offset += len(group)
            sources.append(dict(id=k, **metadata(ref), eligible=len(allowed[k]), matched=len(covered),
                                exact=pct(covered), longest=longest,
                                semantic_mean=float(np.mean(cosines)) if cosines else None,
                                sections={s:pct(covered,v) for s,v in sections.items()}))
        union = own | external
        exact = pct(union)
        return dict(eligible=len(allowed[0]), matched=len(union), exact=exact,
                    self_similarity=pct(own), external=pct(external),
                    review=exact >= threshold if exact is not None else None,
                    sections={s:pct(union,v) for s,v in sections.items()},
                    semantic_cosines=best[np.isfinite(best)].tolist(),
                    sources=sorted(sources,key=lambda s:-s["matched"]), hits=hits)

    versions = {"python":sys.version.split()[0], "sqlite":sqlite3.sqlite_version}
    for package in ("pymupdf","python-docx","nltk","numpy","scikit-learn","datasketch","torch","faiss-cpu","sentence-transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    before = score([])
    return dict(target=metadata(target), versions=versions,
                settings=dict(n=n, exclude=list(exclude), semantic=semantic, cutoff=cutoff,
                              threshold=threshold, model=MODEL if semantic else None,
                              revision=REV if semantic else None, tfidf=.45, minhash=.5, permutations=64, seed=1),
                before=before, after=score(exclude) if exclude and any(w.kind in exclude for d in docs for w in d.words) else before)
