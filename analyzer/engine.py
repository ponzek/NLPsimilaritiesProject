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
        lengths.append(lengths[last] + 1)
        ends.append(i)
        p = last
        while p >= 0 and token not in edges[p]:
            edges[p][token] = cur
            p = links[p]
        if p >= 0:
            q = edges[p][token]
            if lengths[p] + 1 == lengths[q]:
                links[cur] = q
            else:
                clone = len(edges)
                edges.append(edges[q].copy())
                links.append(links[q])
                lengths.append(lengths[p] + 1)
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
            if size >= n and (i + 1 == len(target) or target[i + 1] not in edges[state]):
                runs.append((i + 1 - size, ends[state] + 1 - size, size))
    return longest, runs


def _split_by_tokens(pairs, tokenizer, max_tokens):
    if len(pairs) < 3:
        return
    text = " ".join(w.value for _, w in pairs)
    if tokenizer is None or (len(pairs) <= 55 and len(text) <= 350):
        yield [j for j, _ in pairs], text
        return
    if len(tokenizer.encode(text, add_special_tokens=True)) <= max_tokens:
        yield [j for j, _ in pairs], text
        return
    if len(pairs) <= 5:
        yield [j for j, _ in pairs], text
        return
    mid = len(pairs) // 2
    if mid >= 3:
        yield from _split_by_tokens(pairs[:mid], tokenizer, max_tokens)
    if len(pairs) - mid >= 3:
        yield from _split_by_tokens(pairs[mid:], tokenizer, max_tokens)


def sentences(doc, allowed=None, max_words=100, tokenizer=None, max_tokens=240):
    for _, group in groupby(enumerate(doc.words), key=lambda p: p[1].sentence):
        pairs = list(group)
        if allowed is not None:
            pairs = [(j, w) for j, w in pairs if j in allowed]
        for i in range(0, len(pairs), max_words):
            chunk = pairs[i:i + max_words]
            if len(chunk) >= 3:
                yield from _split_by_tokens(chunk, tokenizer, max_tokens)


def signature(text):
    words = text.split()
    h = MinHash(num_perm=64, seed=1)
    h.update_batch([(" ".join(words[i:i + 2])).encode() for i in range(len(words) - 1)])
    return h


def _paragraph_bounds(doc, indices):
    first_idx, last_idx = indices[0], indices[-1]
    first, last = doc.words[first_idx], doc.words[last_idx]
    p_lo, p_hi = first.paragraph, last.paragraph
    n_words = len(doc.words)

    i = first_idx
    while i > 0 and doc.words[i - 1].paragraph >= p_lo:
        i -= 1
    para_lo = doc.words[i - 1].end if i > 0 else 0
    while i < n_words and doc.words[i].paragraph <= p_hi:
        i += 1
    para_hi = doc.words[i].start if i < n_words else len(doc.text)

    a, b = first.start, last.end
    lo_sep = max(doc.text.rfind("\n\n", para_lo, a), doc.text.rfind("\f", para_lo, a))
    if lo_sep != -1:
        para_lo = max(para_lo, lo_sep + 1)
    hi_nn = doc.text.find("\n\n", b, para_hi)
    hi_ff = doc.text.find("\f", b, para_hi)
    hi_candidates = [pos for pos in (hi_nn, hi_ff) if pos != -1]
    if hi_candidates:
        para_hi = min(para_hi, min(hi_candidates))

    win_lo = max(para_lo, a - 100)
    win_hi = min(para_hi, b + 100)
    sent_ids = {doc.words[idx].sentence for idx in indices}
    has_cite_word = any(
        w.kind == "citations" and w.sentence in sent_ids
        for w in doc.words[max(0, first_idx - 120):min(n_words, last_idx + 120)]
    )
    return a, b, has_cite_word or bool(CITE.search(doc.text[win_lo:win_hi]))


def passage(doc, indices):
    first, last = doc.words[indices[0]], doc.words[indices[-1]]
    a, b, cited = _paragraph_bounds(doc, list(indices))
    return dict(
        page=first.page,
        end_page=last.page,
        section=first.section,
        end_section=last.section,
        start=a,
        end=b,
        text=doc.text[a:b],
        cited=cited,
    )


def metadata(doc):
    return dict(
        title=doc.title,
        authors=doc.authors,
        doi=doc.doi,
        scope=doc.scope,
        origin=doc.origin,
        own=doc.own,
        words=len(doc.words),
        sha256=hashlib.sha256(doc.text.encode()).hexdigest(),
    )


def analyze(target, refs, n=8, exclude=KINDS, semantic=False, cutoff=.8, threshold=25):
    if not refs or not 5 <= n <= 15 or not 0 <= cutoff <= 1:
        raise ValueError("Check references, n-gram length and semantic cutoff.")
    docs = [target, *refs]
    if semantic:
        import faiss
        faiss.omp_set_num_threads(2)
    enc = encoder() if semantic else None
    tok = getattr(enc, "tokenizer", None) if enc is not None else None

    stages = {}
    has_excluded = bool(exclude) and any(w.kind in exclude for d in docs for w in d.words)
    stage_keys = [()] + ([tuple(exclude)] if has_excluded else [])
    for ex_key in stage_keys:
        ex_set = set(ex_key)
        allowed = [{i for i, w in enumerate(d.words) if w.kind not in ex_set} for d in docs]
        units = [list(sentences(d, allowed=keep, tokenizer=tok)) for d, keep in zip(docs, allowed)]
        stages[ex_key] = (allowed, units)

    texts = list(dict.fromkeys(s for _, units in stages.values() for group in units for _, s in group))
    hashes = {s: signature(s) for s in texts}
    vectors = {}
    if semantic and texts:
        import faiss
        vectors = dict(zip(texts, enc.encode(texts, normalize_embeddings=True,
                                             batch_size=32, show_progress_bar=False)))

    def score(ex_key):
        allowed, units = stages[ex_key]
        ex_set = set(ex_key)
        streams = [
            [w.value if i in keep else None if j == 0 else False for i, w in enumerate(d.words)]
            for j, (d, keep) in enumerate(zip(docs, allowed))
        ]
        flat = [s for group in units for _, s in group]
        if flat:
            matrix = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2)).fit_transform(flat)
        count = len(units[0])
        offset = count
        sections = defaultdict(set)
        for i in sorted(allowed[0]):
            sections[target.words[i].section].add(i)
        hits, sources, own, external = [], [], set(), set()
        best = np.full(count, -np.inf)

        def pct(indices, base=None):
            base = allowed[0] if base is None else base
            return round(100 * len(indices & base) / len(base), 4) if base else None

        for k, ref in enumerate(refs, 1):
            covered = set()
            longest, runs = sequences(streams[0], streams[k], n)

            def add(method, a, b, value):
                hits.append(dict(source=k, method=method, value=round(float(value), 6),
                                 target=passage(target, a), reference=passage(ref, b)))

            for i, j, length in runs:
                covered.update(range(i, i + length))
                add("Exact words", range(i, i + length), range(j, j + length), length)
            (own if ref.own else external).update(covered)
            group = units[k]
            cosines = []
            if count and group:
                lsh = MinHashLSH(threshold=.5, num_perm=64)
                for j, (_, s) in enumerate(group):
                    lsh.insert(j, hashes[s])
                sparse = (matrix[:count] @ matrix[offset:offset + len(group)].T).tocsr()
                if semantic:
                    def embeddings(items):
                        return np.asarray([vectors[s] for _, s in items], dtype="float32")
                    x = embeddings(group)
                    index = faiss.IndexFlatIP(x.shape[1])
                    index.add(x)
                    scores, neighbors = index.search(embeddings(units[0]), 1)
                    scores = np.clip(scores, -1.0, 1.0)
                    best = np.maximum(best, scores[:, 0])
                    cosines = scores[:, 0].astype(float).tolist()
                for i, (ids, s) in enumerate(units[0]):
                    row = sparse[i:i + 1]
                    if row.nnz and row.data.max() >= .45:
                        j = row.indices[row.data.argmax()]
                        add("TF-IDF", ids, group[j][0], row.data.max())
                    candidates = lsh.query(hashes[s])
                    if candidates:
                        est, j = max((hashes[s].jaccard(hashes[group[j][1]]), j) for j in candidates)
                        if est >= .5:
                            add("MinHash", ids, group[j][0], est)
                    if semantic and scores[i, 0] >= cutoff:
                        other, t = group[neighbors[i, 0]]
                        s_toks, t_toks = s.split(), t.split()
                        set_s, set_t = set(s_toks), set(t_toks)
                        overlap = len(set_s & set_t) / max(1, min(len(set_s), len(set_t)))
                        is_paraphrase = (
                            s != t
                            and len(s_toks) >= 5
                            and len(t_toks) >= 5
                            and sequences(s_toks, t_toks, n)[0] < n
                            and overlap < 0.85
                        )
                        method = "Possible paraphrase" if is_paraphrase else "Semantic"
                        add(method, ids, other, scores[i, 0])
            offset += len(group)
            sources.append(dict(id=k, **metadata(ref), eligible=len(allowed[k]), matched=len(covered),
                                exact=pct(covered), longest=longest,
                                semantic_mean=float(np.mean(cosines)) if cosines else None,
                                sections={s: pct(covered, v) for s, v in sections.items()}))
        union = own | external
        exact = pct(union)
        return dict(eligible=len(allowed[0]), matched=len(union), exact=exact,
                    self_similarity=pct(own), external=pct(external),
                    review=exact >= threshold if exact is not None else None,
                    sections={s: pct(union, v) for s, v in sections.items()},
                    semantic_cosines=best[np.isfinite(best)].tolist(),
                    sources=sorted(sources, key=lambda s: -s["matched"]), hits=hits)

    versions = {"python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version}
    for package in ("pymupdf", "python-docx", "nltk", "numpy", "scikit-learn", "datasketch", "torch", "faiss-cpu", "sentence-transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    before = score(())
    return dict(target=metadata(target), versions=versions,
                settings=dict(n=n, exclude=list(exclude), semantic=semantic, cutoff=cutoff,
                              threshold=threshold, model=MODEL if semantic else None,
                              revision=REV if semantic else None, tfidf=.45, minhash=.5, permutations=64, seed=1),
                before=before, after=score(tuple(exclude)) if has_excluded else before)
