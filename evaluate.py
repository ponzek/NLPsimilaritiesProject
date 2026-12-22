"""Pair-level reuse evaluation, end-to-end document checks, and PAN-style text alignment."""
import argparse
import csv
import json
import math
import time
import tracemalloc
from pathlib import Path

import defusedxml.ElementTree as ET
import numpy as np
import psutil
from sklearn.metrics import average_precision_score, roc_auc_score

from analyzer.engine import analyze, sentences, sequences
from analyzer.ingest import read
from analyzer.model import REV, encoder


def _wilson_ci(k, n, z=1.959963984540054):
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def metrics(pairs):
    tp = fp = fn = tn = 0
    for label, pred in pairs:
        tp += int(label and pred)
        fp += int(not label and pred)
        fn += int(label and not pred)
        tn += int(not label and not pred)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        false_positive_rate=fp / max(1, fp + tn),
        false_negative_rate=fn / max(1, fn + tp),
        precision_ci95=_wilson_ci(tp, tp + fp),
        recall_ci95=_wilson_ci(tp, tp + fn),
    )


def _merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(x) for x in merged]


def evaluate(path, semantic):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for split in ("validation", "test"):
        if {r["label"] for r in rows if r["split"] == split} != {"0", "1"}:
            raise ValueError("Both splits require positives and negatives")
    for row in rows:
        a, b = [read("case.txt", row[k].encode()) for k in ("target", "source")]
        row["exact"] = bool(sequences([w.value for w in a.words], [w.value for w in b.words], 8)[1])
    test = [r for r in rows if r["split"] == "test"]
    result = {"exact": metrics((int(r["label"]), r["exact"]) for r in test)}
    if semantic:
        pairs = []
        for r in rows:
            for k in ("target", "source"):
                chunks = list(sentences(read("case.txt", r[k].encode())))
                if len(chunks) != 1:
                    raise ValueError("Use one sentence chunk per field for calibration")
                pairs.append(chunks[0][1])
        vec = encoder().encode(pairs, normalize_embeddings=True, show_progress_bar=False)
        for r, score in zip(rows, np.sum(vec[::2] * vec[1::2], axis=1)):
            r["cosine"] = float(np.clip(score, -1.0, 1.0))

        def measure(split, t):
            return metrics((int(r["label"]), r["cosine"] >= t) for r in rows if r["split"] == split)

        def aucs(split):
            sub = [r for r in rows if r["split"] == split]
            y = [int(r["label"]) for r in sub]
            s = [r["cosine"] for r in sub]
            return float(roc_auc_score(y, s)), float(average_precision_score(y, s))

        threshold = max([i / 100 for i in range(101)], key=lambda t: (measure("validation", t)["f1"], t))
        val_roc, val_pr = aucs("validation")
        test_roc, test_pr = aucs("test")
        result.update(
            revision=REV,
            cutoff=threshold,
            validation=measure("validation", threshold),
            semantic_test=measure("test", threshold),
            validation_roc_auc=round(val_roc, 6),
            validation_pr_auc=round(val_pr, 6),
            test_roc_auc=round(test_roc, 6),
            test_pr_auc=round(test_pr, 6),
        )
    result["cases"] = test
    return result


def pan(root, semantic=False, cutoff=0.8):
    files = {p.name: p for p in root.rglob("*.txt")}
    totals = [0, 0, 0, 0]
    count = 0
    detected_features = 0
    overlap_sum = 0
    allowed_methods = {"Exact words"} | ({"Semantic", "Possible paraphrase"} if semantic else set())

    for xml in root.rglob("*.xml"):
        tree = ET.parse(xml).getroot()
        name = tree.get("reference", "")
        if name not in files:
            continue
        susp_stem = Path(name).stem
        feature_sources = {
            f.get("source_reference")
            for f in tree.findall("feature")
            if f.get("source_reference") in files
        }
        if len(feature_sources) == 1:
            src = next(iter(feature_sources))
        else:
            src = next(
                (s for s in files if s.startswith("source-document") and xml.stem == f"{susp_stem}-{Path(s).stem}"),
                None,
            )
        if not src:
            continue
        a, b = [read(k, files[k].read_bytes()) for k in (name, src)]
        truth, true_spans, pred, pred_spans = set(), [], set(), []
        for feature in tree.findall("feature"):
            if feature.get("source_reference") == src and "this_offset" in feature.attrib:
                i = int(feature.get("this_offset"))
                length = int(feature.get("this_length"))
                truth.update(range(i, i + length))
                true_spans.append((i, i + length))
        res = analyze(a, [b], exclude=[], semantic=semantic, cutoff=cutoff)
        for h in res["after"]["hits"]:
            if h["method"] in allowed_methods:
                s0, e0 = h["target"]["start"], h["target"]["end"]
                pred.update(range(s0, e0))
                pred_spans.append((s0, e0))
        merged_pred = _merge_intervals(pred_spans)
        for t0, t1 in true_spans:
            overlaps = sum(1 for p0, p1 in merged_pred if p0 < t1 and t0 < p1)
            if overlaps:
                detected_features += 1
                overlap_sum += overlaps
        for j, v in enumerate([len(pred & truth), len(pred - truth), len(truth - pred), max(0, len(a.text) - len(truth | pred))]):
            totals[j] += v
        count += 1
    if not count:
        raise ValueError("No PAN pair XML and corresponding text found")
    tp, fp, fn, tn = totals
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    granularity = (overlap_sum / detected_features) if detected_features else 1.0
    plagdet = f1 / math.log2(1.0 + granularity)
    return dict(
        pairs=count,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=fp / max(1, fp + tn),
        false_negative_rate=fn / max(1, fn + tp),
        granularity=round(granularity, 6),
        plagdet=round(plagdet, 6),
    )


def evaluate_documents(cases, n=8, semantic=False, cutoff=0.8):
    """End-to-end document benchmark measuring extraction, exact coverage error, passage reuse, runtime, and memory."""
    proc = psutil.Process()
    tracemalloc.start()
    rss_before = proc.memory_info().rss
    t0 = time.perf_counter()

    word_recalls = []
    exact_abs_errors = []
    passage_pairs = []
    per_case = []

    for case in cases:
        target_doc = read(case["name"], case["data"])
        ref_docs = [read(rn, rd, own=own) for rn, rd, own in case["refs"]]
        rep = analyze(target_doc, ref_docs, n=n, semantic=semantic, cutoff=cutoff)
        after = rep["after"]
        if "expected_words" in case and case["expected_words"] > 0:
            word_recalls.append(min(1.0, len(target_doc.words) / case["expected_words"]))
        if "expected_exact" in case and after["exact"] is not None:
            exact_abs_errors.append(abs(after["exact"] - case["expected_exact"]))
        for p_case in case.get("passage_checks", []):
            needle = p_case["substring"].casefold()
            hit_found = any(
                needle in h["target"]["text"].casefold()
                for h in after["hits"]
                if h["method"] in p_case.get("methods", {"Exact words", "Semantic", "Possible paraphrase"})
            )
            passage_pairs.append((int(p_case["label"]), bool(hit_found)))
        per_case.append(
            dict(
                name=case["name"],
                words=len(target_doc.words),
                eligible=after["eligible"],
                exact=after["exact"],
            )
        )

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = proc.memory_info().rss

    out = dict(
        cases=per_case,
        runtime_seconds=round(elapsed, 4),
        peak_python_mb=round(peak_bytes / (1024 * 1024), 3),
        rss_delta_mb=round((rss_after - rss_before) / (1024 * 1024), 3),
        mean_word_extraction_ratio=round(sum(word_recalls) / max(1, len(word_recalls)), 4) if word_recalls else None,
        exact_coverage_mae_pp=round(sum(exact_abs_errors) / max(1, len(exact_abs_errors)), 4) if exact_abs_errors else None,
    )
    if passage_pairs:
        out["passage_metrics"] = metrics(passage_pairs)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="samples/pairs.csv")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--pan", type=Path)
    args = parser.parse_args()
    print(json.dumps(pan(args.pan, semantic=args.semantic) if args.pan else evaluate(args.pairs, args.semantic), indent=2))
