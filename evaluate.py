"""Pair-level reuse evaluation and PAN-style target character coverage."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from analyzer.engine import analyze, sequences
from analyzer.ingest import read
from analyzer.model import encoder, REV


def metrics(pairs):
    tp = fp = fn = tn = 0
    for label,pred in pairs:
        tp += int(label and pred)
        fp += int(not label and pred)
        fn += int(label and not pred)
        tn += int(not label and not pred)
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),false_positive_rate=fp/max(1,fp+tn))


def evaluate(path, semantic):
    with open(path,encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for split in ("validation","test"):
        if {r["label"] for r in rows if r["split"]==split} != {"0","1"}:
            raise ValueError("Both splits require positives and negatives")
    for row in rows:
        a,b = [read("case.txt",row[k].encode()) for k in ("target","source")]
        row["exact"] = bool(sequences([w.value for w in a.words],[w.value for w in b.words],8)[1])
    test = [r for r in rows if r["split"]=="test"]
    result = {"exact":metrics((int(r["label"]),r["exact"]) for r in test)}
    if semantic:
        from analyzer.engine import sentences
        pairs = []
        for r in rows:
            for k in ("target","source"):
                chunks = list(sentences(read("case.txt",r[k].encode())))
                if len(chunks)!=1:
                    raise ValueError("Use one sentence chunk per field for calibration")
                pairs.append(chunks[0][1])
        vec = encoder().encode(pairs,normalize_embeddings=True,show_progress_bar=False)
        for r,score in zip(rows,np.sum(vec[::2]*vec[1::2],axis=1)):
            r["cosine"] = float(score)
        def measure(split,t):
            return metrics((int(r["label"]),r["cosine"]>=t) for r in rows if r["split"]==split)
        threshold = max([i/100 for i in range(101)],key=lambda t:(measure("validation",t)["f1"],t))
        result.update(revision=REV,cutoff=threshold,validation=measure("validation",threshold),
                      semantic_test=measure("test",threshold))
    result["cases"] = test
    return result


def pan(root):
    files = {p.name:p for p in root.rglob("*.txt")}
    totals = [0,0,0,0]
    count = 0
    for xml in root.rglob("*.xml"):
        tree = ET.parse(xml).getroot()
        name = tree.get("reference","")
        if name not in files:
            continue
        src = next((s for s in files if s.startswith("source-document") and s[:-4] in xml.stem),None)
        if not src:
            continue
        a,b = [read(k,files[k].read_bytes()) for k in (name,src)]
        truth,pred = set(),set()
        for feature in tree.findall("feature"):
            if feature.get("source_reference")==src and "this_offset" in feature.attrib:
                i = int(feature.get("this_offset"))
                truth.update(range(i,i+int(feature.get("this_length"))))
        for h in analyze(a,[b],exclude=[])["after"]["hits"]:
            if h["method"]=="Exact words":
                pred.update(range(h["target"]["start"],h["target"]["end"]))
        for j,v in enumerate([len(pred&truth),len(pred-truth),len(truth-pred),len(a.text)-len(truth|pred)]):
            totals[j]+=v
        count+=1
    if not count:
        raise ValueError("No PAN pair XML and corresponding text found")
    tp,fp,fn,tn = totals
    return dict(pairs=count,tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),false_positive_rate=fp/max(1,fp+tn))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs",default="samples/pairs.csv")
    parser.add_argument("--semantic",action="store_true")
    parser.add_argument("--pan",type=Path)
    args = parser.parse_args()
    print(json.dumps(pan(args.pan) if args.pan else evaluate(args.pairs,args.semantic),indent=2))
