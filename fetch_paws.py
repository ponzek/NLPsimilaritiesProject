"""Explicit public data download. No manuscript input."""
import csv
import json
from urllib.request import urlopen
from urllib.parse import urlencode
from analyzer.engine import sentences
from analyzer.ingest import read


def fetch():
    rows = []
    for split in ("validation","test"):
        params = urlencode(dict(dataset="google-research-datasets/paws",config="labeled_final",
                                split=split,offset=0,length=100))
        with urlopen("https://datasets-server.huggingface.co/rows?"+params,timeout=45) as resp:
            for item in json.load(resp)["rows"]:
                row = item["row"]
                pair = [row["sentence1"],row["sentence2"]]
                if all(len(list(sentences(read("sample.txt",s.encode()))))==1 for s in pair):
                    rows.append([split,"PAWS-"+str(row["id"]),row["label"],*pair])
    with open("paws.csv","w",encoding="utf-8",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["split","kind","label","target","source"])
        writer.writerows(rows)
    print(len(rows),"single-chunk pairs saved")


if __name__=="__main__":
    fetch()
