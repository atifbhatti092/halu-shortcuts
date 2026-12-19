#!/usr/bin/env python
"""Recreate the exact HaluEval train/test splits used in the paper from the official GitHub release (MIT licence).
   python scripts/make_splits.py            # downloads data_raw/*.json, writes data/halueval_splits/*.jsonl, then verifies them
Requires: pip install datasets numpy   (the 'datasets' library defines the shuffle with seed 0 that was used in the experiments)."""
import json, os, sys, urllib.request, numpy as np
from datasets import Dataset
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); RAW = os.path.join(ROOT, "data_raw"); OUT = os.path.join(ROOT, "data", "halueval_splits")
URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/{}_data.json"
NTR = {"qa": 2000, "dialogue": 2000, "summarization": 1000}; NTE = 600
os.makedirs(RAW, exist_ok=True); os.makedirs(OUT, exist_ok=True)
def norm(d, x):
    if d == "qa": return dict(source=x["knowledge"], faithful=f'{x["question"]} {x["right_answer"]}', hallucinated=f'{x["question"]} {x["hallucinated_answer"]}')
    if d == "summarization": return dict(source=x["document"], faithful=x["right_summary"], hallucinated=x["hallucinated_summary"])
    return dict(source=x["knowledge"], faithful=x["right_response"], hallucinated=x["hallucinated_response"])
for d in NTR:
    fp = os.path.join(RAW, f"{d}_data.json")
    if not os.path.exists(fp): urllib.request.urlretrieve(URL.format(d), fp)
    rows = [dict(json.loads(l), orig_index=i) for i, l in enumerate(open(fp, encoding="utf-8"))]
    ds = Dataset.from_list(rows).shuffle(seed=0)
    for split, idx in (("train", range(NTR[d])), ("test", range(len(ds) - NTE, len(ds)))):
        with open(os.path.join(OUT, f"{d}_{split}.jsonl"), "w", encoding="utf-8") as f:
            for x in ds.select(list(idx)):
                f.write(json.dumps({"task": d, "split": split, **norm(d, x), **{k: v for k, v in x.items()}}, ensure_ascii=False) + "\n")
    print(d, "train", NTR[d], "test", NTE)
print("done; now run: python scripts/verify_data.py")
