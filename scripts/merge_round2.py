#!/usr/bin/env python
"""Merge round-2 result zips (several notebooks) into one directory: python scripts/merge_round2.py out_merged zip1 zip2 ...
Afterwards: python src/analyze_round2.py --main results/main_run/predictions.npz --r2 out_merged"""
import sys, os, pickle, zipfile, io
out, zips = sys.argv[1], sys.argv[2:]; os.makedirs(out, exist_ok=True); P = {}
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "round2_run")
if os.path.exists(base + "/round2_preds.pkl"): P.update(pickle.load(open(base + "/round2_preds.pkl", "rb")))   # earlier round-2 results
for z in zips:
    zf = zipfile.ZipFile(z)
    if "round2_preds.pkl" in zf.namelist():
        d = pickle.load(io.BytesIO(zf.read("round2_preds.pkl")))
        for k, v in d.items():
            if isinstance(v, dict) and isinstance(k, str) and k in P: P[k].update(v)
            else: P[k] = v
    for n in ("test_meta.npz",):
        if n in zf.namelist(): open(os.path.join(out, n), "wb").write(zf.read(n))
pickle.dump(P, open(out + "/round2_preds.pkl", "wb"))
if not os.path.exists(out + "/test_meta.npz") and os.path.exists(base + "/test_meta.npz"): open(out + "/test_meta.npz", "wb").write(open(base + "/test_meta.npz", "rb").read())
print("merged", len(P), "entries into", out)
