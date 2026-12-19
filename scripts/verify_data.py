#!/usr/bin/env python
"""Check that data/halueval_splits/*.jsonl are the exact test items used in the experiments:
the response-length, overlap and digit features recomputed here must equal results/round2_run/test_meta.npz."""
import json, os, sys, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.argv = [sys.argv[0], "--smoke"]; sys.path.insert(0, os.path.join(ROOT, "src"))
import run_all as R
M = np.load(os.path.join(ROOT, "results", "round2_run", "test_meta.npz")); ok = True
for d in ["qa", "dialogue", "summarization"]:
    te = [json.loads(l) for l in open(os.path.join(ROOT, "data", "halueval_splits", f"{d}_test.jsonl"), encoding="utf-8")]
    S = dict(P=np.array([r["source"] for r in te], dtype=object), G=np.array([r["faithful"] for r in te], dtype=object), B=np.array([r["hallucinated"] for r in te], dtype=object))
    p, h, _ = R.base_rows(S); same = np.array_equal(R.feats(p, h), M[d + "_feats"]); ok &= same
    print(f"{d}: {len(te)} test items, identical to the experiments: {same}")
print("DATA VERIFIED" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
