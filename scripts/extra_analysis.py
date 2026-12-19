#!/usr/bin/env python
"""Exploratory contrasts computed after the main run (B=2000, unadjusted) and per-cell HaluBench intervals.
Usage: python scripts/extra_analysis.py <results_dir>   (needs preds.pkl and hb_labels.pkl from run_all.py)"""
import sys, pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
d_ = sys.argv[1] if len(sys.argv) > 1 else "out"
P = pickle.load(open(d_ + "/preds.pkl", "rb")); HY = pickle.load(open(d_ + "/hb_labels.pkl", "rb")); DOMS = ["qa", "dialogue", "summarization"]
rs = np.random.RandomState(1); B, n = 2000, 600
IX = [np.concatenate([2 * i, 2 * i + 1]) for i in (rs.randint(0, n, n) for _ in range(B))]; y = np.tile([0, 1], n)
series = lambda t, c, var, d: [v[d][var] for (a, b, s), v in sorted(P.items()) if a == t and b == c and var in v[d]]
def comp(A, Bk, d):
    pa, pb = series(*A, d), series(*Bk, d)
    va = np.array([np.mean([roc_auc_score(y[r], p[r]) for p in pa]) for r in IX]); vb = np.array([np.mean([roc_auc_score(y[r], p[r]) for p in pb]) for r in IX]); df = va - vb
    return np.mean([roc_auc_score(y, p) for p in pa]) - np.mean([roc_auc_score(y, p) for p in pb]), np.percentile(df, 2.5), np.percentile(df, 97.5)
C = [("base full - base response-only", ("base", "full", "orig"), ("base", "hyp", "orig")), ("base +aug - base response-only", ("base", "aug_hard", "orig"), ("base", "hyp", "orig")),
     ("nli full - small response-only", ("nli", "full", "orig"), ("small", "hyp", "orig")), ("nli +aug - small response-only", ("nli", "aug_hard", "orig"), ("small", "hyp", "orig")),
     ("base response-only - small response-only", ("base", "hyp", "orig"), ("small", "hyp", "orig")), ("base full: orig - random source", ("base", "full", "orig"), ("base", "full", "rand")),
     ("base +aug: orig - similar source", ("base", "aug_hard", "orig"), ("base", "aug_hard", "hard"))]
rows = [dict(contrast=nm, domain=d, diff=r[0], ci_low=r[1], ci_high=r[2]) for nm, A, Bk in C for d in DOMS for r in [comp(A, Bk, d)]]
pd.DataFrame(rows).round(4).to_csv(d_ + "/extra_exploratory_tests.csv", index=False)
rs = np.random.RandomState(2); res = []
for (t, c) in sorted({(t, c) for (t, c, s) in P}):
    for src, yy in HY.items():
        ps = [v["hb"][src] for (a, b, s), v in sorted(P.items()) if a == t and b == c]; m = len(yy)
        bs = [np.mean([roc_auc_score(yy[r], p[r]) for p in ps]) for r in (rs.randint(0, m, m) for _ in range(300)) if len(set(yy[r])) > 1]
        res.append((t, c, src, np.mean([roc_auc_score(yy, p) for p in ps]), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
H = pd.DataFrame(res, columns=["model", "cond", "source", "auroc", "ci_low", "ci_high"]).round(4); H.to_csv(d_ + "/halubench_cells_ci.csv", index=False)
print("cells", len(H), "| CI low > 0.5:", (H.ci_low > .5).sum(), "| CI high < 0.5:", (H.ci_high < .5).sum(), "| max AUROC", H.auroc.max())
