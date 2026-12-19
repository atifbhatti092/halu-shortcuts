#!/usr/bin/env python
"""Analyse round 2 and add the length-stratified analysis of the main run.
python src/analyze_round2.py --main results/main_run/predictions.npz --r2 out_r2 [--outdir out_r2/analysis]"""
import argparse, os, pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--main", default="results/main_run/predictions.npz"); ap.add_argument("--r2", default="out_r2"); ap.add_argument("--outdir", default=None)
A = ap.parse_args()
if not os.path.exists(A.main):
    for c in [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "main_run", "predictions.npz"), "results/main_run/predictions.npz"]:
        if os.path.exists(c): A.main = c; break
    else: raise SystemExit("Main-run predictions not found: pass --main <path to results/main_run/predictions.npz>")
OUT = A.outdir or A.r2 + "/analysis"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
DOMS = ["qa", "dialogue", "summarization"]; DN = {"qa": "QA", "dialogue": "Dialogue", "summarization": "Summarization"}
LB = {"hyp": "response-only", "full": "full", "aug_hard": "+aug (random+similar)", "aug_rand": "+aug (random)", "poe": "PoE", "rct": "RCT", "rctq": "RCT-Q"}; NM = {"small": "Small", "nli": "NLI-init", "base": "Base"}
if A.main.endswith(".npz"):
    Z = np.load(A.main); M = {}
    for k in Z.files:
        p = k.split("|")
        if len(p) == 5 and p[3] in DOMS: M.setdefault((p[0], p[1], int(p[2])), {}).setdefault(p[3], {})[p[4]] = Z[k]
else: M = pickle.load(open(A.main, "rb"))
R2 = pickle.load(open(A.r2 + "/round2_preds.pkl", "rb")) if os.path.exists(A.r2 + "/round2_preds.pkl") else {}
META = np.load(A.r2 + "/test_meta.npz") if os.path.exists(A.r2 + "/test_meta.npz") else None
yy = lambda p: np.tile([0, 1], len(p) // 2)
auc = lambda p, rows=None: roc_auc_score(yy(p) if rows is None else yy(p)[rows], p if rows is None else p[rows])
ms = lambda v: f"{np.mean(v):.3f}" + (f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")
def runs(P, t, c): return [v for (a, b, s), v in sorted(((k, v) for k, v in P.items() if isinstance(k, tuple) and len(k) == 3 and k[0] == t and k[1] == c), key=lambda x: x[0])]
def md(df, name): df.to_csv(f"{OUT}/{name}.csv", index=False); open(f"{OUT}/{name}.md", "w").write(df.to_markdown(index=False)); print(f"\n== {name} ==\n" + df.to_string(index=False))

# A. data scaling
fr = [0.125, 0.25, 0.5]; sc = {c: {} for c in ["hyp", "full", "aug_hard"]}; rows = []
for c in sc:
    for d in DOMS:
        for f in fr:
            r = [v for k, v in R2.items() if isinstance(k, tuple) and k[0] == "scale%.3f" % f and k[1] == c]
            if r: sc[c][(d, f)] = [auc(x[d]["orig"]) for x in r]; sc[c][(d, f, "sens")] = [auc(x[d]["orig"]) - auc(x[d]["rand"]) for x in r if "rand" in x[d]]
        r = runs(M, "small", c)
        if r: sc[c][(d, 1.0)] = [auc(x[d]["orig"]) for x in r]; sc[c][(d, 1.0, "sens")] = [auc(x[d]["orig"]) - auc(x[d]["rand"]) for x in r if "rand" in x[d]]
for c in sc:
    for d in DOMS:
        for f in fr + [1.0]:
            if (d, f) in sc[c]: rows.append({"Condition": LB[c], "Task": DN[d], "Training share": f, "AUROC": ms(sc[c][(d, f)]), "AUROC loss, random wrong source": ms(sc[c][(d, f, "sens")]) if sc[c].get((d, f, "sens")) else "-"})
if rows:
    md(pd.DataFrame(rows), "scaling_table")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, d in zip(axs, DOMS):
        for c, col in zip(sc, ["#7f7f7f", "#4c78a8", "#e45756"]):
            xs = [f for f in fr + [1.0] if (d, f) in sc[c]]
            ax.errorbar(xs, [np.mean(sc[c][(d, f)]) for f in xs], yerr=[np.std(sc[c][(d, f)], ddof=1) if len(sc[c][(d, f)]) > 1 else 0 for f in xs], marker="o", capsize=2, color=col, label=LB[c])
        ax.set_xscale("log", base=2); ax.set_xticks(fr + [1.0]); ax.set_xticklabels(["1/8", "1/4", "1/2", "1"]); ax.set_xlabel("share of training items"); ax.set_title(DN[d])
    axs[0].set_ylabel("AUROC"); axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT + "/fig_scaling.png", bbox_inches="tight"); fig.savefig(OUT + "/fig_scaling.pdf", bbox_inches="tight"); plt.close(fig)
# B. epochs (3 epochs vs the 1-epoch main run, same seeds 1 and 2)
rows = []
for t, c, key in [("small", "hyp", "ep3"), ("small", "full", "ep3"), ("small", "aug_hard", "ep3"), ("small", "poe", "ep3"), ("small", "rct", "ep3"), ("small", "rctq", "ep3"), ("nli", "full", "ep3nli")]:
    e1 = [v for (a, b, s), v in M.items() if a == t and b == c and s in (1, 2)]; e3 = [v for k, v in R2.items() if isinstance(k, tuple) and k[0] == key and k[1] == c]
    for d in DOMS:
        if e3:
            sens = lambda E: ms([auc(x[d]["orig"]) - auc(x[d]["rand"]) for x in E if "rand" in x[d]]) if c != "hyp" else "-"
            rows.append({"Model": f"{NM[t]}, {LB[c]}", "Task": DN[d], "AUROC, 1 epoch": ms([auc(x[d]["orig"]) for x in e1]) if e1 else "-", "AUROC, 3 epochs": ms([auc(x[d]["orig"]) for x in e3]),
                         "Loss with random wrong source, 1 epoch": sens(e1) if e1 else "-", "Loss with random wrong source, 3 epochs": sens(e3)})
if rows: md(pd.DataFrame(rows), "epochs_table")
# B3. transfer to HaluBench (seed 1, 3 epochs) and response-ambiguity stratification
if os.path.exists(A.r2 + "/hb_labels.pkl"):
    HY = pickle.load(open(A.r2 + "/hb_labels.pkl", "rb")); rs_ = np.random.RandomState(3); rows = []
    for c in ["hyp", "full", "poe", "rct"]:
        r = [v for k, v in R2.items() if isinstance(k, tuple) and k[0] == "tr3" and k[1] == c and "hb" in v]
        for src, y_ in HY.items():
            if r and src in r[0]["hb"]:
                p_ = np.mean([x["hb"][src] for x in r], axis=0); b_ = [roc_auc_score(y_[i], p_[i]) for i in (rs_.randint(0, len(y_), len(y_)) for _ in range(300)) if len(set(y_[i])) > 1]
                rows.append({"Model": LB[c] if c != "rct" else "RCT", "Source": src, "AUROC": f"{roc_auc_score(y_, p_):.3f} [{np.percentile(b_, 2.5):.3f}, {np.percentile(b_, 97.5):.3f}]"})
    if rows: md(pd.DataFrame(rows).pivot(index="Source", columns="Model", values="AUROC").reset_index(), "rct_halubench_table")
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
pairacc = lambda p: (p[1::2] > p[0::2]).astype(float) + 0.5 * (p[1::2] == p[0::2])
rows = []
for d in DOMS:
    marg = np.mean([np.abs(logit(x[d]["orig"][1::2]) - logit(x[d]["orig"][0::2])) for x in runs(M, "small", "hyp")[:2]], axis=0); low = marg <= np.quantile(marg, .25)
    row_ = {"Task": DN[d], "Low-margin items": int(low.sum())}
    for nm, P_, t_, c_, ss in [("Response-only (held-out seed)", M, "small", "hyp", [3]), ("Small full", M, "small", "full", None), ("Small +aug", M, "small", "aug_hard", None), ("Small PoE", M, "small", "poe", None), ("NLI-init full", M, "nli", "full", None), ("Base response-only", M, "base", "hyp", None), ("Base full", M, "base", "full", None),
                               ("Response-only 3 ep", R2, "ep3", "hyp", None), ("Full 3 ep", R2, "ep3", "full", None), ("PoE 3 ep", R2, "ep3", "poe", None), ("+aug 3 ep", R2, "ep3", "aug_hard", None), ("RCT 3 ep", R2, "ep3", "rct", None)]:
        rr = [v for k, v in P_.items() if isinstance(k, tuple) and k[0] == t_ and k[1] == c_ and (ss is None or k[2] in ss)]
        if rr: pa_ = np.mean([pairacc(x[d]["orig"]) for x in rr], axis=0); row_[nm] = f"{pa_[low].mean():.3f} | {pa_[~low].mean():.3f}"
    rows.append(row_)
md(pd.DataFrame(rows).set_index("Task").T.reset_index().rename(columns={"index": "Model (pairwise accuracy: lowest-margin 25% | rest)"}), "ambiguity_stratified")
# B2. large model
rows = []
for c in ["hyp", "full"]:
    L = [v for k, v in R2.items() if isinstance(k, tuple) and k[0] == "large2ep" and k[1] == c]
    for d in DOMS:
        if L: rows.append({"Model": f"DeBERTa-v3-large, {LB[c]}", "Task": DN[d], "Runs": len(L), "AUROC": ms([auc(x[d]["orig"]) for x in L]), "Loss with random wrong source": ms([auc(x[d]["orig"]) - auc(x[d]["rand"]) for x in L if "rand" in x[d]]) if c == "full" else "-"})
if rows: md(pd.DataFrame(rows), "large_table")
# C. LLM judge
rs = np.random.RandomState(0); rows = []
for k, S in R2.items():
    if isinstance(k, str) and k.startswith("llm|"):
        for d in DOMS:
            if (d, "src") not in S: continue
            m2 = len(S[(d, "src")]); y = np.tile([0, 1], m2 // 2); ix = [np.concatenate([2 * i, 2 * i + 1]) for i in (rs.randint(0, m2 // 2, m2 // 2) for _ in range(1000))]
            def ci(p): b = [roc_auc_score(y[r], p[r]) for r in ix]; return f"{roc_auc_score(y, p):.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
            row = {"Model": k[4:].split("/")[-1], "Task": DN[d], "With source": ci(S[(d, "src")]), "Wrong source": ci(S[(d, "src_rand")]) if (d, "src_rand") in S else "-", "Response-only prompt": ci(S[(d, "resp")]) if (d, "resp") in S else "-"}
            for t, c in [("small", "hyp"), ("small", "full")]:
                r = runs(M, t, c); row[f"Fine-tuned {t} {LB[c]} (same items)"] = ms([roc_auc_score(y, x[d]["orig"][:m2]) for x in r]) if r else "-"
            rows.append(row)
if rows: md(pd.DataFrame(rows), "llm_table")
# D. length-stratified analysis of the main run
if META is not None:
    rows = []; sub = {}
    for d in DOMS:
        F = META[d + "_feats"]; wf, wh = F[0::2, 0], F[1::2, 0]; rel = (wh - wf) / np.maximum(np.maximum(wh, wf), 1)
        sub[d] = {"all": np.ones(len(wf), bool), "length-matched (|diff| <= 10%)": np.abs(rel) <= .10, "hallucinated shorter": rel < 0}
    cfg = [("small", "hyp"), ("small", "full"), ("small", "aug_hard"), ("small", "poe"), ("nli", "full"), ("base", "hyp"), ("base", "full")]
    for d in DOMS:
        F = META[d + "_feats"]
        for sn, mask in sub[d].items():
            idx = np.flatnonzero(mask); rr = np.concatenate([2 * idx, 2 * idx + 1])
            if len(idx) < 20 or len(set(yy(F[:, 0])[rr])) < 2: continue
            row = {"Task": DN[d], "Subset": sn, "Items": len(idx), "Length-only": f"{roc_auc_score(yy(F[:, 0])[rr], F[rr, 0]):.3f}"}
            for t, c in cfg:
                r = runs(M, t, c)
                if r: row[f"{NM[t]} {LB[c]}"] = ms([roc_auc_score(yy(x[d]["orig"])[rr], x[d]["orig"][rr]) for x in r])
            rows.append(row)
    md(pd.DataFrame(rows), "length_stratified")
