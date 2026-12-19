import pickle, numpy as np, pandas as pd
P=pickle.load(open("preds.pkl","rb")); DOMS=["qa","dialogue","summarization"]; n=600
seeds={"small":[1,2,3],"nli":[1,2,3],"base":[1,2]}
def corr_vec(t,c,d,var="orig"):  # per-item pair correctness averaged over seeds
    return np.mean([ ((P[(t,c,s)][d][var][1::2]>P[(t,c,s)][d][var][0::2])+0.5*(P[(t,c,s)][d][var][1::2]==P[(t,c,s)][d][var][0::2])) for s in seeds[t]],axis=0)
rs=np.random.RandomState(3); IX=[rs.randint(0,n,n) for _ in range(5000)]
C=[("Small full - small response-only",("small","full"),("small","hyp")),("NLI-init full - small response-only",("nli","full"),("small","hyp")),("Base full - base response-only",("base","full"),("base","hyp")),
   ("Small +aug (random) - small full",("small","aug_rand"),("small","full")),("Small +aug (random+similar) - small full",("small","aug_hard"),("small","full")),("Small PoE - small full",("small","poe"),("small","full")),
   ("Base +aug - base full",("base","aug_hard"),("base","full"))]
out=[]
for nm,A,B in C:
    r={"Contrast":nm}
    for d in DOMS:
        a,b=corr_vec(*A,d),corr_vec(*B,d); diff=a-b; bs=np.array([diff[i].mean() for i in IX]); r[d]=f"{diff.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]"
    out.append(r)
D=pd.DataFrame(out); print(D.to_string(index=False)); D.to_csv("pairwise_contrasts.csv",index=False)
# appendix tables
S=pd.read_csv("metrics_summary.csv"); o=S[S.variant=="orig"]
nm={"small":"Small","nli":"NLI-init","base":"Base"}; lb={"hyp":"response-only","full":"full","aug_rand":"+aug (random)","aug_hard":"+aug (random+similar)","poe":"PoE"}
lines=["| Model | QA F1 | QA ECE | Dial. F1 | Dial. ECE | Summ. F1 | Summ. ECE |","|---|---|---|---|---|---|---|"]
for (t,c),g in o.groupby(["model","cond"]):
    g=g.set_index("domain"); lines.append(f"| {nm[t]}, {lb[c]} | "+" | ".join(f"{g.loc[d,'f1_mean']:.3f} | {g.loc[d,'ece_mean']:.3f}" for d in DOMS)+" |")
open("app_f1ece.md","w").write("\n".join(lines))
R=pd.read_csv("metrics_runs.csv"); R=R[R.variant=="orig"]
l2=["| Model | Seed | QA | Dialogue | Summarization |","|---|---|---|---|---|"]
for (t,c,s),g in R.groupby(["model","cond","seed"]):
    g=g.set_index("domain"); l2.append(f"| {nm[t]}, {lb[c]} | {s} | "+" | ".join(f"{g.loc[d,'auroc']:.3f}" for d in DOMS)+" |")
open("app_perseed.md","w").write("\n".join(l2))
T=pd.read_csv("stats_tests.csv"); dn={"qa":"QA","dialogue":"Dialogue","summarization":"Summ."}
l3=["| Contrast | Task | Difference | 95% interval | p | p (Holm) |","|---|---|---|---|---|---|"]
for r in T.itertuples(): l3.append(f"| {r.comparison} | {dn[r.domain]} | {r.diff:+.3f} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.p:.3f} | {r.p_holm:.3f} |")
open("app_tests.md","w").write("\n".join(l3)); print(len(l2)-2,"per-seed rows;",len(l3)-2,"test rows")
