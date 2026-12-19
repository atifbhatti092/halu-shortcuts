import pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
M=pickle.load(open("/home/claude/res/preds.pkl","rb")); R2=pickle.load(open("round2_preds.pkl","rb")); DOMS=["qa","dialogue","summarization"]
n=600; y=np.tile([0,1],n); rs=np.random.RandomState(7); IX=[rs.randint(0,n,n) for _ in range(2000)]
pa=lambda p:(p[1::2]>p[0::2]).astype(float)+0.5*(p[1::2]==p[0::2])
def get(P,t,c,s_list): return [P[(t,c,s)] for s in s_list]
cfg=[("Small, response-only (1 ep)",M,"small","hyp",[1,2,3]),("Small, full (1 ep)",M,"small","full",[1,2,3]),("NLI-init, full (1 ep)",M,"nli","full",[1,2,3]),("Base, response-only (1 ep)",M,"base","hyp",[1,2]),("Base, full (1 ep)",M,"base","full",[1,2]),
     ("Small, response-only (3 ep)",R2,"ep3","hyp",[1,2]),("Small, full (3 ep)",R2,"ep3","full",[1,2])]
rows=[]
for nm,P,t,c,ss in cfg:
    r={"Model":nm}
    for d in DOMS:
        runs=[P[(t,c,s)][d] for s in ss]
        a0=np.mean([roc_auc_score(y,x["orig"]) for x in runs]); p0=np.mean([pa(x["orig"]).mean() for x in runs])
        if "rand" in runs[0]:
            pr=[x["rand"] for x in runs]; a1=np.mean([roc_auc_score(y,p) for p in pr]); b=[np.mean([roc_auc_score(np.tile([0,1],n)[np.concatenate([2*i,2*i+1])],p[np.concatenate([2*i,2*i+1])]) for p in pr]) for i in IX[:400]]
            pw=np.mean([pa(p).mean() for p in pr]); r[d]=f"{a0:.3f} | {a1:.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}] | PA {p0:.3f} -> {pw:.3f}"
        else: r[d]=f"{a0:.3f} | - | PA {p0:.3f}"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
