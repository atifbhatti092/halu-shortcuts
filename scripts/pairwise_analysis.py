import pickle, numpy as np, pandas as pd
from scipy.stats import spearmanr
P=pickle.load(open("preds.pkl","rb")); DOMS=["qa","dialogue","summarization"]
def pa(p): a=p[0::2]; b=p[1::2]; return float(np.mean((b>a)+0.5*(b==a)))
def sc(t,c,s,d,var="orig"): return P[(t,c,s)][d][var]
seeds={"small":[1,2,3],"nli":[1,2,3],"base":[1,2]}
rows=[]
for t,cs in [("small",["hyp","full","aug_rand","aug_hard","poe"]),("nli",["full","aug_hard"]),("base",["hyp","full","aug_hard"])]:
    for c in cs:
        for d in DOMS:
            v=[pa(sc(t,c,s,d)) for s in seeds[t]]; rows.append(dict(model=t,cond=c,domain=d,pair_acc=np.mean(v),sd=np.std(v,ddof=1) if len(v)>1 else np.nan))
R=pd.DataFrame(rows); print(R.pivot_table(index=["model","cond"],columns="domain",values="pair_acc").round(3).to_string())
# score correlations (Spearman) and error overlap
def corr(A,B,d):
    out=[]
    for s in seeds[A[0]]:
        if s in seeds[B[0]] and (B[0],B[1],s) in P and (A[0],A[1],s) in P: out.append(spearmanr(sc(*A,s,d),sc(*B,s,d))[0])
    return np.mean(out)
def seedcorr(A,d):
    ss=seeds[A[0]]; out=[spearmanr(sc(*A,ss[i],d),sc(*A,ss[j],d))[0] for i in range(len(ss)) for j in range(i+1,len(ss))]; return np.mean(out)
def err_overlap(A,B,d):
    out=[]
    for s in seeds[A[0]]:
        if (B[0],B[1],s) not in P: continue
        ea=sc(*A,s,d); eb=sc(*B,s,d); wa=(ea[1::2]<=ea[0::2]); wb=(eb[1::2]<=eb[0::2])
        out.append(np.sum(wa&wb)/max(1,np.sum(wa)))
    return np.mean(out)
print("\nSpearman between scores (same seed)")
pairs=[("small full vs small response-only",("small","full"),("small","hyp")),("small +aug(r+s) vs small response-only",("small","aug_hard"),("small","hyp")),("small PoE vs small response-only",("small","poe"),("small","hyp")),
       ("nli full vs small response-only",("nli","full"),("small","hyp")),("base full vs base response-only",("base","full"),("base","hyp")),("base +aug vs base response-only",("base","aug_hard"),("base","hyp")),
       ("small full vs nli full",("small","full"),("nli","full"))]
T=[]
for nm,A,B in pairs:
    T.append(dict(pair=nm,**{d:round(corr(A,B,d),3) for d in DOMS}))
print(pd.DataFrame(T).to_string(index=False))
print("\nseed-to-seed Spearman (same condition)"); print(pd.DataFrame([dict(model=f"{t} {c}",**{d:round(seedcorr((t,c),d),3) for d in DOMS}) for t,c in [("small","hyp"),("small","full"),("small","aug_hard"),("base","hyp"),("base","full")]]).to_string(index=False))
print("\nshare of full-model misranked items that response-only also misranks")
print(pd.DataFrame([dict(pair=nm,**{d:round(err_overlap(A,B,d),3) for d in DOMS}) for nm,A,B in pairs[:1]+pairs[3:5]]).to_string(index=False))
R.to_csv("pairwise_accuracy.csv",index=False); pd.DataFrame(T).to_csv("score_correlations.csv",index=False)
