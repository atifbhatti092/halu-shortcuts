import pickle, numpy as np
from sklearn.metrics import roc_auc_score
M=pickle.load(open("/home/claude/res/preds.pkl","rb")); R2=pickle.load(open("merged/round2_preds.pkl","rb")); DOMS=["qa","dialogue","summarization"]
n=600; y=np.tile([0,1],n); rs=np.random.RandomState(21); IX=[rs.randint(0,n,n) for _ in range(2000)]; rows=lambda i:np.concatenate([2*i,2*i+1])
ser=lambda k,d,var="orig":[v[d][var] for kk,v in sorted(R2.items(),key=lambda x:str(x[0])) if isinstance(kk,tuple) and kk[0]==k[0] and kk[1]==k[1] and var in v[d]]
pa=lambda p:(p[1::2]>p[0::2]).astype(float)+0.5*(p[1::2]==p[0::2]); logit=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
cache={}
def bs(k,d,var="orig"):
    if (k,d,var) not in cache: ps=ser(k,d,var); cache[(k,d,var)]=(np.mean([roc_auc_score(y,p) for p in ps]),np.array([np.mean([roc_auc_score(y[rows(i)],p[rows(i)]) for p in ps]) for i in IX]))
    return cache[(k,d,var)]
f=lambda a,b:(lambda dd:f"{a[0]-b[0]:+.3f} [{np.percentile(dd,2.5):+.3f}, {np.percentile(dd,97.5):+.3f}]")(a[1]-b[1])
print("== RCT and large contrasts (AUROC) ==")
for nm,A,B in [("RCT3 - full3",("ep3","rct"),("ep3","full")),("RCT3 - +aug3",("ep3","rct"),("ep3","aug_hard")),("RCT3 - PoE3",("ep3","rct"),("ep3","poe")),("RCT3 - resp3",("ep3","rct"),("ep3","hyp")),("large full - large resp",("large2ep","full"),("large2ep","hyp"))]:
    print(nm,{d:f(bs(A,d),bs(B,d)) for d in DOMS})
print("large full AUROC / wrong-source AUROC [CI]:",{d:(round(bs(("large2ep","full"),d)[0],3),(lambda g:f"{g[0]:.3f} [{np.percentile(g[1],2.5):.3f}, {np.percentile(g[1],97.5):.3f}]")(bs(("large2ep","full"),d,"rand"))) for d in DOMS})
print("pairwise acc (orig -> wrong source):")
for nm,k in [("large resp",("large2ep","hyp")),("large full",("large2ep","full")),("RCT3",("ep3","rct"))]:
    print(nm,{d:f"{np.mean([pa(p).mean() for p in ser(k,d)]):.3f}"+(f" -> {np.mean([pa(p).mean() for p in ser(k,d,'rand')]):.3f}" if ser(k,d,'rand') else "") for d in DOMS})
print("ambiguity (low-margin 25% | rest), pairwise acc:")
rs2=np.random.RandomState(4)
def ci(x): b=[x[rs2.randint(0,len(x),len(x))].mean() for _ in range(5000)]; return f"{x.mean():+.3f} [{np.percentile(b,2.5):+.3f}, {np.percentile(b,97.5):+.3f}]"
for d in DOMS:
    marg=np.mean([np.abs(logit(M[("small","hyp",s)][d]["orig"][1::2])-logit(M[("small","hyp",s)][d]["orig"][0::2])) for s in (1,2)],axis=0); low=marg<=np.quantile(marg,.25)
    g=lambda k:np.mean([pa(p) for p in ser(k,d)],axis=0)
    print(d,"large resp:",f"{g(('large2ep','hyp'))[low].mean():.3f}|{g(('large2ep','hyp'))[~low].mean():.3f}","large full:",f"{g(('large2ep','full'))[low].mean():.3f}|{g(('large2ep','full'))[~low].mean():.3f}","| diff",ci(g(("large2ep","full"))[low]-g(("large2ep","hyp"))[low]))
print("== HaluBench per-source AUROC (seed 1) means ==")
HY=pickle.load(open("merged/hb_labels.pkl","rb"))
for c in ["hyp","full","poe","rct"]:
    v=R2[("tr3",c,1)]["hb"]; print(c,{s:round(roc_auc_score(HY[s],v[s]),3) for s in HY})
