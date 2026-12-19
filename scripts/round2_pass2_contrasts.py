import pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
M=pickle.load(open("/home/claude/res/preds.pkl","rb")); R2=pickle.load(open("merged/round2_preds.pkl","rb")); DOMS=["qa","dialogue","summarization"]
n=600; y=np.tile([0,1],n); rs=np.random.RandomState(11); IX=[rs.randint(0,n,n) for _ in range(2000)]
ser=lambda k,d,var="orig":[v[d][var] for kk,v in sorted(R2.items(),key=lambda x:str(x[0])) if isinstance(kk,tuple) and kk[0]==k[0] and kk[1]==k[1] and var in v[d]]
rows=lambda ix:np.concatenate([2*ix,2*ix+1])
def pt(ps): return np.mean([roc_auc_score(y,p) for p in ps])
def bs(ps): return np.array([np.mean([roc_auc_score(y[rows(i)],p[rows(i)]) for p in ps]) for i in IX])
cache={}
def get(key,d,var="orig"):
    k=(key,d,var)
    if k not in cache: ps=ser(key,d,var); cache[k]=(pt(ps),bs(ps))
    return cache[k]
f=lambda a,b:(lambda d:f"{a[0]-b[0]:+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]")(a[1]-b[1])
print("== 3-epoch contrasts (AUROC) ==")
C=[("+aug3 - full3",("ep3","aug_hard"),("ep3","full")),("PoE3 - full3",("ep3","poe"),("ep3","full")),("+aug3 - resp3",("ep3","aug_hard"),("ep3","hyp")),("PoE3 - resp3",("ep3","poe"),("ep3","hyp")),("NLI3 - small full3",("ep3nli","full"),("ep3","full")),("NLI3 - small resp3",("ep3nli","full"),("ep3","hyp")),("+aug3 - PoE3",("ep3","aug_hard"),("ep3","poe"))]
for nm,A,B in C: print(nm, {d:f(get(A,d),get(B,d)) for d in DOMS})
print("\n== 3-epoch: orig / random-wrong / similar-wrong AUROC (mean) ==")
for nm,k in [("small full3",("ep3","full")),("+aug3",("ep3","aug_hard")),("PoE3",("ep3","poe")),("NLI3 full",("ep3nli","full"))]:
    print(nm,{d:[round(get(k,d,v)[0],3) for v in ("orig","rand","hard")] for d in DOMS})
pa=lambda p:(p[1::2]>p[0::2]).astype(float)+0.5*(p[1::2]==p[0::2])
print("\n== pairwise acc 3-epoch (orig -> random wrong source) and resp-only ==")
for nm,k in [("resp3",("ep3","hyp")),("small full3",("ep3","full")),("+aug3",("ep3","aug_hard")),("PoE3",("ep3","poe")),("NLI3 full",("ep3nli","full"))]:
    o={}
    for d in DOMS:
        a=np.mean([pa(p).mean() for p in ser(k,d)]); b=np.mean([pa(p).mean() for p in ser(k,d,"rand")]) if ser(k,d,"rand") else None
        o[d]=f"{a:.3f}"+(f" -> {b:.3f}" if b is not None else "")
    print(nm,o)
print("\n== AUROC with CI under random wrong source for 3-epoch models ==")
for nm,k in [("+aug3",("ep3","aug_hard")),("PoE3",("ep3","poe")),("NLI3",("ep3nli","full"))]:
    print(nm,{d:(lambda g:f"{g[0]:.3f} [{np.percentile(g[1],2.5):.3f}, {np.percentile(g[1],97.5):.3f}]")(get(k,d,"rand")) for d in DOMS})
print("\n== LLM drops with CI ==")
for key in [k for k in R2 if isinstance(k,str) and k.startswith("llm|")]:
    S=R2[key]
    for d in DOMS:
        m2=len(S[(d,"src")]); yy=np.tile([0,1],m2//2); r=np.random.RandomState(1); ixs=[r.randint(0,m2//2,m2//2) for _ in range(2000)]
        def drop(a,b):
            v=[roc_auc_score(yy[rows(i)],S[(d,a)][rows(i)])-roc_auc_score(yy[rows(i)],S[(d,b)][rows(i)]) for i in ixs]; p=roc_auc_score(yy,S[(d,a)])-roc_auc_score(yy,S[(d,b)]); return f"{p:+.3f} [{np.percentile(v,2.5):+.3f}, {np.percentile(v,97.5):+.3f}]"
        print(key[4:], d, "src - wrong:", drop("src","src_rand"))
print("\n== large ==", {k:(round(np.mean([roc_auc_score(y,v[d]['orig']) for d in DOMS]),3)) for k,v in R2.items() if isinstance(k,tuple) and k[0]=="large2ep"})
