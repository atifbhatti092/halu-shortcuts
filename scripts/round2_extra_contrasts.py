import pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
M=pickle.load(open("/home/claude/res/preds.pkl","rb")); R2=pickle.load(open("round2_preds.pkl","rb")); META=np.load("test_meta.npz")
DOMS=["qa","dialogue","summarization"]; n=600; rs=np.random.RandomState(5); B=2000
IX=[rs.randint(0,n,n) for _ in range(B)]; y=np.tile([0,1],n)
def ser(P,t,c,d,var="orig",keys=None): return [v[d][var] for k,v in sorted(P.items(),key=lambda x:str(x[0])) if isinstance(k,tuple) and k[0]==t and k[1]==c and var in v[d]]
def auc_b(ps,rows_fn=None,items=None):
    # bootstrap mean-over-seeds AUROC on resampled items (restricted to 'items' mask if given)
    pool=np.arange(n) if items is None else items
    out=[]
    for ix in IX:
        sel=pool[ix[:len(pool)] % len(pool)] if items is not None else ix
        rows=np.concatenate([2*sel,2*sel+1]); out.append(np.mean([roc_auc_score(y[rows],p[rows]) for p in ps]))
    return np.array(out)
def point(ps,items=None):
    sel=np.arange(n) if items is None else items; rows=np.concatenate([2*sel,2*sel+1]); return np.mean([roc_auc_score(y[rows],p[rows]) for p in ps])
def contrast(A,Bk,items=None):
    d=auc_b(A,items=items)-auc_b(Bk,items=items); return point(A,items)-point(Bk,items), np.percentile(d,2.5), np.percentile(d,97.5)
f=lambda r: f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"
print("== 3-epoch contrasts (seeds 1,2) ==")
rows=[]
for d in DOMS:
    h3,f3=ser(R2,"ep3","hyp",d),ser(R2,"ep3","full",d); h1=[M[("small","hyp",s)][d]["orig"] for s in (1,2)]; f1=[M[("small","full",s)][d]["orig"] for s in (1,2)]
    fr3=ser(R2,"ep3","full",d,"rand")
    sens=np.mean([roc_auc_score(y,a)-roc_auc_score(y,b) for a,b in zip(f3,fr3)])
    pa=lambda p:(p[1::2]>p[0::2]).astype(float)+0.5*(p[1::2]==p[0::2])
    pa3=np.mean([pa(p) for p in f3],0)-np.mean([pa(p) for p in h3],0); bs=[pa3[ix].mean() for ix in IX]
    rows.append(dict(task=d,full3_minus_hyp3=f(contrast(f3,h3)),full3_minus_full1=f(contrast(f3,f1)),hyp3_minus_hyp1=f(contrast(h3,h1)),pairacc_full3_minus_hyp3=f"{pa3.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]",sens_full3=round(sens,3)))
print(pd.DataFrame(rows).T.to_string())
print("\n== stratified contrasts ==")
for d in DOMS:
    F=META[d+"_feats"]; wf,wh=F[0::2,0],F[1::2,0]; rel=(wh-wf)/np.maximum(np.maximum(wh,wf),1)
    for sn,mask in [("matched",np.abs(rel)<=.10),("hall_shorter",rel<0)]:
        it=np.flatnonzero(mask)
        if len(it)<40 and sn=="hall_shorter": continue
        out={}
        for nm,A,Bk in [("small full-hyp",("small","full"),("small","hyp")),("nli full - small hyp",("nli","full"),("small","hyp")),("base full-hyp",("base","full"),("base","hyp"))]:
            pa_=[M[(A[0],A[1],s)][d]["orig"] for s in ([1,2,3] if A[0]!="base" else [1,2])]; pb_=[M[(Bk[0],Bk[1],s)][d]["orig"] for s in ([1,2,3] if Bk[0]!="base" else [1,2])]
            out[nm]=f(contrast(pa_,pb_,items=it))
        print(d,sn,len(it),out)
print("\n== LLM drops ==")
for k,S in R2.items():
    if isinstance(k,str) and k.startswith("llm|"):
        for d in DOMS:
            m2=len(S[(d,"src")]); yy=np.tile([0,1],m2//2); r=np.random.RandomState(1); ixs=[r.randint(0,m2//2,m2//2) for _ in range(2000)]
            def drop(a,b): 
                v=[roc_auc_score(yy[np.concatenate([2*i,2*i+1])],S[(d,a)][np.concatenate([2*i,2*i+1])])-roc_auc_score(yy[np.concatenate([2*i,2*i+1])],S[(d,b)][np.concatenate([2*i,2*i+1])]) for i in ixs]
                p=roc_auc_score(yy,S[(d,a)])-roc_auc_score(yy,S[(d,b)]); return f"{p:+.3f} [{np.percentile(v,2.5):+.3f}, {np.percentile(v,97.5):+.3f}]"
            print(d,"src - src_rand:",drop("src","src_rand"))
