import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300})
S=pd.read_csv("metrics_summary.csv"); BL=json.load(open("baselines.json")); H=pd.read_csv("halubench_transfer.csv"); WB=pd.read_csv("tables/halubench_within_baselines.csv",index_col=0)
DOMS=["qa","dialogue","summarization"]; DN={"qa":"QA","dialogue":"Dialogue","summarization":"Summarization"}
COL={"base":"#4c78a8","small":"#f58518","nli":"#54a24b","bl":"#7f7f7f"}; FAM={"small":"DeBERTa-v3-small","nli":"NLI-init small","base":"DeBERTa-v3-base"}
LAB={"hyp":"response-only","full":"full (source + response)","aug_rand":"+ random-source negatives","aug_hard":"+ random and similar-source negatives","poe":"product-of-experts debiasing"}
def g(t,c,var,d,col): r=S[(S.model==t)&(S.cond==c)&(S.variant==var)&(S.domain==d)]; return r[col].iloc[0] if len(r) else np.nan
# Fig 1: dot plot, methods x domains
rows=[("TF-IDF response-only LR","bl",None),("Surface-feature LR","bl",None),("Zero-shot NLI","bl",None)]
for t,cs in [("small",["hyp","full","aug_rand","aug_hard","poe"]),("nli",["full","aug_hard"]),("base",["hyp","full","aug_hard"])]:
    rows+= [(f"{FAM[t]}: {LAB[c]}",t,c) for c in cs]
fig,axs=plt.subplots(1,3,figsize=(13,6.2),sharey=True); y=np.arange(len(rows))[::-1]
for ax,d in zip(axs,DOMS):
    for yi,(nm,t,c) in zip(y,rows):
        if t=="bl":
            v=BL["halueval"][d]["tfidf_hyp" if nm.startswith("TF") else ("features_lr" if nm.startswith("Surf") else "zeroshot_nli")]; e=0
        else: v=g(t,c,"orig",d,"auroc_mean"); e=np.nan_to_num(g(t,c,"orig",d,"auroc_std"))
        mk={"hyp":"s","full":"o","aug_rand":"^","aug_hard":"D","poe":"v",None:"X"}[c]
        ax.errorbar(v,yi,xerr=e,fmt=mk,color=COL[t],ms=6,capsize=2)
    ax.axvline(.5,ls="--",c="gray",lw=.8); ax.set_title(DN[d]); ax.set_xlim(.45,1.01); ax.grid(axis="x",alpha=.25); ax.set_xlabel("AUROC")
axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in rows],fontsize=8)
for ax in axs: ax.axvline(0,c="none")
fig.tight_layout(); fig.savefig("figs_final/fig1_main_auroc.png",bbox_inches="tight"); fig.savefig("figs_final/fig1_main_auroc.pdf",bbox_inches="tight"); plt.close(fig)
# Fig 2: source permutation incl. base
mods=[("small","full"),("small","poe"),("small","aug_rand"),("small","aug_hard"),("nli","full"),("nli","aug_hard"),("base","full"),("base","aug_hard")]
ml={"full":"full","poe":"PoE","aug_rand":"+aug (random)","aug_hard":"+aug (random+similar)"}
fig,axs=plt.subplots(1,3,figsize=(13,4.2),sharey=True)
for ax,d in zip(axs,DOMS):
    for j,(var,nm,cc) in enumerate([("orig","original source","#4c78a8"),("rand","random wrong source","#f58518"),("hard","similar wrong source","#54a24b")]):
        ys=[g(t,c,var,d,"auroc_mean") for t,c in mods]; es=[np.nan_to_num(g(t,c,var,d,"auroc_std")) for t,c in mods]
        ax.bar(np.arange(len(mods))+(j-1)*.27,ys,.27,yerr=es,capsize=2,color=cc,label=nm)
    ax.set_xticks(range(len(mods))); ax.set_xticklabels([f"{ {'small':'small','nli':'NLI','base':'base'}[t]}: {ml[c]}" for t,c in mods],rotation=45,ha="right",fontsize=7.5); ax.set_title(DN[d]); ax.axhline(.5,ls="--",c="gray",lw=.8)
axs[0].set_ylabel("AUROC"); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,-.08))
fig.tight_layout(); fig.savefig("figs_final/fig2_source_permutation.png",bbox_inches="tight"); fig.savefig("figs_final/fig2_source_permutation.pdf",bbox_inches="tight"); plt.close(fig)
# Fig 3: HaluBench transfer
srcs=sorted(H.source.unique()); cs=[("small","hyp"),("small","full"),("small","aug_hard"),("small","poe"),("base","full")]
fig,ax=plt.subplots(figsize=(10.5,4)); w=.8/(len(cs)+1); pal=["#7f7f7f","#4c78a8","#e45756","#f58518","#54a24b"]
for i,(t,c) in enumerate(cs):
    q=H[(H.model==t)&(H.cond==c)].set_index("source"); ax.bar(np.arange(len(srcs))+i*w,[q["mean"].get(s,np.nan) for s in srcs],w,yerr=[np.nan_to_num(q["std"].get(s,np.nan)) for s in srcs],capsize=2,color=pal[i],label=f"{FAM[t]}: {LAB[c]}")
ax.bar(np.arange(len(srcs))+len(cs)*w,[WB.loc[s,"tfidf_cv"] for s in srcs],w,color="white",edgecolor="black",hatch="//",label="TF-IDF response-only, 5-fold CV inside HaluBench")
ax.axhline(.5,ls="--",c="gray",lw=.8); ax.set_xticks(np.arange(len(srcs))+.4-w/2); ax.set_xticklabels(srcs); ax.set_ylabel("AUROC"); ax.set_ylim(.3,.75)
ax.legend(fontsize=7.5,loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,frameon=False); fig.tight_layout(); fig.savefig("figs_final/fig3_halubench_transfer.png",bbox_inches="tight"); fig.savefig("figs_final/fig3_halubench_transfer.pdf",bbox_inches="tight"); plt.close(fig)
import shutil; shutil.copy("figures/fig_response_words.png","figs_final/fig4_response_words.png"); shutil.copy("figures/fig_response_words.pdf","figs_final/fig4_response_words.pdf")
