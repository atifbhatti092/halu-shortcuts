#!/usr/bin/env python
"""Shortcut analysis of hallucination detection on HaluEval, with HaluBench transfer.

  python src/run_all.py --smoke                 # ~1-2 min: tiny random model + synthetic data (pipeline check)
  python src/run_all.py --profile core          # main run (small + NLI-init encoders, 3 seeds)
  python src/run_all.py --profile plus          # core + deberta-v3-base (2 seeds)
  python src/run_all.py --report-only           # rebuild tables/figures/stats from <out>/preds.pkl

Runs are resumable: finished runs are kept in <out>/preds.pkl and skipped on restart.
"""
import os, sys, json, time, pickle, argparse, zipfile, glob, warnings, zlib
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="core", choices=["core", "plus"])
ap.add_argument("--out", default="out")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--report-only", action="store_true")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--seeds", default="1,2,3")
ap.add_argument("--data_dir", default=None, help="folder with {task}_{train,test}.jsonl (data/halueval_splits) instead of downloading HaluEval from Hugging Face")
A, _ = ap.parse_known_args()
SMOKE = A.smoke
OUT = A.out + ("_smoke" if SMOKE else "")
DOMS = ["qa", "dialogue", "summarization"]
DN = {"qa": "QA", "dialogue": "Dialogue", "summarization": "Summarization"}
NTR = {"qa": 2000, "dialogue": 2000, "summarization": 1000}   # training items (pairs) per task
NTE = 600                                                     # test items (pairs) per task
if SMOKE: NTR, NTE = {d: 48 for d in DOMS}, 20
SEEDS = [int(s) for s in A.seeds.split(",")]
MAXLEN, B_BOOT = 384, 1000
CONDS = ["hyp", "full", "aug_rand", "aug_hard", "poe"]
GRID = [("small", "microsoft/deberta-v3-small", CONDS, SEEDS, 3e-5, 32),
        ("nli", "cross-encoder/nli-deberta-v3-small", ["full", "aug_hard"], SEEDS, 3e-5, 32)]
if A.profile == "plus": GRID.append(("base", "microsoft/deberta-v3-base", ["hyp", "full", "aug_hard"], SEEDS[:2], 2e-5, 16))
if SMOKE: GRID = [("small", "tiny", CONDS, [1, 2], 3e-4, 16), ("nli", "tiny", ["full", "aug_hard"], [1, 2], 3e-4, 16)]
LABEL = {"hyp": "response-only", "full": "full", "aug_rand": "+aug (random src)", "aug_hard": "+aug (random+hard src)", "poe": "PoE debiased", "rct": "RCT (PoE + counterfactual)", "rctq": "RCT-Q"}

def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(OUT + "/log.txt", "a") as f: f.write(s + "\n")

# ------------------------------------------------------------------ data
def load_data():
    D = {}
    if SMOKE:
        rs = np.random.RandomState(0); V = [f"w{i}" for i in range(200)]
        for d in DOMS:
            n = NTR[d] + NTE; P, G, B = [], [], []
            for _ in range(n):
                prem = list(rs.choice(V, 25)); P.append(" ".join(prem)); G.append(" ".join(rs.choice(prem, 4)))
                B.append(" ".join(rs.choice(V, 4)) + " zzz")
            D[d] = (np.array(P, dtype=object), np.array(G, dtype=object), np.array(B, dtype=object))
    elif A.data_dir:        # offline: the exact splits shipped in data/halueval_splits
        for d in DOMS:
            rd = lambda n: [json.loads(l) for l in open(f"{A.data_dir}/{d}_{n}.jsonl", encoding="utf-8")]
            rows = rd("train")[:NTR[d]] + rd("test")[-NTE:]
            D[d] = tuple(np.array([r[k] for r in rows], dtype=object) for k in ("source", "faithful", "hallucinated"))
    else:
        from datasets import load_dataset
        for d in DOMS:
            raw = load_dataset("pminervini/HaluEval", d, split="data").shuffle(seed=0)
            raw = raw.select(list(range(NTR[d])) + list(range(len(raw) - NTE, len(raw))))
            P, G, B = [], [], []
            for x in raw:
                if d == "qa": P.append(x["knowledge"]); G.append(f'{x["question"]} {x["right_answer"]}'); B.append(f'{x["question"]} {x["hallucinated_answer"]}')
                elif d == "summarization": P.append(x["document"]); G.append(x["right_summary"]); B.append(x["hallucinated_summary"])
                else: P.append(x["knowledge"]); G.append(x["right_response"]); B.append(x["hallucinated_response"])
            D[d] = (np.array(P, dtype=object), np.array(G, dtype=object), np.array(B, dtype=object))
    return {d: {"tr": dict(P=a[:NTR[d]], G=b[:NTR[d]], B=c[:NTR[d]]), "te": dict(P=a[-NTE:], G=b[-NTE:], B=c[-NTE:])}
            for d, (a, b, c) in D.items()}

def load_halubench(max_per_source=400):
    if SMOKE: return None
    try:
        from datasets import load_dataset
        ds = load_dataset("PatronusAI/HaluBench"); ds = ds["test"] if "test" in ds else ds[list(ds.keys())[0]]
        cols = ds.column_names; log("HaluBench columns:", cols)
        pick = lambda c: next((x for x in c if x in cols), None)
        cp, cq, ca, cl, cs = pick(["passage", "context", "document"]), pick(["question", "query"]), pick(["answer", "response"]), pick(["label"]), pick(["source_ds", "source", "dataset"])
        if None in (cp, cq, ca, cl, cs): log("HaluBench: unexpected schema, skipping"); return None
        rs = np.random.RandomState(0); by = {}
        for x in ds:
            s = str(x[cs])
            if "halueval" in s.lower(): continue          # avoid overlap with our training data
            y = 1 if str(x[cl]).upper() in ("FAIL", "HALLUCINATION", "HALLUCINATED", "1", "TRUE") else 0
            by.setdefault(s, []).append((x[cp], f"{x[cq]} {x[ca]}", y))
        HB = {}
        for s, r in by.items():
            if len(r) > max_per_source: r = [r[i] for i in rs.choice(len(r), max_per_source, replace=False)]
            y = np.array([t[2] for t in r])
            if min(y.sum(), len(y) - y.sum()) >= 20: HB[s] = dict(P=[t[0] for t in r], H=[t[1] for t in r], y=y)
        log("HaluBench sources:", {s: len(v["y"]) for s, v in HB.items()}); return HB or None
    except Exception as e:
        log("HaluBench unavailable, skipping:", repr(e)[:200]); return None

def base_rows(S, hyp=False):
    n = len(S["P"]); pr = [""] * n if hyp else list(S["P"])
    return ([x for i in range(n) for x in (pr[i], pr[i])], [x for i in range(n) for x in (S["G"][i], S["B"][i])], [0, 1] * n)

def rand_partner(ids, seed):
    rs = np.random.RandomState(seed); out = np.empty(len(ids), dtype=int)
    for i in range(len(ids)): out[i] = rs.choice(np.flatnonzero(ids != ids[i]))
    return out

def hard_partner(P):
    from sklearn.feature_extraction.text import TfidfVectorizer
    ids = pd.factorize(np.array(P, dtype=object))[0]
    X = TfidfVectorizer(max_features=20000, stop_words="english", sublinear_tf=True).fit_transform(list(P))
    S = (X @ X.T).toarray(); S[ids[:, None] == ids[None, :]] = -1
    return S.argmax(1)

def oof_bias(S):
    from sklearn.model_selection import GroupKFold
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    _, h, l = base_rows(S); l = np.array(l); n = len(S["P"]); g = np.repeat(np.arange(n), 2); pr = np.zeros(2 * n)
    for tr, va in GroupKFold(5).split(h, l, g):
        v = TfidfVectorizer(min_df=2, max_features=20000); X = v.fit_transform([h[i] for i in tr])
        pr[va] = LogisticRegression(max_iter=1000).fit(X, l[tr]).predict_proba(v.transform([h[i] for i in va]))[:, 1]
    pr = np.clip(pr, 1e-4, 1 - 1e-4)
    return np.stack([np.log(1 - pr), np.log(pr)], 1).astype(np.float32)

def oof_bias_rows(h, l, g):
    """Out-of-fold response-only expert fitted on arbitrary rows (used by rctq: expert fitted on the augmented distribution)."""
    from sklearn.model_selection import GroupKFold
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    l = np.asarray(l); g = np.asarray(g); pr = np.zeros(len(h))
    for tr, va in GroupKFold(5).split(h, l, g):
        v = TfidfVectorizer(min_df=2, max_features=20000); X = v.fit_transform([h[i] for i in tr])
        pr[va] = LogisticRegression(max_iter=1000).fit(X, l[tr]).predict_proba(v.transform([h[i] for i in va]))[:, 1]
    pr = np.clip(pr, 1e-4, 1 - 1e-4)
    return np.stack([np.log(1 - pr), np.log(pr)], 1).astype(np.float32)

def make_train(cond, seed, D, HARD, BIAS):
    """cond: hyp | full | aug_rand | aug_hard | poe | rct.  rct = product-of-experts + source-counterfactual negatives
    (residual counterfactual training): every counterfactual row carries the bias of the faithful response it was made from."""
    prem, hyps, lab, bias = [], [], [], []
    for k, d in enumerate(DOMS):
        S = D[d]["tr"]; n = len(S["P"]); p, h, l = base_rows(S, hyp=(cond == "hyp")); parts = []
        if cond in ("aug_rand", "aug_hard", "rct", "rctq"):
            parts = [rand_partner(pd.factorize(S["P"])[0], seed * 10 + k)] + ([HARD[d]] if cond in ("aug_hard", "rct", "rctq") else [])
            for part in parts:
                for i in range(n): p.append(S["P"][part[i]]); h.append(S["G"][i]); l.append(1)   # faithful answer, wrong source -> unsupported
        prem += p; hyps += h; lab += l
        if cond in ("poe", "rct"): bias.append(np.concatenate([BIAS[d]] + [BIAS[d][0::2]] * len(parts)))
        if cond == "rctq":   # bias expert fitted on the augmented distribution Q (exact version of the construction, see paper Statement 4)
            grp = np.concatenate([np.repeat(np.arange(n), 2)] + [np.arange(n)] * len(parts)); bias.append(oof_bias_rows(h, l, grp))
    return prem, hyps, np.array(lab), (np.concatenate(bias) if bias else None)

# ------------------------------------------------------------------ model utils (torch imported lazily)
def dev():
    import torch; return "cuda" if torch.cuda.is_available() else "cpu"

class SmokeTok:
    pad_token_id = 0
    def __call__(self, p, h): return ([1] + [zlib.crc32(w.encode()) % 997 + 3 for w in p.split()] + [2] + [zlib.crc32(w.encode()) % 997 + 3 for w in h.split()] + [2])[:MAXLEN]

def get_tok(name):
    """Tokenizer with fallbacks: recent transformers versions can fail to convert the DeBERTa-v3 sentencepiece file to a fast tokenizer."""
    if SMOKE: return SmokeTok()
    from transformers import AutoTokenizer
    last = None
    for kw in ({}, {"use_fast": False}, {"use_fast": True, "from_slow": True}):
        try:
            t = AutoTokenizer.from_pretrained(name, **kw)
            if kw: log(f"tokenizer for {name} loaded with {kw}")
            return t
        except Exception as e: last = e; log(f"tokenizer load failed with {kw}: {repr(e)[:200]}")
    try:
        from transformers import DebertaV2Tokenizer
        log("tokenizer: using DebertaV2Tokenizer directly"); return DebertaV2Tokenizer.from_pretrained(name)
    except Exception as e: raise RuntimeError(f"No tokenizer could be loaded for {name}: {repr(last)[:200]} / {repr(e)[:200]}")

def encode(tok, prem, hyps):
    if SMOKE: return [tok(p, h) for p, h in zip(prem, hyps)]
    return tok(list(prem), list(hyps), truncation=True, max_length=MAXLEN)["input_ids"]

def load_model(name, seed):
    import transformers; transformers.set_seed(seed)
    if SMOKE:
        from transformers import BertConfig, BertForSequenceClassification
        return BertForSequenceClassification(BertConfig(vocab_size=1000, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                                        intermediate_size=64, max_position_embeddings=512, num_labels=2)).to(dev())
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, ignore_mismatched_sizes=True).float().to(dev())

def pad(seqs, pid):
    import torch
    L = max(len(s) for s in seqs); x = torch.full((len(seqs), L), pid, dtype=torch.long); m = torch.zeros_like(x)
    for i, s in enumerate(seqs): x[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
    return x, m

def make_batches(lens, bs, rng):
    idx = rng.permutation(len(lens)); out = []
    for c in range(0, len(idx), bs * 50):
        ch = idx[c:c + bs * 50]; ch = ch[np.argsort([lens[i] for i in ch])]
        out += [ch[k:k + bs] for k in range(0, len(ch), bs)]
    rng.shuffle(out); return out

def train(model, tok, prem, hyps, lab, bias, lr, bs, seed, epochs):
    import torch, torch.nn.functional as F
    D_ = dev(); cuda = D_ == "cuda"; ids = encode(tok, prem, hyps); rng = np.random.RandomState(seed)
    steps = max(1, epochs * int(np.ceil(len(ids) / bs))); w = max(1, int(.1 * steps))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / w, max(0.0, (steps - s) / max(1, steps - w))))
    scaler = torch.cuda.amp.GradScaler(enabled=cuda); y = torch.tensor(lab); model.train()
    for _ in range(epochs):
        for b in make_batches([len(x) for x in ids], bs, rng):
            x, m = pad([ids[i] for i in b], tok.pad_token_id)
            with torch.autocast(device_type=D_, dtype=torch.float16, enabled=cuda):
                z = model(input_ids=x.to(D_), attention_mask=m.to(D_)).logits
            z = z.float()
            if bias is not None: z = F.log_softmax(z, -1) + torch.tensor(bias[b]).to(D_)    # product of experts
            loss = F.cross_entropy(z, y[b].to(D_))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()

def predict(model, tok, prem, hyps, bs=128):
    import torch
    D_ = dev(); cuda = D_ == "cuda"; model.eval(); ids = encode(tok, prem, hyps)
    order = np.argsort([len(x) for x in ids]); out = np.zeros(len(ids), dtype=np.float32)
    with torch.no_grad():
        for k in range(0, len(order), bs):
            b = order[k:k + bs]; x, m = pad([ids[i] for i in b], tok.pad_token_id)
            with torch.autocast(device_type=D_, dtype=torch.float16, enabled=cuda):
                z = model(input_ids=x.to(D_), attention_mask=m.to(D_)).logits
            out[b] = torch.softmax(z.float(), -1)[:, 1].cpu().numpy()
    return out

def evaluate(model, tok, cond, D, HB, TEP):
    res = {}
    for d in DOMS:
        S = D[d]["te"]; hyp = cond == "hyp"; p, h, _ = base_rows(S, hyp); res[d] = {"orig": predict(model, tok, p, h)}
        if not hyp:
            for v in ("rand", "hard"):
                p2, h2, _ = base_rows(dict(P=S["P"][TEP[d][v]], G=S["G"], B=S["B"])); res[d][v] = predict(model, tok, p2, h2)
    if HB: res["hb"] = {s: predict(model, tok, ([""] * len(v["H"]) if cond == "hyp" else v["P"]), v["H"]) for s, v in HB.items()}
    return res

# ------------------------------------------------------------------ baselines (CPU) and descriptives
def feats(prem, hyps):
    F = []
    for p, h in zip(prem, hyps):
        pw = set(p.lower().split()); hw = h.lower().split()
        F.append([len(hw), len(h), np.mean([w in pw for w in hw]) if hw and pw else 0.0, sum(c.isdigit() for c in h)])
    return np.array(F, dtype=float)

def baselines(D, HB):
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    R = {"halueval": {}, "hb": {}}
    for d in DOMS:
        ptr, htr, ltr = base_rows(D[d]["tr"]); pte, hte, lte = base_rows(D[d]["te"]); ltr, lte = np.array(ltr), np.array(lte)
        fl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(feats(ptr, htr), ltr)
        v = TfidfVectorizer(min_df=3 if not SMOKE else 1, max_features=5000); X = v.fit_transform(htr); c = LogisticRegression(max_iter=2000).fit(X, ltr)
        ft, co = np.array(v.get_feature_names_out()), c.coef_[0]; o = np.argsort(co); wc = np.array([len(h.split()) for h in hte])
        R["halueval"][d] = dict(features_lr=roc_auc_score(lte, fl.predict_proba(feats(pte, hte))[:, 1]),
                                tfidf_hyp=roc_auc_score(lte, c.predict_proba(v.transform(hte))[:, 1]), len_auc=roc_auc_score(lte, wc),
                                words_faithful=float(wc[lte == 0].mean()), words_halluc=float(wc[lte == 1].mean()),
                                top_neg=[(ft[i], float(co[i])) for i in o[:8]], top_pos=[(ft[i], float(co[i])) for i in o[-8:]])
    if not SMOKE:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            nm = "cross-encoder/nli-deberta-v3-small"; tk = AutoTokenizer.from_pretrained(nm); m = AutoModelForSequenceClassification.from_pretrained(nm).float().to(dev()).eval()
            ent = [i for i, l in m.config.id2label.items() if l.lower().startswith("entail")][0]
            for d in DOMS:
                p, h, l = base_rows(D[d]["te"]); sc = []
                for k in range(0, len(p), 64):
                    e = tk(p[k:k + 64], h[k:k + 64], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev())
                    with torch.no_grad(): sc += (1 - torch.softmax(m(**e).logits.float(), -1)[:, ent]).cpu().tolist()
                R["halueval"][d]["zeroshot_nli"] = roc_auc_score(l, sc)
            del m
        except Exception as e: log("zero-shot NLI skipped:", repr(e)[:150])
    for s, v in (HB or {}).items():
        y = v["y"]; txt = v["H"]; cv = StratifiedKFold(5, shuffle=True, random_state=0)
        pt = cross_val_predict(make_pipeline(TfidfVectorizer(min_df=2), LogisticRegression(max_iter=1000)), txt, y, cv=cv, method="predict_proba")[:, 1]
        F = feats(v["P"], txt); pf = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), F, y, cv=cv, method="predict_proba")[:, 1]
        R["hb"][s] = dict(n=int(len(y)), pos_rate=float(y.mean()), tfidf_cv=roc_auc_score(y, pt), features_cv=roc_auc_score(y, pf), len_auc=roc_auc_score(y, F[:, 0]))
    json.dump(R, open(OUT + "/baselines.json", "w"), indent=1); return R

# ------------------------------------------------------------------ experiment loop
def run_experiments():
    D = load_data(); HB = load_halubench(); PK = OUT + "/preds.pkl"
    if HB: pickle.dump({s: v["y"] for s, v in HB.items()}, open(OUT + "/hb_labels.pkl", "wb"))
    PREDS = pickle.load(open(PK, "rb")) if os.path.exists(PK) else {}
    if not os.path.exists(OUT + "/baselines.json"): log("baselines..."); baselines(D, HB)
    HARD = {d: hard_partner(D[d]["tr"]["P"]) for d in DOMS}; BIAS = {d: oof_bias(D[d]["tr"]) for d in DOMS}
    TEP = {d: dict(rand=rand_partner(pd.factorize(D[d]["te"]["P"])[0], 0), hard=hard_partner(D[d]["te"]["P"])) for d in DOMS}
    total = sum(len(c) * len(s) for _, _, c, s, _, _ in GRID); done = len(PREDS); t0 = time.time()
    for tag, name, conds, seeds, lr, bs in GRID:
        tok = get_tok(name)
        for seed in seeds:
            for cond in conds:
                if (tag, cond, seed) in PREDS: continue
                t = time.time(); prem, hyps, lab, bias = make_train(cond, seed, D, HARD, BIAS)
                model = load_model(name, seed); train(model, tok, prem, hyps, lab, bias, lr, bs, seed, A.epochs)
                PREDS[(tag, cond, seed)] = evaluate(model, tok, cond, D, HB, TEP)
                del model
                try:
                    import torch; torch.cuda.empty_cache()
                except Exception: pass
                pickle.dump(PREDS, open(PK, "wb")); done += 1
                log(f"[{done}/{total}] {tag}/{cond}/seed{seed} n_train={len(lab)} {time.time() - t:.0f}s  elapsed {(time.time() - t0) / 60:.1f} min")

# ------------------------------------------------------------------ reporting
def ece(p, y, bins=10):
    conf = np.maximum(p, 1 - p); acc = ((p > .5).astype(int) == y); e = 0.0
    for b in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > b) & (conf <= b + 1 / bins)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e

def holm(p):
    p = np.asarray(p, float); idx = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(idx): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj

fmt = lambda m, s: f"{m:.3f}" if pd.isna(s) else f"{m:.3f} ± {s:.3f}"

def report():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, f1_score
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    PREDS = pickle.load(open(OUT + "/preds.pkl", "rb")); BL = json.load(open(OUT + "/baselines.json")) if os.path.exists(OUT + "/baselines.json") else {"halueval": {}, "hb": {}}
    rows = []
    for (tag, cond, seed), v in PREDS.items():
        for d in DOMS:
            for var, p in v[d].items():
                y = np.tile([0, 1], len(p) // 2)
                rows.append(dict(model=tag, cond=cond, seed=seed, domain=d, variant=var, auroc=roc_auc_score(y, p), f1=f1_score(y, (p > .5).astype(int)),
                                 ece=ece(p, y), flag=float(np.mean(p[y == 0] > .5))))
    R = pd.DataFrame(rows); R.to_csv(OUT + "/metrics_runs.csv", index=False)
    S = R.groupby(["model", "cond", "domain", "variant"])[["auroc", "f1", "ece", "flag"]].agg(["mean", "std"]); S.columns = ["_".join(c) for c in S.columns]; S = S.reset_index()
    S.to_csv(OUT + "/metrics_summary.csv", index=False)
    # main table (original source)
    base = [("TF-IDF response-only LR", "tfidf_hyp"), ("Surface features LR", "features_lr"), ("Zero-shot NLI", "zeroshot_nli")]
    M = {}
    for nm, k in base:
        if all(k in BL["halueval"].get(d, {}) for d in DOMS): M[nm] = {DN[d]: f"{BL['halueval'][d][k]:.3f}" for d in DOMS}
    for (tag, cond), g in S[S.variant == "orig"].groupby(["model", "cond"]):
        M[f"{tag} | {LABEL[cond]}"] = {DN[r.domain]: fmt(r.auroc_mean, r.auroc_std) for r in g.itertuples()}
    T = pd.DataFrame(M).T[[DN[d] for d in DOMS]]; T.to_csv(OUT + "/tables/main_auroc.csv"); open(OUT + "/tables/main_auroc.tex", "w").write(T.to_latex().replace("±", r"$\pm$"))
    # paired bootstrap tests over test items (pairs), AUROC averaged over seeds
    ns = {d: len(next(iter(PREDS.values()))[d]["orig"]) // 2 for d in DOMS}; rs = np.random.RandomState(0)
    IX = {d: [np.concatenate([2 * i, 2 * i + 1]) for i in (rs.randint(0, ns[d], ns[d]) for _ in range(B_BOOT))] for d in DOMS}
    get = lambda t, c, var, d: [v[d][var] for (a, b, s), v in sorted(PREDS.items()) if a == t and b == c and var in v[d]]
    cache = {}
    def bvec(key, d):
        if (key, d) not in cache:
            ps = get(*key, d); y = np.tile([0, 1], ns[d])
            cache[(key, d)] = (np.mean([roc_auc_score(y, p) for p in ps]), np.array([np.mean([roc_auc_score(y[r], p[r]) for p in ps]) for r in IX[d]]))
        return cache[(key, d)]
    COMP = [("full vs response-only", ("small", "full", "orig"), ("small", "hyp", "orig")), ("+aug(random) vs full", ("small", "aug_rand", "orig"), ("small", "full", "orig")),
            ("+aug(random+hard) vs full", ("small", "aug_hard", "orig"), ("small", "full", "orig")), ("PoE vs full", ("small", "poe", "orig"), ("small", "full", "orig")),
            ("+aug(random+hard) vs response-only", ("small", "aug_hard", "orig"), ("small", "hyp", "orig")), ("+aug(random+hard) vs PoE", ("small", "aug_hard", "orig"), ("small", "poe", "orig")),
            ("NLI-init full vs small full", ("nli", "full", "orig"), ("small", "full", "orig")), ("NLI-init +aug vs NLI-init full", ("nli", "aug_hard", "orig"), ("nli", "full", "orig")),
            ("base full vs small full", ("base", "full", "orig"), ("small", "full", "orig")), ("base +aug vs base full", ("base", "aug_hard", "orig"), ("base", "full", "orig")),
            ("source sensitivity: small full (orig-random)", ("small", "full", "orig"), ("small", "full", "rand")), ("source sensitivity: small full (orig-hard)", ("small", "full", "orig"), ("small", "full", "hard")),
            ("source sensitivity: NLI-init full (orig-random)", ("nli", "full", "orig"), ("nli", "full", "rand")), ("source sensitivity: PoE (orig-random)", ("small", "poe", "orig"), ("small", "poe", "rand")),
            ("source sensitivity: +aug(random) (orig-random)", ("small", "aug_rand", "orig"), ("small", "aug_rand", "rand")), ("source sensitivity: +aug(random+hard) (orig-hard)", ("small", "aug_hard", "orig"), ("small", "aug_hard", "hard"))]
    T_ = []
    for name, a, b in COMP:
        for d in DOMS:
            if not get(*a, d) or not get(*b, d): continue
            (pa, va), (pb, vb) = bvec(a, d), bvec(b, d); df = va - vb
            T_.append(dict(comparison=name, domain=d, diff=pa - pb, ci_low=np.percentile(df, 2.5), ci_high=np.percentile(df, 97.5),
                           p=min(1.0, max(2 * min((df <= 0).mean(), (df >= 0).mean()), 1 / (B_BOOT + 1)))))
    TT = pd.DataFrame(T_)
    if len(TT): TT["p_holm"] = holm(TT["p"].values); TT.to_csv(OUT + "/stats_tests.csv", index=False)
    # HaluBench transfer (trained on HaluEval, tested on HaluBench sources)
    HBT = None
    if os.path.exists(OUT + "/hb_labels.pkl"):
        HY = pickle.load(open(OUT + "/hb_labels.pkl", "rb"))
        out = [dict(model=t, cond=c, seed=s, source=src, auroc=roc_auc_score(HY[src], p)) for (t, c, s), v in PREDS.items() for src, p in v.get("hb", {}).items() if src in HY]
        if out:
            HB_ = pd.DataFrame(out); HBT = HB_.groupby(["model", "cond", "source"]).auroc.agg(["mean", "std"]).reset_index()
            HBT["auroc"] = [fmt(m, s) for m, s in zip(HBT["mean"], HBT["std"])]; HBT.to_csv(OUT + "/halubench_transfer.csv", index=False)
    if BL["hb"]: pd.DataFrame(BL["hb"]).T.to_csv(OUT + "/tables/halubench_within_baselines.csv")
    if BL["halueval"]: pd.DataFrame(BL["halueval"]).T.drop(columns=["top_neg", "top_pos"], errors="ignore").to_csv(OUT + "/tables/halueval_baselines.csv")
    # figures
    sv = lambda f, n: (f.savefig(f"{OUT}/figures/{n}.png", bbox_inches="tight"), f.savefig(f"{OUT}/figures/{n}.pdf", bbox_inches="tight"), plt.close(f))
    lookup = lambda t, c, var, d: S[(S.model == t) & (S.cond == c) & (S.variant == var) & (S.domain == d)]
    bars = [("TF-IDF response-only", None, None)] + [(f"{t} {LABEL[c]}", t, c) for t, cs in [("small", CONDS), ("nli", ["full", "aug_hard"]), ("base", ["hyp", "full", "aug_hard"])] for c in cs if ((S.model == t) & (S.cond == c)).any()]
    fig, ax = plt.subplots(figsize=(13, 4.6)); w = .9 / len(bars)
    for i, (lab, t, c) in enumerate(bars):
        ys, es = [], []
        for d in DOMS:
            if t is None: ys.append(BL["halueval"].get(d, {}).get("tfidf_hyp", np.nan)); es.append(0)
            else: r = lookup(t, c, "orig", d); ys.append(r.auroc_mean.iloc[0]); es.append(0 if pd.isna(r.auroc_std.iloc[0]) else r.auroc_std.iloc[0])
        ax.bar(np.arange(3) + i * w - .45 + w / 2, ys, w, yerr=es, capsize=2, label=lab)
    ax.axhline(.5, ls="--", c="gray", lw=1); ax.set_xticks(range(3)); ax.set_xticklabels([DN[d] for d in DOMS]); ax.set_ylim(.4, 1.02); ax.set_ylabel("AUROC (mean ± std over seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncol=4, fontsize=7.5, frameon=False); sv(fig, "fig_main_auroc")
    mods = [(t, c) for t, c in [("small", "full"), ("small", "poe"), ("small", "aug_rand"), ("small", "aug_hard"), ("nli", "full"), ("nli", "aug_hard")] if ((S.model == t) & (S.cond == c)).any()]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, d in zip(axs, DOMS):
        for j, (var, nm) in enumerate([("orig", "original source"), ("rand", "random wrong source"), ("hard", "similar wrong source")]):
            ys = [lookup(t, c, var, d).auroc_mean.iloc[0] for t, c in mods]; es = [np.nan_to_num(lookup(t, c, var, d).auroc_std.iloc[0]) for t, c in mods]
            ax.bar(np.arange(len(mods)) + (j - 1) * .27, ys, .27, yerr=es, capsize=2, label=nm)
        ax.set_xticks(range(len(mods))); ax.set_xticklabels([f"{t}\n{LABEL[c]}" for t, c in mods], rotation=40, ha="right", fontsize=7); ax.set_title(DN[d]); ax.axhline(.5, ls="--", c="gray", lw=1)
    axs[0].set_ylabel("AUROC"); axs[2].legend(fontsize=7, loc="lower left"); sv(fig, "fig_source_permutation")
    if HBT is not None:
        srcs = sorted(HBT.source.unique()); cs = [("small", "hyp"), ("small", "full"), ("small", "aug_hard"), ("small", "poe")]; fig, ax = plt.subplots(figsize=(10, 4)); w = .8 / (len(cs) + 1)
        for i, (t, c) in enumerate(cs):
            g = HBT[(HBT.model == t) & (HBT.cond == c)].set_index("source"); ax.bar(np.arange(len(srcs)) + i * w, [g["mean"].get(s, np.nan) for s in srcs], w, label=f"{t} {LABEL[c]} (trained on HaluEval)")
        ax.bar(np.arange(len(srcs)) + len(cs) * w, [BL["hb"].get(s, {}).get("tfidf_cv", np.nan) for s in srcs], w, label="TF-IDF response-only, 5-fold CV inside HaluBench", color="gray")
        ax.axhline(.5, ls="--", c="gray", lw=1); ax.set_xticks(np.arange(len(srcs)) + .4 - w / 2); ax.set_xticklabels(srcs, rotation=20); ax.set_ylabel("AUROC"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False); sv(fig, "fig_halubench_transfer")
    if BL["halueval"]:
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        for ax, d in zip(axs, DOMS):
            w_ = BL["halueval"][d]["top_neg"] + BL["halueval"][d]["top_pos"]; ax.barh(range(len(w_)), [x[1] for x in w_], color=["tab:blue"] * 8 + ["tab:red"] * 8)
            ax.set_yticks(range(len(w_))); ax.set_yticklabels([x[0] for x in w_], fontsize=7); ax.set_title(DN[d]); ax.set_xlabel("LR weight (red: hallucinated)")
        sv(fig, "fig_response_words")
    json.dump(dict(profile=A.profile, epochs=A.epochs, seeds=SEEDS, ntr=NTR, nte=NTE, maxlen=MAXLEN, grid=[(a, b, c, d) for a, b, c, d, _, _ in GRID], bootstrap=B_BOOT), open(OUT + "/run_config.json", "w"), indent=1)
    zp = OUT + "/final_results.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(OUT + "/**/*", recursive=True):
            if os.path.isfile(f) and not f.endswith(".zip"): z.write(f, os.path.relpath(f, OUT))
    print("\n=== MAIN TABLE (AUROC, original source) ===\n" + T.to_string())
    if len(TT): print("\n=== PAIRED BOOTSTRAP TESTS ===\n" + TT.round(3).to_string(index=False))
    if HBT is not None: print("\n=== HaluBench transfer (AUROC) ===\n" + HBT.pivot(index="source", columns=["model", "cond"], values="auroc").to_string())
    if BL["hb"]: print("\n=== Within-HaluBench response-only baselines ===\n" + pd.DataFrame(BL["hb"]).T.round(3).to_string())
    print(f"\nDone. Send me: {zp}")

if __name__ == "__main__":
    os.makedirs(OUT + "/figures", exist_ok=True); os.makedirs(OUT + "/tables", exist_ok=True)
    if not A.report_only: run_experiments()
    report()
