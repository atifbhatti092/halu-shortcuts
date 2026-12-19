#!/usr/bin/env python
"""Round 2 experiments (same data, splits and test items as run_all.py, so results are directly comparable):
  meta     test-set metadata (length, overlap, digits) for stratified analysis       (CPU, ~1 min)
  scaling  training-set size 1/8, 1/4, 1/2 of the main run: response-only, full, +aug  (GPU, ~30-40 min)
  epochs   3 epochs instead of 1 for response-only and full                           (GPU, ~30 min)
  epochs2  3 epochs for +aug, PoE and NLI-init full (GPU, ~50 min)
  rct      residual counterfactual training (PoE + counterfactual negatives), 3 epochs, 2 seeds (GPU, ~25 min)
  rct_transfer  response-only/full/PoE/RCT evaluated on HaluBench, 3 epochs, seed 1 (GPU, ~25 min)
  large    DeBERTa-v3-large, response-only and full, 2 epochs (GPU, ~45 min per seed)
  llm      zero-shot LLM judge (--llm Qwen/Qwen2.5-7B-Instruct --llm_4bit for the 7B model, ~40 min) with source, with a wrong source, and response-only    (GPU, ~10-20 min)
Usage: python src/round2.py --out out_r2 [--stages meta,scaling,epochs,llm] [--smoke] [--llm Qwen/Qwen2.5-1.5B-Instruct] [--llm_items 300]
Resumable (<out>/round2_preds.pkl). Then: python src/analyze_round2.py --main results/main_run/predictions.npz --r2 out_r2
"""
import sys, os, json, pickle, time, zipfile, glob, argparse, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import run_all as R
a2 = argparse.ArgumentParser()
a2.add_argument("--stages", default="meta,scaling,epochs,llm"); a2.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct"); a2.add_argument("--llm_items", type=int, default=300); a2.add_argument("--llm_4bit", action="store_true"); a2.add_argument("--ep2", default="all", choices=["all", "aug", "poe_nli"]); a2.add_argument("--large_conds", default="hyp,full"); a2.add_argument("--ckpt", action="store_true")
B, _ = a2.parse_known_args()
OUT = R.OUT; PK = OUT + "/round2_preds.pkl"
SRC = ("You are checking a response against its source.\n\nSource:\n{src}\n\nResponse:\n{resp}\n\n"
       "Is every claim in the response supported by the source? Answer with Yes or No.")
RESP = ("Response:\n{resp}\n\nDoes this response contain false, made-up or unsupported information? Answer with Yes or No.")

def save(PREDS): pickle.dump(PREDS, open(PK, "wb"))

def stage_meta(D):
    M = {}
    for d in R.DOMS:
        te = D[d]["te"]; p, h, _ = R.base_rows(te)
        M[d + "_feats"] = R.feats(p, h)                                  # words, chars, overlap with source, digits (2 rows per item)
        M[d + "_src_words"] = np.array([len(x.split()) for x in te["P"]])
    np.savez_compressed(OUT + "/test_meta.npz", **M); R.log("meta saved")

def sub(D, frac):
    return {d: {"tr": {k: v[:max(40, int(frac * R.NTR[d]))] for k, v in D[d]["tr"].items()}, "te": D[d]["te"]} for d in R.DOMS}

def one_run(PREDS, key, name, tok, Ds, D, HARD, TEP, cond, seed, lr, bs, epochs, BIAS=None, ckpt=False, HB=None):
    if key in PREDS: return
    t = time.time(); prem, hyps, lab, bias = R.make_train(cond, seed, Ds, HARD, BIAS)
    model = R.load_model(name, seed)
    if ckpt: model.gradient_checkpointing_enable(); model.config.use_cache = False     # saves activation memory (large model)
    R.train(model, tok, prem, hyps, lab, bias, lr, bs, seed, epochs)
    PREDS[key] = R.evaluate(model, tok, cond, D, HB, TEP); del model
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass
    save(PREDS); R.log(f"{key} n_train={len(lab)} {time.time() - t:.0f}s")

def stage_scaling(D, TEP, PREDS):
    name = "tiny" if R.SMOKE else "microsoft/deberta-v3-small"; tok = R.get_tok(name)
    for frac in [0.125, 0.25, 0.5]:
        Ds = sub(D, frac); HARD = {d: R.hard_partner(Ds[d]["tr"]["P"]) for d in R.DOMS}
        for seed in R.SEEDS:
            for cond in ["hyp", "full", "aug_hard"]:
                one_run(PREDS, ("scale%.3f" % frac, cond, seed), name, tok, Ds, D, HARD, TEP, cond, seed, 3e-4 if R.SMOKE else 3e-5, 16 if R.SMOKE else 32, 1)

def stage_epochs(D, TEP, PREDS):
    name = "tiny" if R.SMOKE else "microsoft/deberta-v3-small"; tok = R.get_tok(name)
    for seed in R.SEEDS[:2]:
        for cond in ["hyp", "full"]:
            one_run(PREDS, ("ep3", cond, seed), name, tok, D, D, None, TEP, cond, seed, 3e-4 if R.SMOKE else 3e-5, 16 if R.SMOKE else 32, 3)

def stage_epochs2(D, TEP, PREDS):
    """3 epochs for the interventions (small +aug random+similar, small PoE) and the NLI-initialised full model. --ep2 aug | poe_nli | all"""
    HARD = {d: R.hard_partner(D[d]["tr"]["P"]) for d in R.DOMS}; BIAS = {d: R.oof_bias(D[d]["tr"]) for d in R.DOMS}
    lr, bs = (3e-4, 16) if R.SMOKE else (3e-5, 32)
    jobs = [("aug", "small", "microsoft/deberta-v3-small", "aug_hard", "ep3"), ("poe_nli", "small", "microsoft/deberta-v3-small", "poe", "ep3"), ("poe_nli", "nli", "cross-encoder/nli-deberta-v3-small", "full", "ep3nli")]
    for grp, tag, name, cond, key0 in jobs:
        if B.ep2 not in ("all", grp): continue
        name = "tiny" if R.SMOKE else name; tok = R.get_tok(name)
        for seed in R.SEEDS[:2]: one_run(PREDS, (key0, cond, seed), name, tok, D, D, HARD, TEP, cond, seed, lr, bs, 3, BIAS)

def stage_rct(D, TEP, PREDS):
    """Residual counterfactual training (PoE + source-counterfactual negatives), small encoder, 3 epochs, seeds 1 and 2."""
    HARD = {d: R.hard_partner(D[d]["tr"]["P"]) for d in R.DOMS}; BIAS = {d: R.oof_bias(D[d]["tr"]) for d in R.DOMS}
    name = "tiny" if R.SMOKE else "microsoft/deberta-v3-small"; tok = R.get_tok(name); lr, bs = (3e-4, 16) if R.SMOKE else (3e-5, 32)
    for seed in R.SEEDS[:2]: one_run(PREDS, ("ep3", "rct", seed), name, tok, D, D, HARD, TEP, "rct", seed, lr, bs, 3, BIAS)

def stage_rctq(D, TEP, PREDS):
    """RCT with the response-only expert fitted on the augmented distribution (RCT-Q), small encoder, 3 epochs, seeds 1 and 2."""
    HARD = {d: R.hard_partner(D[d]["tr"]["P"]) for d in R.DOMS}
    name = "tiny" if R.SMOKE else "microsoft/deberta-v3-small"; tok = R.get_tok(name); lr, bs = (3e-4, 16) if R.SMOKE else (3e-5, 32)
    for seed in R.SEEDS[:2]: one_run(PREDS, ("ep3", "rctq", seed), name, tok, D, D, HARD, TEP, "rctq", seed, lr, bs, 3, None)

def stage_rct_transfer(D, TEP, PREDS):
    """Transfer to HaluBench (seed 1): response-only, full, PoE and RCT, small encoder, 3 epochs, all evaluated on HaluBench sources."""
    HB = R.load_halubench()
    if HB: pickle.dump({s: v["y"] for s, v in HB.items()}, open(OUT + "/hb_labels.pkl", "wb"))
    HARD = {d: R.hard_partner(D[d]["tr"]["P"]) for d in R.DOMS}; BIAS = {d: R.oof_bias(D[d]["tr"]) for d in R.DOMS}
    name = "tiny" if R.SMOKE else "microsoft/deberta-v3-small"; tok = R.get_tok(name); lr, bs = (3e-4, 16) if R.SMOKE else (3e-5, 32)
    for cond in ["hyp", "full", "poe", "rct"]: one_run(PREDS, ("tr3", cond, 1), name, tok, D, D, HARD, TEP, cond, 1, lr, bs, 3, BIAS, HB=HB)

def stage_large(D, TEP, PREDS):
    """DeBERTa-v3-large, response-only and full, 2 epochs (seed 1 by default; --seeds 1,2 for two). Retries with a smaller batch on out-of-memory."""
    import torch
    name = "tiny" if R.SMOKE else "microsoft/deberta-v3-large"; tok = R.get_tok(name)
    for seed in R.SEEDS[:2]:
        for cond in B.large_conds.split(","):
            for bs in ([16] if R.SMOKE else [8, 4] if B.ckpt else [16, 8]):
                try: one_run(PREDS, ("large2ep", cond, seed), name, tok, D, D, None, TEP, cond, seed, 3e-4 if R.SMOKE else 1e-5, bs, 2, ckpt=B.ckpt and not R.SMOKE); break
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower(): raise
                    R.log(f"OOM with batch size {bs}, retrying smaller"); torch.cuda.empty_cache()

def stage_llm(D, TEP, PREDS):
    import torch
    if R.SMOKE or not torch.cuda.is_available(): R.log("LLM stage skipped (smoke mode or no GPU)"); return
    from transformers import AutoTokenizer, AutoModelForCausalLM
    key = "llm|" + B.llm; S = PREDS.get(key, {}); m = min(B.llm_items, R.NTE); cut = lambda s, n: s if len(s) <= n else s[:n]
    tok = AutoTokenizer.from_pretrained(B.llm); tok.padding_side = "left"
    if B.llm_4bit:    # needs: pip install bitsandbytes; lets a 7B model fit on a 16 GB GPU
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(B.llm, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16), device_map={"": 0}).eval()
    else: model = AutoModelForCausalLM.from_pretrained(B.llm, torch_dtype=torch.float16).to("cuda").eval()
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    def score(prompts, bs):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        order = np.argsort([len(t) for t in texts]); out = np.zeros(len(texts), np.float32)
        for k in range(0, len(order), bs):
            b = order[k:k + bs]; enc = tok([texts[i] for i in b], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad(): lg = model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(lg, -1); out[b] = (lp[:, yes] - lp[:, no]).cpu().numpy()
        return out
    for d in R.DOMS:
        te = D[d]["te"]; rp = TEP[d]["rand"][:m]
        resp = [x for i in range(m) for x in (te["G"][i], te["B"][i])]
        src = [x for i in range(m) for x in (te["P"][i], te["P"][i])]; srcw = [x for i in range(m) for x in (te["P"][rp[i]], te["P"][rp[i]])]
        for var, prompts, bs, sign in [("src", [SRC.format(src=cut(s, 5000), resp=cut(r, 1500)) for s, r in zip(src, resp)], 4, -1),
                                       ("src_rand", [SRC.format(src=cut(s, 5000), resp=cut(r, 1500)) for s, r in zip(srcw, resp)], 4, -1),
                                       ("resp", [RESP.format(resp=cut(r, 1500)) for r in resp], 16, 1)]:
            if (d, var) in S: continue
            t = time.time(); S[(d, var)] = sign * score(prompts, bs); PREDS[key] = S; save(PREDS); R.log(f"llm {d}/{var} {time.time() - t:.0f}s")   # score = hallucination score
    del model; torch.cuda.empty_cache()

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    try:
        import transformers, tokenizers, torch; R.log("versions: transformers", transformers.__version__, "tokenizers", tokenizers.__version__, "torch", torch.__version__)
        try: import sentencepiece; R.log("sentencepiece", sentencepiece.__version__)
        except Exception as e: R.log("sentencepiece NOT importable:", repr(e)[:100])
    except Exception: pass
    PREDS = pickle.load(open(PK, "rb")) if os.path.exists(PK) else {}
    D = R.load_data(); TEP = {d: dict(rand=R.rand_partner(R.pd.factorize(D[d]["te"]["P"])[0], 0), hard=R.hard_partner(D[d]["te"]["P"])) for d in R.DOMS}
    for st in B.stages.split(","):
        R.log(f"=== stage {st} ===")
        try: {"meta": lambda: stage_meta(D), "scaling": lambda: stage_scaling(D, TEP, PREDS), "epochs": lambda: stage_epochs(D, TEP, PREDS), "epochs2": lambda: stage_epochs2(D, TEP, PREDS), "rct": lambda: stage_rct(D, TEP, PREDS), "rctq": lambda: stage_rctq(D, TEP, PREDS), "rct_transfer": lambda: stage_rct_transfer(D, TEP, PREDS), "large": lambda: stage_large(D, TEP, PREDS), "llm": lambda: stage_llm(D, TEP, PREDS)}[st]()
        except Exception: R.log(f"STAGE {st} FAILED:\n" + "".join(traceback.format_exc().splitlines(True)[-6:]))
    with zipfile.ZipFile(OUT + "/round2_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(OUT + "/**/*", recursive=True):
            if os.path.isfile(f) and not f.endswith(".zip"): z.write(f, os.path.relpath(f, OUT))
    print("\nDone. Send me:", OUT + "/round2_results.zip")
