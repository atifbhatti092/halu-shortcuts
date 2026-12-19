"""CPU test of analyze_round2.py with the real main-run predictions and synthetic round-2 inputs."""
import os, sys, pickle, shutil, subprocess, numpy as np
root = os.path.join(os.path.dirname(__file__), ".."); tmp = os.path.join(root, "test_r2"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
rs = np.random.RandomState(0); DOMS = ["qa", "dialogue", "summarization"]; y = np.tile([0, 1], 600)
mk = lambda: np.clip(y * .5 + rs.rand(1200) * .7, 0, 1).astype(np.float32)
R2 = {}
for f in [0.125, 0.25, 0.5]:
    for c in ["hyp", "full", "aug_hard"]:
        for s in [1, 2]: R2[("scale%.3f" % f, c, s)] = {d: ({"orig": mk()} if c == "hyp" else {"orig": mk(), "rand": mk(), "hard": mk()}) for d in DOMS}
for c in ["hyp", "full", "aug_hard", "poe", "rct"]:
    for s in [1, 2]: R2[("ep3", c, s)] = {d: ({"orig": mk()} if c == "hyp" else {"orig": mk(), "rand": mk(), "hard": mk()}) for d in DOMS}
for s in [1, 2]: R2[("ep3nli", "full", s)] = {d: {"orig": mk(), "rand": mk(), "hard": mk()} for d in DOMS}
for c in ["hyp", "full"]:
    R2[("large2ep", c, 1)] = {d: ({"orig": mk()} if c == "hyp" else {"orig": mk(), "rand": mk(), "hard": mk()}) for d in DOMS}
for c in ["hyp", "full", "poe", "rct"]: R2[("tr3", c, 1)] = {**{d: ({"orig": mk()} if c == "hyp" else {"orig": mk(), "rand": mk(), "hard": mk()}) for d in DOMS}, "hb": {"DROP": rs.rand(400).astype(np.float32)}}
pickle.dump({"DROP": (rs.rand(400) > .5).astype(int)}, open(tmp + "/hb_labels.pkl", "wb"))
R2["llm|Qwen/test"] = {(d, v): (rs.rand(600) + np.tile([0, .3], 300)).astype(np.float32) for d in DOMS for v in ["src", "src_rand", "resp"]}
pickle.dump(R2, open(tmp + "/round2_preds.pkl", "wb"))
meta = {}
for d in DOMS:
    wf = rs.randint(5, 60, 600); wh = wf + rs.randint(-8, 20, 600); F = np.zeros((1200, 4)); F[0::2, 0] = wf; F[1::2, 0] = wh; meta[d + "_feats"] = F; meta[d + "_src_words"] = rs.randint(50, 500, 600)
np.savez(tmp + "/test_meta.npz", **meta)
r = subprocess.run([sys.executable, os.path.join(root, "src", "analyze_round2.py"), "--main", os.path.join(root, "results/main_run/predictions.npz"), "--r2", tmp], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:]); assert r.returncode == 0
for f in ["scaling_table.csv", "epochs_table.csv", "llm_table.csv", "length_stratified.csv", "fig_scaling.png"]: assert os.path.exists(f"{tmp}/analysis/{f}"), f
shutil.rmtree(tmp); print("ROUND2 ANALYSIS TEST PASSED")
