"""Dry run of the round-2 stage functions with torch and model code replaced by stubs (checks wiring: arguments, keys, resume logic)."""
import sys, types, os, tempfile, pickle
tmp = tempfile.mkdtemp(); sys.argv = [sys.argv[0], "--smoke", "--out", tmp + "/o", "--seeds", "1,2,3", "--ep2", "all"]
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
fake = types.ModuleType("torch"); fake.Tensor = type("Tensor", (), {}); fake.cuda = types.SimpleNamespace(empty_cache=lambda: None, is_available=lambda: False); sys.modules["torch"] = fake
import numpy as np, round2 as R2
R = R2.R; calls = []
R.load_model = lambda name, seed: object()
R.train = lambda model, tok, prem, hyps, lab, bias, lr, bs, seed, epochs: calls.append((len(lab), bias is not None, epochs, lr))
def fake_eval(model, tok, cond, D, HB, TEP):
    n = len(D["qa"]["te"]["P"]) * 2; mk = lambda: np.random.rand(n).astype(np.float32)
    return {d: ({"orig": mk()} if cond == "hyp" else {"orig": mk(), "rand": mk(), "hard": mk()}) for d in R.DOMS}
R.evaluate = fake_eval
os.makedirs(R.OUT, exist_ok=True); D = R.load_data(); TEP = {d: dict(rand=R.rand_partner(R.pd.factorize(D[d]["te"]["P"])[0], 0), hard=R.hard_partner(D[d]["te"]["P"])) for d in R.DOMS}
P = {}
R2.load_halubench = None; R.load_halubench = lambda: None
R2.stage_scaling(D, TEP, P); R2.stage_rct(D, TEP, P); R2.stage_rctq(D, TEP, P); R2.stage_rct_transfer(D, TEP, P); R2.stage_epochs(D, TEP, P); R2.stage_epochs2(D, TEP, P); R2.stage_large(D, TEP, P)
keys = sorted(set((k[0], k[1]) for k in P)); print(keys)
assert ("ep3", "rct") in keys and ("ep3", "rctq") in keys and ("tr3", "rct") in keys and ("tr3", "hyp") in keys and ("ep3", "aug_hard") in keys and ("ep3", "poe") in keys and ("ep3nli", "full") in keys and ("large2ep", "hyp") in keys and ("large2ep", "full") in keys
assert any(c[1] and c[2] == 3 for c in calls), "PoE bias must reach the 3-epoch run"
n0 = len(calls); R2.stage_epochs2(D, TEP, P); assert len(calls) == n0, "finished runs must be skipped"
print("ROUND2 STAGE DRY-RUN PASSED")
