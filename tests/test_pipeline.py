"""CPU-only tests (no torch needed): data helpers, partners, PoE bias, baselines, and the full reporting stage on fake predictions.
Run:  python tests/test_pipeline.py   (or pytest)"""
import os, sys, pickle, shutil
sys.argv = [sys.argv[0], "--smoke", "--out", "test_out"]
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import run_all as R

def test_all():
    shutil.rmtree(R.OUT, ignore_errors=True); os.makedirs(R.OUT + "/figures"); os.makedirs(R.OUT + "/tables")
    D = R.load_data()
    for d in R.DOMS:
        assert len(D[d]["tr"]["P"]) == 48 and len(D[d]["te"]["P"]) == 20
    ids = pd.factorize(D["qa"]["tr"]["P"])[0]; rp = R.rand_partner(ids, 1)
    assert all(ids[rp[i]] != ids[i] for i in range(len(ids)))
    hp = R.hard_partner(D["qa"]["tr"]["P"]); assert all(hp[i] != i for i in range(len(hp)))
    HARD = {d: R.hard_partner(D[d]["tr"]["P"]) for d in R.DOMS}; BIAS = {d: R.oof_bias(D[d]["tr"]) for d in R.DOMS}
    assert BIAS["qa"].shape == (96, 2)
    n = {}
    for cond in R.CONDS:
        prem, hyps, lab, bias = R.make_train(cond, 1, D, HARD, BIAS); n[cond] = len(lab)
        assert len(prem) == len(hyps) == len(lab); assert (bias is not None) == (cond == "poe")
    assert n["hyp"] == n["full"] == n["poe"] == 288 and n["aug_rand"] == 288 + 144 and n["aug_hard"] == 288 + 288
    prem, hyps, lab, bias = R.make_train('rct', 1, D, HARD, BIAS); assert len(lab) == 288 + 288 and len(bias) == len(lab)
    # a counterfactual row (label 1) must carry the bias of the faithful response it was made from
    assert np.allclose(bias[96:99], BIAS['qa'][0::2][:3]) and lab[96] == 1 and np.allclose(bias[144:147], BIAS['qa'][0::2][:3])
    prem, hyps, lab, bias = R.make_train('rctq', 1, D, HARD, BIAS); assert len(lab) == 288 + 288 and bias.shape == (len(lab), 2)
    R.baselines(D, None)
    rs = np.random.RandomState(0); P = {}
    for tag, cond, seed in [(t, c, s) for t, _, cs, ss, _, _ in R.GRID for c in cs for s in ss]:
        v = {}
        for d in R.DOMS:
            y = np.tile([0, 1], R.NTE); mk = lambda: np.clip(y * .6 + rs.rand(len(y)) * .5, 0, 1).astype(np.float32)
            v[d] = {"orig": mk()} if cond == "hyp" else {"orig": mk(), "rand": mk(), "hard": mk()}
        P[(tag, cond, seed)] = v
    pickle.dump(P, open(R.OUT + "/preds.pkl", "wb"))
    R.B_BOOT = 50; R.report()
    for f in ["metrics_runs.csv", "metrics_summary.csv", "stats_tests.csv", "tables/main_auroc.csv", "final_results.zip", "figures/fig_main_auroc.png", "figures/fig_source_permutation.png", "figures/fig_response_words.png"]:
        assert os.path.exists(f"{R.OUT}/{f}"), f
    shutil.rmtree(R.OUT)

if __name__ == "__main__":
    test_all(); print("ALL TESTS PASSED")
