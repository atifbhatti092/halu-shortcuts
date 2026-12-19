"""The shipped HaluEval splits must reproduce the experiments' test items, and run_all must be able to read them offline."""
import os, sys, numpy as np
root = os.path.join(os.path.dirname(__file__), ".."); sys.argv = [sys.argv[0], "--data_dir", os.path.join(root, "data", "halueval_splits")]; sys.path.insert(0, os.path.join(root, "src"))
import run_all as R
M = np.load(os.path.join(root, "results", "round2_run", "test_meta.npz")); D = R.load_data()
for d in R.DOMS:
    assert len(D[d]["tr"]["P"]) == R.NTR[d] and len(D[d]["te"]["P"]) == R.NTE
    p, h, _ = R.base_rows(D[d]["te"]); assert np.array_equal(R.feats(p, h), M[d + "_feats"]), d
print("LOCAL DATA TEST PASSED")
