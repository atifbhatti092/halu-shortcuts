#!/usr/bin/env python
"""Export the exact HaluBench subset used for the transfer experiments (5 sources, at most 400 items each, HaluEval-derived source removed).
Needs internet access to Hugging Face:  python scripts/export_halubench.py  ->  data/halubench_subset.jsonl
Check the licence of PatronusAI/HaluBench on its dataset card before you redistribute the file."""
import json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.argv = [sys.argv[0]]; sys.path.insert(0, os.path.join(ROOT, "src"))
import run_all as R
HB = R.load_halubench()
assert HB, "HaluBench could not be loaded (internet / Hugging Face access needed)"
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
with open(os.path.join(ROOT, "data", "halubench_subset.jsonl"), "w", encoding="utf-8") as f:
    for src, v in HB.items():
        for p, h, y in zip(v["P"], v["H"], v["y"]): f.write(json.dumps({"source_dataset": src, "passage": p, "question_and_answer": h, "hallucinated": int(y)}, ensure_ascii=False) + "\n")
print({s: len(v["y"]) for s, v in HB.items()}, "-> data/halubench_subset.jsonl")
