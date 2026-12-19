# halu-shortcuts

**Do fine-tuned hallucination detectors verify a response against its source, or pattern-match on the response alone?**
Code, data splits, predictions and statistics for a shortcut analysis of hallucination detection on HaluEval (question answering, knowledge-grounded dialogue, summarization), with transfer tests on HaluBench.

*Companion code of the manuscript "Do Hallucination Detectors Verify or Pattern-Match? Response-Only Shortcuts and the Limits of Source-Counterfactual Training on HaluEval" (under review).*

**Authors:** Muhammad Atif Sultan, Muhammad Usama Malik, Muhammad Usman, Muhammad Waqas Haider, Asmat Itihash, Muhammad Haseeb Nawaz, Saba Perveen, Saima Bibi,Shaheer Arif Nazeer, Ali Husnain.

## Main findings
- A response-only encoder (source replaced by an empty string) reaches AUROC 0.991 / 0.894 / 0.981 on QA / dialogue / summarization; hallucinated responses are 40 to 47% longer.
- Giving the encoder the source helps little and depends on training length (three epochs: +0.006 / +0.020 / -0.007 over response-only for the small model); where it helps most is on the 25% of items that response-only models find most ambiguous.
- Replacing the source by a wrong one costs a plainly fine-tuned small verifier at most 0.031 AUROC; zero-shot language models (Qwen2.5 1.5B and 7B) lose 0.31 and 0.25 on QA.
- Formal statements (paper, Section 3 and supplement): the AUROC lost under an independent wrong source bounds how far a verifier can exceed any response-only scorer.
- Source-counterfactual negatives make models source-dependent without raising in-domain AUROC; product-of-experts debiasing is neutral after three epochs; residual counterfactual training (RCT, RCT-Q) did not help.

## Repository layout
```
data/                    HaluEval splits used in the paper (jsonl), data card, HaluEval licence
src/run_all.py           main experiments, statistics, tables, figures
src/round2.py            round-2 experiments (scaling, 3 epochs, LLM judge, large model, RCT, RCT-Q)
src/analyze_round2.py    round-2 analysis (tables, ambiguity and length-stratified analysis, transfer)
scripts/                 data splits and checks, bound computations, contrasts, notebook generator, reference check
notebooks/               Colab/Kaggle notebooks for every run (r2_nb1 ... r2_nb8, all-in-one for Kaggle)
tests/                   CPU tests (pipeline, local data, analysis, stage wiring)
results/                 all metrics, tests, tables, figures and raw predictions (see docs/EXPERIMENT_LOG.md)
paper/references.bib     the 30 references with DOI/arXiv ids, reference_check.csv (Crossref/arXiv check)
docs/EXPERIMENT_LOG.md   what was run, in which order, with which library versions
```

## Quick start
```bash
pip install -r requirements.txt
python scripts/verify_data.py                 # checks that data/halueval_splits are the exact test items of the experiments
python tests/test_pipeline.py && python tests/test_local_data.py
# regenerate the main tables, tests and figures from the released predictions (no GPU needed)
mkdir out_repro && cp results/main_run/{preds.pkl,baselines.json,hb_labels.pkl} out_repro/
python src/run_all.py --report-only --out out_repro
# rerun the main experiment (about 30 minutes on a T4), offline with the shipped splits
python src/run_all.py --profile plus --out out_main --data_dir data/halueval_splits
```
GPU runs of the paper were made in Google Colab with `notebooks/r2_nb*.ipynb` (upload the repo zip, choose a T4 GPU, run all cells; a preflight cell checks the tokenizer).

## Data
See `data/README.md`. HaluEval (MIT licence) splits are included and verified; HaluBench is not redistributed (`scripts/export_halubench.py` recreates the subset).

## Notes
- `results/**/*.pkl` contain only numpy arrays and dictionaries (pickles should still only be loaded from trusted sources); the same main-run predictions are also in `results/main_run/predictions.npz`.
- GPU nondeterminism can change the last digit of AUROC values when re-running.
- Generative AI (Claude, Anthropic) assisted with code development, analysis scripts, derivations and drafting; the authors reviewed the results and take responsibility for the content.

## Citation and licence
See `CITATION.cff` (software and data splits) and `LICENSE` (MIT). HaluEval is licensed by its authors under the MIT licence (`data/LICENSE-HaluEval.txt`).
