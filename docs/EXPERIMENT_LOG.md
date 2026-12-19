# Experiment log (what was run, where the results are)

All GPU runs used a single Google Colab T4 GPU (16 GB). Library versions of the later runs: transformers 4.51.3, tokenizers 0.21.4, torch 2.14, sentencepiece 0.2.3.
In three runs (3-epoch interventions, PoE/NLI-init 3 epochs, DeBERTa-v3-large) the fast tokenizer could not be built (protobuf version conflict) and the code fell back to the slow SentencePiece tokenizer.

| Step | What | Files |
|---|---|---|
| Pilot | first protocol (300 test items per task); not used in the paper | `results/round1/`, `figures/` |
| Main run | `src/run_all.py --profile plus`: small / NLI-init / base encoders; response-only, full, +aug (random), +aug (random+similar), PoE; seeds 1-3 (base 1-2); HaluBench transfer; bootstrap tests | `results/main_run/` |
| Round 2, pass 1 | test metadata, data scaling (1/8, 1/4, 1/2), 3-epoch response-only and full, zero-shot Qwen2.5-1.5B-Instruct | `results/round2_run/` |
| Round 2, pass 2 | 3-epoch +aug, PoE, NLI-init; zero-shot Qwen2.5-7B-Instruct (4-bit); DeBERTa-v3-large response-only | `results/round2_pass2/` |
| Round 2, pass 3 | DeBERTa-v3-large full (gradient checkpointing); RCT (3 epochs); HaluBench transfer of response-only/full/PoE/RCT | `results/round2_pass3/` |
| Round 2, pass 4 | RCT-Q (3 epochs) | `results/round2_pass4/` |

Merged predictions of everything are in `results/round2_pass4/round2_preds.pkl` (keys: `(tag, condition, seed)`; tags `ep3`, `ep3nli`, `scale0.125`..., `large2ep`, `tr3`; language-model scores under `llm|<model>`).
Analysis: `src/analyze_round2.py`; contrasts used in the paper: `scripts/round2_*contrasts.py`, `scripts/pairwise_*.py`, `scripts/wrong_source_bounds.py`.
