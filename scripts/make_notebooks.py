#!/usr/bin/env python
"""Generate the independent round-2 notebooks (Colab or Kaggle): python scripts/make_notebooks.py"""
import json, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks")
INSTALL = "# pinned transformers: recent releases fail to convert the DeBERTa-v3 tokenizer\n!pip install -q \"transformers==4.51.3\" \"tokenizers<0.22\" sentencepiece protobuf tiktoken datasets accelerate scikit-learn matplotlib pandas tabulate 2>&1 | tail -3"
INSTALL_Q = INSTALL.replace("tabulate 2>&1", "tabulate bitsandbytes 2>&1")
PRE = '''# PREFLIGHT: checks the tokenizer now (not after 30 minutes) and tries automatic repairs if it is broken
import subprocess, sys
TEST = "import sys; sys.path.insert(0, %r); import transformers; print('transformers', transformers.__version__); import run_all as R; t = R.get_tok(%r); print(t('hello', 'world')['input_ids'][:6]); print('TOKENIZER OK')"
def ok():
    r = subprocess.run([sys.executable, "-c", TEST % (REPO + "/src", TOKENIZER_NAME)], capture_output=True, text=True)
    return "TOKENIZER OK" in r.stdout, (r.stdout + r.stderr)[-1800:]
good, msg = ok(); print(msg[-500:])
for cmd in ['pip install -q sentencepiece protobuf tiktoken "huggingface_hub<1.0" "transformers==4.46.3" "tokenizers==0.20.3"',
            'pip install -q "transformers==4.44.2" "tokenizers==0.19.1" "huggingface_hub<0.26" sentencepiece protobuf']:
    if good: break
    print("trying automatic repair:", cmd); print(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout[-300:]); good, msg = ok(); print(msg[-500:])
assert good, "Tokenizer preflight failed. Copy ALL the text printed above this error and send it to Claude:\\n" + msg'''

SETUP = '''import os, sys, glob, zipfile, shutil, time
T0 = time.time()
def safe_cwd():
    try: return os.getcwd()
    except Exception: return "/content"
def find_repo():
    for r in ["/content", "/kaggle/working", "/kaggle/input", safe_cwd()]:
        if not os.path.isdir(r): continue
        for d, dirs, files in os.walk(r):
            dirs[:] = [x for x in dirs if x not in ("drive", "sample_data", ".config", ".git", "__pycache__") and d.count(os.sep) - r.count(os.sep) < 5]
            if os.path.basename(d) == "src" and "run_all.py" in files: return os.path.dirname(d)
REPO = find_repo()
if REPO is None:
    zips = [z for r in ["/content", "/kaggle/working", "/kaggle/input", safe_cwd()] if os.path.isdir(r) for z in glob.glob(r + "/*.zip") + glob.glob(r + "/*/*.zip") if "shortcut" in os.path.basename(z).lower()]
    print("zip candidates:", zips)
    if zips: zipfile.ZipFile(zips[0]).extractall("/content" if os.path.isdir("/content") else "/kaggle/working"); REPO = find_repo()
assert REPO, "Repo not found. Colab: upload halu-shortcuts-final.zip in the Files panel. Kaggle: add the repo zip as a Dataset to this notebook (Add input). Then run this cell again."
if REPO.startswith("/kaggle/input"):          # Kaggle inputs are read-only: work on a copy
    shutil.copytree(REPO, "/kaggle/working/halu-shortcuts", dirs_exist_ok=True); REPO = "/kaggle/working/halu-shortcuts"
os.chdir(REPO); sys.path.insert(0, REPO + "/src"); OUT2 = REPO + "/out_r2"; os.makedirs(OUT2, exist_ok=True)
print("REPO =", REPO)
import torch; assert torch.cuda.is_available(), "No GPU: Colab Runtime > Change runtime type > T4 GPU; Kaggle Settings > Accelerator > GPU T4"
print("GPU:", torch.cuda.get_device_name(0))
try:
    import urllib.request; urllib.request.urlopen("https://huggingface.co", timeout=15); print("Internet OK")
except Exception as e: raise SystemExit("No internet. Kaggle: Settings > Internet > On (needs phone verification). Error: " + str(e)[:80])'''
PKG = '''import zipfile, glob
zp = ("/kaggle/working/" if os.path.isdir("/kaggle/working") else "/content/" if os.path.isdir("/content") else "") + "RESULT_NAME.zip"
for f in ["round2_preds.pkl", "log.txt"]:
    p = OUT2 + "/" + f; print(f, "->", ("OK %d bytes" % os.path.getsize(p)) if os.path.exists(p) else "MISSING: the run did not finish; read the last lines of the run cell")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(OUT2 + "/**/*", recursive=True):
        if os.path.isfile(f) and not f.endswith(".zip"): z.write(f, os.path.relpath(f, OUT2))
print("zip:", zp, os.path.getsize(zp), "bytes,", len(zipfile.ZipFile(zp).namelist()), "files;  minutes used:", round((time.time() - T0) / 60, 1))
try:
    from google.colab import files; files.download(zp)
except Exception: print("Kaggle/other: download", zp, "from the Output tab (Save Version > Save & Run All) or the Files panel")'''
def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(True)}
NB = [("r2_nb1_aug_3epochs", "Notebook 1 of 4: 3-epoch training of the +aug model (about 25 min on a T4)", INSTALL, "!python {REPO}/src/round2.py --out {OUT2} --stages epochs2 --ep2 aug"),
      ("r2_nb2_poe_nli_3epochs", "Notebook 2 of 4: 3-epoch training of PoE and the NLI-initialised full model (about 30 min)", INSTALL, "!python {REPO}/src/round2.py --out {OUT2} --stages epochs2 --ep2 poe_nli"),
      ("r2_nb3_llm_7b", "Notebook 3 of 4: zero-shot Qwen2.5-7B-Instruct judge, 4-bit (about 35-40 min)", INSTALL_Q, "!python {REPO}/src/round2.py --out {OUT2} --stages llm --llm Qwen/Qwen2.5-7B-Instruct --llm_4bit"),
      ("r2_nb4_deberta_large", "Notebook 4 of 4: DeBERTa-v3-large, response-only and full, 2 epochs, seed 1 (about 45 min)", INSTALL, "!python {REPO}/src/round2.py --out {OUT2} --stages large --seeds 1"),
      ("r2_nb5_large_full_ckpt", "Notebook 5 (optional): DeBERTa-v3-large FULL model only, with gradient checkpointing, 2 epochs, seed 1 (about 50 min)", INSTALL, "!python {REPO}/src/round2.py --out {OUT2} --stages large --seeds 1 --large_conds full --ckpt"),
      ("r2_nb6_rct_main", "Notebook 6: RCT (new method) 3 epochs, 2 seeds (about 25 min)", INSTALL, "!python {REPO}/src/round2.py --out {OUT2} --stages rct"),
      ("r2_nb8_rctq_main", "Notebook 8: RCT-Q (expert fitted on the augmented distribution) 3 epochs, 2 seeds (about 25 min)", INSTALL, "!python {REPO}/src/round2.py --out {OUT2} --stages rctq"),
      ("r2_nb7_rct_transfer", "Notebook 7: HaluBench transfer of response-only, full, PoE and RCT, 3 epochs, seed 1 (about 25-30 min)", INSTALL, "!python {REPO}/src/round2.py --out {OUT2} --stages rct_transfer")]
HOW = "\nColab: GPU = T4, upload `halu-shortcuts-final.zip` in the Files panel, run all cells. Kaggle: Settings > Accelerator = GPU T4, Internet = On, add the repo zip as a Dataset (Add input), run all cells.\nWhen done the last cell prepares `{name}.zip`; upload that file to the chat. Roman Urdu: har notebook alag account par chal sakta hai; sab cells upar se neeche chalayen.\n"
for name, title, inst, run in NB:
    tk = "Qwen/Qwen2.5-7B-Instruct" if "llm" in name else ("microsoft/deberta-v3-large" if "large" in name else "microsoft/deberta-v3-small")
    cells = [md("# " + title + HOW.format(name=name)), code(SETUP), code(inst), code(PRE.replace("TOKENIZER_NAME", repr(tk))), code("# RUN (about the time given in the title)\n" + run), code(PKG.replace("RESULT_NAME", name))]
    json.dump({"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}, open(os.path.join(OUT, name + ".ipynb"), "w"), indent=1)
allrun = "\n".join([INSTALL_Q])
runs = "\n".join(n[3] for n in NB[:2]) + "\n!python {REPO}/src/round2.py --out {OUT2} --stages llm --llm Qwen/Qwen2.5-7B-Instruct --llm_4bit\n!python {REPO}/src/round2.py --out {OUT2} --stages large --seeds 1"
cells = [md("# Kaggle all-in-one (all four parts in one run, about 2.3 hours, runs in the background)\nKaggle: Settings > Accelerator = GPU T4, Internet = On, add the repo zip as a Dataset. Then **Save Version > Save & Run All (Commit)**; you can close the tab. When it finishes, open the notebook's **Output** tab and download `r2_all_kaggle.zip`, then upload it to the chat.\n"), code(SETUP), code(allrun), code(PRE.replace("TOKENIZER_NAME", repr("microsoft/deberta-v3-large"))), code("# RUN everything (resumable inside one session)\n" + runs), code(PKG.replace("RESULT_NAME", "r2_all_kaggle"))]
json.dump({"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}, open(os.path.join(OUT, "r2_all_in_one_kaggle.ipynb"), "w"), indent=1)
print("written", [n[0] for n in NB] + ["r2_all_in_one_kaggle"])
