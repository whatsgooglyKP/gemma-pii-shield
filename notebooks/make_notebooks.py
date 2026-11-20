"""Generates the Kaggle notebooks (baseline and fine-tune) as .ipynb files + kernel-metadata.json."""
import json, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = '''import os, glob, shutil, subprocess, sys, json, time
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True, capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.20.2", "accelerate", "huggingface_hub"], check=True)
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus", torch.cuda.device_count())
cands = glob.glob("/kaggle/input/**/pii_format.py", recursive=True)
assert cands, "dataset gemma-pii-shield-src not attached"
SRC_IN = os.path.dirname(cands[0]); print("source dataset at", SRC_IN)
os.makedirs("/kaggle/working/src", exist_ok=True)
for f in glob.glob(SRC_IN + "/*"):
    shutil.copy(f, "/kaggle/working/src/")
print(os.listdir("/kaggle/working/src"))
'''

BASELINE_RUN = '''N = int(os.environ.get("PII_N", "{N}"))        # 0 = all 500 docs of the fixed test subset
MODEL = "google/gemma-4-E2B-it"                 # ungated, Apache-2.0 (checked 11/19/2026)
os.environ["HF_HOME"] = "/kaggle/temp/hf"
from huggingface_hub import snapshot_download
t0 = time.time(); p = snapshot_download(MODEL); print("model files at", p, f"{{time.time()-t0:.0f}}s")

ngpu = max(1, torch.cuda.device_count())
os.makedirs("/kaggle/working/out", exist_ok=True)
procs = []
for s in range(ngpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
    cmd = [sys.executable, "/kaggle/working/src/run_inference.py", "--model", MODEL,
           "--data", "/kaggle/working/src/test_500.jsonl", "--out", f"/kaggle/working/out/shard{{s}}.jsonl",
           "--shard", str(s), "--nshards", str(ngpu), "--batch", "8", "--max-new-tokens", "900"]
    if N: cmd += ["--n", str(N)]
    procs.append(subprocess.Popen(cmd, env=env, stdout=open(f"/kaggle/working/out/log{{s}}.txt", "w"), stderr=subprocess.STDOUT))
t0 = time.time()
while any(pr.poll() is None for pr in procs):
    time.sleep(60)
    print(f"{{time.time()-t0:.0f}}s", [subprocess.run(f"tail -n 1 /kaggle/working/out/log{{s}}.txt", shell=True, capture_output=True, text=True).stdout.strip()[-120:] for s in range(ngpu)], flush=True)
print("exit codes", [pr.returncode for pr in procs], f"{{time.time()-t0:.0f}}s total")
for s in range(ngpu):
    print(open(f"/kaggle/working/out/log{{s}}.txt").read()[-1500:])
'''

SCORE = '''r = subprocess.run([sys.executable, "/kaggle/working/src/score.py", "--pred", "/kaggle/working/out/shard*.jsonl",
                    "--out", "/kaggle/working/results", "--title", "Zero-shot baseline: google/gemma-4-E2B-it (n=%s)" % (N or 500)],
                   capture_output=True, text=True, cwd="/kaggle/working/src")
print(r.stdout[-6000:], r.stderr[-2000:])
'''

def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_code_cell(c) if not c.startswith("#MD") else nbf.v4.new_markdown_cell(c[3:]) for c in cells]
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return n

def write(name, title, cells, gpu=True, sources=("kevinpolymath/gemma-pii-shield-src",)):
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True)
    nbf.write(nb(cells), os.path.join(d, f"{name}.ipynb"))
    meta = {"id": f"kevinpolymath/{name}", "title": title, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true" if gpu else "false",
            "enable_tpu": "false", "enable_internet": "true", "dataset_sources": list(sources),
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)

def make_round2(ntrain, neval, epochs):
    sys.path.insert(0, HERE)
    import round2_cells as R
    cfg = R.CONFIG.replace("@NTRAIN@", str(ntrain)).replace("@NEVAL@", str(neval)).replace("@EPOCHS@", str(epochs))
    script = "import os, sys, json, time\nsys.path.insert(0, '/kaggle/working/src')\n" + cfg + R.TRAIN
    run_train = R.RUN_TRAIN % script
    write("gemma-pii-shield-round2", "gemma pii shield round2",
          ["#MD# Gemma PII Shield round two\nResumes the round-one QLoRA adapter on a larger rare-label-weighted set (7,000 unique en/es docs, 2 epochs), evaluated on the same fixed 500 test docs with retry+repair. Private.",
           R.INSTALL, cfg, run_train, R.EVAL],
          sources=("kevinpolymath/gemma-pii-shield-src", "kevinpolymath/gemma-pii-shield-r1-adapter"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "r2":
        make_round2(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])); sys.exit(0)
    sys.path.insert(0, HERE)
    from finetune_cells import INSTALL, CONFIG, TRAIN, EVAL
    CFG = CONFIG.replace("@NTRAIN@", sys.argv[2]).replace("@NEVAL@", sys.argv[3])
    SCRIPT = "import os, sys, json, time\nsys.path.insert(0, '/kaggle/working/src')\n" + CFG + TRAIN
    RUN_TRAIN = ("# Training runs in its own process so ALL GPU memory is released before the evaluation shards start.\n"
                 "open('/kaggle/working/src/train_qlora.py', 'w').write(%r)\n"
                 "p = subprocess.Popen([sys.executable, '-u', '/kaggle/working/src/train_qlora.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                 "for line in p.stdout: print(line, end='')\n"
                 "assert p.wait() == 0, 'training failed'\n" % SCRIPT)
    write("gemma-pii-shield-finetune", "gemma pii shield finetune",
          ["#MD# Gemma PII Shield: QLoRA fine-tune of google/gemma-4-E2B-it\nPrivate. Trains on 3,000 seeded docs (en/es) of gretelai/synthetic_pii_finance_multilingual (Apache-2.0), then scores the SAME 500-doc test subset as the baseline. Expected total about 2.5 to 4 h on Kaggle T4 (estimate, not yet measured).",
           INSTALL, CFG, RUN_TRAIN, EVAL])
    if len(sys.argv) < 4: sys.exit("usage: make_notebooks.py 0 NTRAIN NEVAL")
    N = sys.argv[1] if len(sys.argv) > 1 else "16"
    write("gemma-pii-shield-zero-shot-baseline", "Gemma PII Shield zero-shot baseline",
          ["#MD# Gemma PII Shield: zero-shot baseline\\nBase `google/gemma-4-E2B-it` (no fine-tune) on a fixed seeded test subset of `gretelai/synthetic_pii_finance_multilingual` (Apache-2.0). Private notebook.",
           SETUP, BASELINE_RUN.format(N=N), SCORE])
