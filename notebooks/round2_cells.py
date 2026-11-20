"""Round-two Kaggle notebook cells: resume from the round-one adapter, bigger rare-label-weighted data, 2 epochs."""

INSTALL = '''import os, glob, shutil, subprocess, sys, json, time
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True, capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # Kaggle ships torchao 0.10, which peft refuses
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.20.2", "accelerate", "peft", "bitsandbytes", "huggingface_hub"], check=True)
import torch, transformers, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
cands = glob.glob("/kaggle/input/**/pii_format.py", recursive=True); assert cands, "attach gemma-pii-shield-src"
SRC_IN = os.path.dirname(cands[0]); os.makedirs("/kaggle/working/src", exist_ok=True)
for f in glob.glob(SRC_IN + "/*"): shutil.copy(f, "/kaggle/working/src/")
ad = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True); assert ad, "attach gemma-pii-shield-r1-adapter"
R1_ADAPTER = os.path.dirname(ad[0]); print("round-one adapter at", R1_ADAPTER, os.listdir(R1_ADAPTER))
sys.path.insert(0, "/kaggle/working/src")
'''

CONFIG = '''# ---- Round two. Resume from the round-one adapter (already knows the format + labels); new docs, lower LR. ----
MODEL = "google/gemma-4-E2B-it"
N_TRAIN = @NTRAIN@          # 0 = all of train_r2.jsonl (8,021 samples per epoch = 7,000 unique docs + 1,021 oversampled)
N_EVAL = @NEVAL@            # 0 = all 500 test docs
EPOCHS = @EPOCHS@
WARMUP = 20 if N_TRAIN in (0,) or N_TRAIN >= 500 else 1
LR = 1e-4; MAX_LEN = 1536; BATCH = 1; GRAD_ACC = 16
MAX_TRAIN_SEC = 7 * 3600     # safety: stop training (and still evaluate) if training passes 7 h, to stay inside the GPU-hour budget
os.environ["HF_HOME"] = "/kaggle/temp/hf"; os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
'''

TRAIN = '''import random, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, TrainerCallback
from peft import PeftModel

R1_ADAPTER = os.environ["R1_ADAPTER"]
tok = AutoTokenizer.from_pretrained(MODEL)
recs = [json.loads(l) for l in open("/kaggle/working/src/train_r2.jsonl", encoding="utf-8")]
random.Random(42).shuffle(recs)
if N_TRAIN: recs = recs[:N_TRAIN]

def encode(r):
    p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ti = tok(r["target"] + "<turn|>\\n", add_special_tokens=False)["input_ids"]
    ids = pi + ti
    return {"input_ids": ids, "labels": [-100] * len(pi) + ti} if len(ids) <= MAX_LEN else None

data = [e for e in map(encode, recs) if e]
print(f"{len(data)}/{len(recs)} samples kept; mean len {sum(len(d['input_ids']) for d in data)/len(data):.0f} tokens", flush=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16,
                         llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head"])
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.float16, device_map={"": 0})
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = PeftModel.from_pretrained(model, R1_ADAPTER, is_trainable=True)   # resume from round one
model.print_trainable_parameters()
print("trainable dtypes", {str(p.dtype) for p in model.parameters() if p.requires_grad}, flush=True)

def collate(batch):
    m = max(len(b["input_ids"]) for b in batch); pad = tok.pad_token_id
    return {"input_ids": torch.tensor([b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [-100] * (m - len(b["labels"])) for b in batch])}

class TailLossTrainer(Trainer):
    """Batch size 1, target = contiguous tail: logits only for the tail (full 262k-vocab logits OOM a T4)."""
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels"); n = int((labels[0] != -100).sum()) + 1
        out = model(**inputs, logits_to_keep=n)
        logits = out.logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels[:, -(n - 1):].reshape(-1), ignore_index=-100)
        return (loss, out) if return_outputs else loss

T0 = time.time()
class TimeGuard(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if time.time() - T0 > MAX_TRAIN_SEC:
            print("TIME GUARD: stopping training at step", state.global_step, flush=True); control.should_training_stop = True

args = TrainingArguments(output_dir="/kaggle/working/ckpt", per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=GRAD_ACC, num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine",
    warmup_steps=WARMUP, weight_decay=0.01, fp16=False,   # no AMP/GradScaler (it left LoRA B at 0 in an earlier test)
    logging_steps=10, save_strategy="steps", save_steps=100, save_total_limit=2, report_to="none",
    gradient_checkpointing=True, remove_unused_columns=False, optim="paged_adamw_8bit")
tr = TailLossTrainer(model=model, args=args, train_dataset=data, data_collator=collate, callbacks=[TimeGuard()])
tr.train()
minutes = (time.time() - T0) / 60
print(f"train time {minutes:.1f} min", flush=True)
model.save_pretrained("/kaggle/working/adapter_r2"); tok.save_pretrained("/kaggle/working/adapter_r2")
json.dump({"model": MODEL, "resumed_from": "round-one adapter", "samples_per_epoch": len(data), "epochs": EPOCHS, "lr": LR,
           "steps": tr.state.global_step, "train_minutes": round(minutes, 1),
           "final_logged_loss": next((h["loss"] for h in reversed(tr.state.log_history) if "loss" in h), None)},
          open("/kaggle/working/adapter_r2/train_info.json", "w"))
'''

RUN_TRAIN = '''# Training runs in its own process so ALL GPU memory is released before the evaluation shards start.
open('/kaggle/working/src/train_r2.py', 'w').write(%r)
env = dict(os.environ, R1_ADAPTER=R1_ADAPTER)
p = subprocess.Popen([sys.executable, '-u', '/kaggle/working/src/train_r2.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
for line in p.stdout: print(line, end='')
assert p.wait() == 0, 'training failed'
'''

EVAL = '''# Evaluate on the SAME fixed 500 test docs (prompt v2, retry + repair pass on), 2 GPUs.
ngpu = max(1, len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines())); print("eval gpus", ngpu)
os.makedirs("/kaggle/working/out_r2", exist_ok=True); procs = []
for s in range(ngpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
    cmd = [sys.executable, "/kaggle/working/src/run_inference.py", "--model", MODEL, "--adapter", "/kaggle/working/adapter_r2",
           "--data", "/kaggle/working/src/test_500_offsets.jsonl", "--out", f"/kaggle/working/out_r2/shard{s}.jsonl",
           "--shard", str(s), "--nshards", str(ngpu), "--batch", "8", "--max-new-tokens", "900", "--prompt-version", "2"]
    if N_EVAL: cmd += ["--n", str(N_EVAL)]
    procs.append(subprocess.Popen(cmd, env=env, stdout=open(f"/kaggle/working/out_r2/log{s}.txt", "w"), stderr=subprocess.STDOUT))
for pr in procs: pr.wait()
print("exit codes", [pr.returncode for pr in procs])
r = subprocess.run([sys.executable, "/kaggle/working/src/score.py", "--pred", "/kaggle/working/out_r2/shard*.jsonl",
                    "--out", "/kaggle/working/results_r2", "--offsets", "/kaggle/working/src/test_500_offsets.jsonl",
                    "--title", "Round two (resumed QLoRA, 8k-sample rare-label-weighted set), n=%s" % (N_EVAL or 500)],
                   capture_output=True, text=True, cwd="/kaggle/working/src")
print(r.stdout[-5000:], r.stderr[-2000:])
shutil.rmtree("/kaggle/working/ckpt", ignore_errors=True)   # keep /kaggle/working small (20 GB cap)
'''
