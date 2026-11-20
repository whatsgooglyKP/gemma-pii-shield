"""Fine-tune notebook cells (QLoRA, Gemma 4 E2B-it). Imported by make_notebooks.py."""

INSTALL = '''import os, glob, shutil, subprocess, sys, json, time
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True, capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # Kaggle ships torchao 0.10, which peft refuses
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.20.2", "accelerate", "peft", "bitsandbytes", "huggingface_hub"], check=True)
import torch, transformers, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "gpus", torch.cuda.device_count())
cands = glob.glob("/kaggle/input/**/pii_format.py", recursive=True); assert cands, "attach gemma-pii-shield-src"
SRC_IN = os.path.dirname(cands[0]); os.makedirs("/kaggle/working/src", exist_ok=True)
for f in glob.glob(SRC_IN + "/*"): shutil.copy(f, "/kaggle/working/src/")
sys.path.insert(0, "/kaggle/working/src")
'''

CONFIG = '''# ---- Sized to fit ONE Kaggle session (T4 x2, 16 GB each; one GPU trains, the other is idle). ----
MODEL = "google/gemma-4-E2B-it"          # ungated, Apache-2.0
N_TRAIN = @NTRAIN@; N_EVAL = @NEVAL@   # of 4000 prepared (60% English / 40% Spanish)
EPOCHS = 1; WARMUP = 1 if N_TRAIN < 500 else 10   # integer warmup (a float ratio left LR at 0 in a 2-step test)
MAX_LEN = 1536            # prompt (~800 tok) + target (~150-300 tok); longer examples are dropped
LR = 2e-4; R = 16; ALPHA = 32; DROPOUT = 0.05
BATCH = 1; GRAD_ACC = 16  # effective batch 16 -> ~190 optimizer steps for 3000 docs
os.environ["HF_HOME"] = "/kaggle/temp/hf"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
'''

TRAIN = '''import random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

tok = AutoTokenizer.from_pretrained(MODEL)
recs = [json.loads(l) for l in open("/kaggle/working/src/train_4000.jsonl", encoding="utf-8")]
random.Random(42).shuffle(recs); recs = recs[:N_TRAIN]

def encode(r):
    p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ti = tok(r["target"] + "<turn|>\\n", add_special_tokens=False)["input_ids"]
    ids = pi + ti
    return {"input_ids": ids, "labels": [-100] * len(pi) + ti} if len(ids) <= MAX_LEN else None

data = [e for e in map(encode, recs) if e]
print(f"{len(data)}/{len(recs)} examples kept; mean len {sum(len(d['input_ids']) for d in data)/len(data):.0f} tokens")

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16,
                         llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head"])
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.float16, device_map={"": 0})
# NOT prepare_model_for_kbit_training: it casts the 8.75 GB per-layer embedding table to fp32 -> OOM on a 16 GB T4.
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
# LoRA on the language model's attention + MLP projections only (regex avoids the vision/audio towers).
cfg = LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=DROPOUT, task_type="CAUSAL_LM",
                 target_modules=r".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
model = get_peft_model(model, cfg); model.print_trainable_parameters()

def collate(batch):
    m = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    return {"input_ids": torch.tensor([b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [-100] * (m - len(b["labels"])) for b in batch])}

args = TrainingArguments(output_dir="/kaggle/working/ckpt", per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=GRAD_ACC, num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine",
    warmup_steps=WARMUP, weight_decay=0.01, fp16=False,  # no AMP/GradScaler: with it, early steps overflow-skipped and LoRA B stayed at 0 in a 4-step test
     logging_steps=10, save_strategy="steps", save_steps=60,
    save_total_limit=2, report_to="none", gradient_checkpointing=True, remove_unused_columns=False,
    optim="paged_adamw_8bit")
import torch.nn.functional as F

class TailLossTrainer(Trainer):
    """Batch size 1, target is the contiguous tail of the sequence: compute logits ONLY for the tail
    (logits_to_keep). Full-sequence logits (262k vocab x ~800 tokens, fp32) OOM a 16 GB T4."""
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        n = int((labels[0] != -100).sum()) + 1
        out = model(**inputs, logits_to_keep=n)
        logits = out.logits[:, :-1].float()
        tgt = labels[:, -(n - 1):]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        return (loss, out) if return_outputs else loss

tr = TailLossTrainer(model=model, args=args, train_dataset=data, data_collator=collate)
t0 = time.time(); tr.train(); print(f"train time {(time.time()-t0)/60:.1f} min")
model.save_pretrained("/kaggle/working/adapter"); tok.save_pretrained("/kaggle/working/adapter")
json.dump({"model": MODEL, "n_train": len(data), "epochs": EPOCHS, "lr": LR, "r": R, "alpha": ALPHA,
           "train_minutes": round((time.time()-t0)/60, 1)}, open("/kaggle/working/adapter/train_info.json", "w"))
del model, tr; torch.cuda.empty_cache()
'''

EVAL = '''# Evaluate the adapter on the SAME fixed 500-doc test subset as the baseline (2 GPUs, 2 shards).
ngpu = max(1, len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines())); print("eval gpus", ngpu)
os.makedirs("/kaggle/working/out_ft", exist_ok=True)
procs = []
for s in range(ngpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
    cmd = [sys.executable, "/kaggle/working/src/run_inference.py", "--model", MODEL, "--adapter", "/kaggle/working/adapter",
           "--data", "/kaggle/working/src/test_500.jsonl", "--out", f"/kaggle/working/out_ft/shard{s}.jsonl",
           "--shard", str(s), "--nshards", str(ngpu), "--batch", "8", "--max-new-tokens", "900"]
    if N_EVAL: cmd += ["--n", str(N_EVAL)]
    procs.append(subprocess.Popen(cmd, env=env, stdout=open(f"/kaggle/working/out_ft/log{s}.txt", "w"), stderr=subprocess.STDOUT))
for pr in procs: pr.wait()
print("exit codes", [pr.returncode for pr in procs])
r = subprocess.run([sys.executable, "/kaggle/working/src/score.py", "--pred", "/kaggle/working/out_ft/shard*.jsonl",
                    "--out", "/kaggle/working/results_ft", "--title", "Fine-tuned (QLoRA) gemma-4-E2B-it, n=%s" % (N_EVAL or 500)],
                   capture_output=True, text=True, cwd="/kaggle/working/src")
print(r.stdout[-6000:], r.stderr[-2000:])
shutil.rmtree("/kaggle/working/ckpt", ignore_errors=True)   # keep /kaggle/working small (20 GB cap)
'''
