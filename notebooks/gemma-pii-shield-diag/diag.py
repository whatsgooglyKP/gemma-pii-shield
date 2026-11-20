import os, glob, subprocess, sys, json, time
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.20.2", "accelerate", "peft", "bitsandbytes"], check=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"; os.environ["HF_HOME"] = "/kaggle/temp/hf"
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
src = os.path.dirname(glob.glob("/kaggle/input/**/pii_format.py", recursive=True)[0])
MODEL = "google/gemma-4-E2B-it"
tok = AutoTokenizer.from_pretrained(MODEL)
r = [json.loads(l) for l in open(src + "/train_4000.jsonl")][0]
p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
pi = tok(p, add_special_tokens=False)["input_ids"]; ti = tok(r["target"] + "<turn|>\n", add_special_tokens=False)["input_ids"]
ids = torch.tensor([pi + ti]).cuda(); labels = torch.tensor([[-100] * len(pi) + ti]).cuda()
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
                         llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head"])
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.float16, device_map={"": 0})
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
model = get_peft_model(model, cfg)
params = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
print("trainable tensors", len(params), "dtypes", {str(q.dtype) for _, q in params}, flush=True)
model.train()
n = len(ti) + 1
for step in range(3):
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=n)
    logits = out.logits[:, :-1].float()
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels[:, -(n - 1):].reshape(-1), ignore_index=-100)
    print("step", step, "loss", float(loss), "finite", bool(torch.isfinite(loss)), flush=True)
    loss.backward()
    gn = [float(q.grad.float().norm()) if q.grad is not None else None for _, q in params]
    print(" grads None:", sum(g is None for g in gn), "zero:", sum(g == 0 for g in gn if g is not None), "nonzero:", sum(bool(g) for g in gn if g is not None),
          "max", max(g for g in gn if g is not None), flush=True)
    for _, q in params:
        if q.grad is not None:
            q.data -= 1e-3 * q.grad.to(q.dtype)
            q.grad = None
