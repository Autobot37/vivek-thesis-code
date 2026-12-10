"""Modal pipeline: generate synthetic data -> LoRA fine-tune -> evaluate -> serve.

  modal run modal_app.py::generate_data     # ~10 min on an L4
  modal run modal_app.py::train_lora        # ~5 min on an L4
  modal run modal_app.py::evaluate          # base+long prompt vs base vs tuned
  modal deploy modal_app.py                 # serves the tuned model (OpenAI-compatible)
"""
import json
import os
import subprocess

import modal

from common import (BASE_MODEL, SERVED_NAME, SHORT_SYSTEM, TEACHER_SYSTEM, TRAIN_BASE,
                    check_answer, make_seed, passes, prompt_request)

app = modal.App("study-assistant")
vol = modal.Volume.from_name("study-assistant-vol", create_if_missing=True)
VOL = "/vol"
ENV = {"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false"}

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "huggingface_hub")
    .env({**ENV, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("common")
)
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.56.2", "peft==0.17.1", "accelerate==1.10.1", "bitsandbytes", "datasets", "sentencepiece")
    .env(ENV)
    .add_local_python_source("common")
)
GPUS = ["A100-40GB", "A100-80GB", "H100"]  # fast GPUs, fallback order
NO_THINK = {"enable_thinking": False}


# ---------------------------------------------------------------- 1. data
@app.function(image=vllm_image, gpu=GPUS, volumes={VOL: vol}, timeout=3600)
def generate(n: int = 100):
    import random
    from vllm import LLM, SamplingParams

    rng = random.Random(7)
    seeds = [make_seed(rng) for _ in range(int(n * 1.4))]
    llm = LLM(BASE_MODEL, max_model_len=4096, gpu_memory_utilization=0.9)

    # step 1: the model writes realistic student messages
    outs = llm.chat(
        [[{"role": "user", "content": prompt_request(s)}] for s in seeds],
        SamplingParams(temperature=1.0, top_p=0.95, max_tokens=200),
        chat_template_kwargs=NO_THINK,
    )
    seen, rows = set(), []
    for s, o in zip(seeds, outs):
        msg = o.outputs[0].text.strip().strip('"').strip()
        if len(msg) < 8 or msg.lower() in seen:
            continue
        seen.add(msg.lower())
        rows.append({**s, "user": msg})

    # step 2: teacher pass = same model + long system prompt
    outs = llm.chat(
        [[{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": r["user"]}] for r in rows],
        SamplingParams(temperature=0.6, top_p=0.9, max_tokens=900),
        chat_template_kwargs=NO_THINK,
    )
    kept, dropped = [], 0
    for r, o in zip(rows, outs):
        text = o.outputs[0].text.strip()
        if o.outputs[0].finish_reason == "length" or not passes(r["task"], text):
            dropped += 1
            continue
        kept.append({"task": r["task"], "user": r["user"], "assistant": text})
    kept = kept[:n]
    cut = max(1, int(len(kept) * 0.1))
    train, held = kept[cut:], kept[:cut]

    for name, data in (("train", train), ("eval", held)):
        with open(f"{VOL}/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(d) + "\n" for d in data)
    vol.commit()
    stats = {"generated": len(rows), "dropped_by_filter": dropped, "train": len(train), "eval": len(held)}
    print(stats)
    return stats


@app.local_entrypoint()
def generate_data(n: int = 100):
    print(generate.remote(n))


# ---------------------------------------------------------------- 2. train
@app.function(image=train_image, gpu=GPUS, volumes={VOL: vol}, timeout=3600)
def train():
    import time
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb,
                                                 device_map={"": 0}, torch_dtype=torch.bfloat16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    trainable, total = model.get_nb_trainable_parameters()

    def encode(ex):
        msgs = [{"role": "system", "content": SHORT_SYSTEM}, {"role": "user", "content": ex["user"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(ex["assistant"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[:1536]
        labels = ([-100] * len(p_ids) + a_ids)[:1536]  # loss on assistant tokens only
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

    raw = load_dataset("json", data_files=f"{VOL}/train.jsonl", split="train")
    ds = raw.map(encode, remove_columns=raw.column_names)
    trainer = Trainer(
        model=model, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
        args=TrainingArguments(
            output_dir=f"{VOL}/ckpt", per_device_train_batch_size=4, gradient_accumulation_steps=2,
            num_train_epochs=3, learning_rate=2e-4, lr_scheduler_type="linear", warmup_steps=3,
            optim="paged_adamw_8bit", weight_decay=0.01, logging_steps=2, seed=3407,
            bf16=True, report_to="none", save_strategy="no", remove_unused_columns=False),
    )
    t0 = time.time()
    result = trainer.train()
    secs = time.time() - t0
    history = [h for h in trainer.state.log_history if "loss" in h]

    model.save_pretrained(f"{VOL}/lora")  # the adapter itself (small)
    del trainer, model
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
    merged = PeftModel.from_pretrained(base, f"{VOL}/lora").merge_and_unload()
    merged.save_pretrained(f"{VOL}/merged", safe_serialization=True)
    tok.save_pretrained(f"{VOL}/merged")

    log = {
        "base_model": BASE_MODEL, "examples": len(ds), "epochs": 3, "lora_r": 8, "lora_alpha": 16,
        "lr": 2e-4, "effective_batch": 8, "train_seconds": round(secs, 1),
        "final_train_loss": result.training_loss, "trainable_params": trainable, "total_params": total,
        "loss_history": history,
    }
    with open(f"{VOL}/train_log.json", "w") as f:
        json.dump(log, f, indent=2)
    vol.commit()
    print({k: v for k, v in log.items() if k != "loss_history"})
    return log


@app.local_entrypoint()
def train_lora():
    log = train.remote()
    with open("train_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print("saved train_log.json (real loss history for the thesis)")


# ---------------------------------------------------------------- 3. evaluate
@app.function(image=vllm_image, gpu=GPUS, volumes={VOL: vol}, timeout=3600)
def run_model(model_path: str, system: str, prompts: list[str]) -> list[str]:
    from vllm import LLM, SamplingParams
    vol.reload()
    llm = LLM(model_path, max_model_len=4096, gpu_memory_utilization=0.9)
    outs = llm.chat(
        [[{"role": "system", "content": system}, {"role": "user", "content": p}] for p in prompts],
        SamplingParams(temperature=0.0, max_tokens=900),
        chat_template_kwargs=NO_THINK,
    )
    return [o.outputs[0].text.strip() for o in outs]


@app.function(image=vllm_image, volumes={VOL: vol})
def load_eval() -> list[dict]:
    vol.reload()
    return [json.loads(l) for l in open(f"{VOL}/eval.jsonl")]


@app.local_entrypoint()
def evaluate():
    rows = load_eval.remote()
    prompts = [r["user"] for r in rows]
    systems = {
        "base + short prompt": (BASE_MODEL, SHORT_SYSTEM),
        "base + long prompt": (BASE_MODEL, TEACHER_SYSTEM),
        "tuned + short prompt": (f"{VOL}/merged", SHORT_SYSTEM),
    }
    results, report = {}, {}
    for name, (path, system) in systems.items():
        outs = run_model.remote(path, system, prompts)
        checks = [check_answer(r["task"], o) for r, o in zip(rows, outs)]
        ok = sum(all(c.values()) for c in checks)
        words = sum(len(o.split()) for o in outs) / len(outs)
        per = {}
        for c in checks:
            for k, v in c.items():
                per.setdefault(k, []).append(v)
        report[name] = {
            "rules_passed_pct": round(100 * ok / len(rows), 1), "avg_words": round(words),
            "checks_pct": {k: round(100 * sum(v) / len(v), 1) for k, v in per.items()},
        }
        results[name] = [{"task": r["task"], "user": r["user"], "output": o} for r, o in zip(rows, outs)]
    print(json.dumps(report, indent=2))
    full = {"summary": report, "outputs": results, "n_eval": len(rows)}
    with open("eval_report.json", "w") as f:
        json.dump(full, f, indent=2)
    save_report.remote(full)
    print("saved eval_report.json (locally and to the volume for the website)")


@app.function(image=vllm_image, volumes={VOL: vol})
def save_report(obj: dict):
    with open(f"{VOL}/eval_report.json", "w") as f:
        json.dump(obj, f)
    vol.commit()


# ---------------------------------------------------------------- 4. serve
MODEL_PATH = os.environ.get("MODEL_PATH", f"{VOL}/merged")  # set MODEL_PATH=Qwen/Qwen3-8B to serve the base


@app.function(image=vllm_image, gpu=GPUS, volumes={VOL: vol}, scaledown_window=300, timeout=3600)
@modal.concurrent(max_inputs=16)
@modal.web_server(8000, startup_timeout=900)
def serve():
    subprocess.Popen([
        "vllm", "serve", MODEL_PATH, "--served-model-name", SERVED_NAME,
        "--max-model-len", "4096", "--gpu-memory-utilization", "0.9",
        "--host", "0.0.0.0", "--port", "8000",
    ])


# ---------------------------------------------------------------- 5. website (dashboard + chat)
from pathlib import Path  # noqa: E402

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi", "httpx")
    .env(ENV)
    .add_local_python_source("common")
    .add_local_file(str(Path(__file__).parent / "dashboard.html"), "/app/dashboard.html")
)


@app.function(image=web_image, volumes={VOL: vol}, scaledown_window=300)
@modal.asgi_app()
def web():
    from collections import Counter
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse

    api = FastAPI()

    def read_json(name):
        p = f"{VOL}/{name}"
        return json.load(open(p)) if os.path.exists(p) else None

    def read_jsonl(name):
        p = f"{VOL}/{name}"
        return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

    def llm_url():
        return os.environ.get("SERVE_URL") or serve.get_web_url()

    @api.get("/", response_class=HTMLResponse)
    def index():
        return open("/app/dashboard.html").read()

    @api.get("/api/results")
    def results():
        vol.reload()
        train, held = read_jsonl("train.jsonl"), read_jsonl("eval.jsonl")
        words = [len(r["assistant"].split()) for r in train] or [0]
        return {
            "model": {
                "base": BASE_MODEL, "train_base": TRAIN_BASE, "short_prompt": SHORT_SYSTEM,
                "teacher_prompt": TEACHER_SYSTEM,
                "lora": {"r": 8, "alpha": 16, "dropout": 0, "targets": "q,k,v,o,gate,up,down",
                         "quant": "4-bit (QLoRA)", "lr": 2e-4, "epochs": 3, "effective_batch": 8},
            },
            "dataset": {
                "train": len(train), "eval": len(held),
                "tasks": dict(Counter(r["task"] for r in train)),
                "avg_words": round(sum(words) / len(words)),
                "samples": train[:8],
            },
            "train_log": read_json("train_log.json"),
            "eval": read_json("eval_report.json"),
        }

    @api.get("/api/warm")
    async def warm():
        try:
            async with httpx.AsyncClient(timeout=4) as c:
                r = await c.get(llm_url() + "/health")
            return {"ready": r.status_code == 200}
        except Exception:
            return {"ready": False}  # request still wakes the GPU container

    @api.post("/api/chat")
    async def chat(req: Request):
        body = await req.json()
        msgs = [{"role": m["role"], "content": str(m["content"])[:1500]}
                for m in body.get("messages", [])[-12:] if m.get("role") in ("user", "assistant")]
        if not msgs:
            return JSONResponse({"error": "no messages"}, status_code=400)
        payload = {
            "model": SERVED_NAME, "temperature": 0.6, "max_tokens": 800,
            "chat_template_kwargs": NO_THINK,
            "messages": [{"role": "system", "content": SHORT_SYSTEM}] + msgs,
        }
        try:
            async with httpx.AsyncClient(timeout=600) as c:
                r = await c.post(llm_url() + "/v1/chat/completions", json=payload)
            return JSONResponse(r.json(), status_code=r.status_code)
        except Exception as e:
            return JSONResponse({"error": f"model unavailable: {e}"}, status_code=503)

    return api
