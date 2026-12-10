"""Serve the fine-tuned Study Assistant (Qwen3-8B + LoRA, merged) on a single L4.

The merged bf16 weights (~16 GB) already live in the `study-assistant-vol` volume
under /vol/merged. vLLM quantizes them to FP8 on load (L4 is Ada / sm_89, which has
native FP8), so the weights take ~8.5 GB and the rest of the 24 GB goes to KV cache.

Deploy:   modal deploy backend/modal_app.py
Endpoint: OpenAI-compatible, e.g. POST <url>/v1/chat/completions
Auth:     Bearer token from the Modal secret `study-assistant-key` (VLLM_API_KEY)
"""
import os
import subprocess

import modal

APP_NAME = "study-assistant"
SERVED_NAME = "study-assistant"
VOL = "/vol"
MODEL_PATH = os.environ.get("MODEL_PATH", f"{VOL}/merged")
QUANT = os.environ.get("QUANT", "fp8")  # "fp8" (recommended on L4) or "none" for bf16

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("study-assistant-vol")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub")
    # VLLM_CACHE_ROOT on the volume keeps torch.compile artifacts, so only the first
    # cold start pays the ~80 s graph compilation.
    .env({"HF_HOME": f"{VOL}/hf", "VLLM_CACHE_ROOT": f"{VOL}/vllm-cache",
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)


@app.function(
    image=image,
    gpu="L4",
    volumes={VOL: vol},
    secrets=[modal.Secret.from_name("study-assistant-key")],
    scaledown_window=300,
    timeout=3600,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(8000, startup_timeout=900)
def serve():
    cmd = [
        "vllm", "serve", MODEL_PATH,
        "--served-model-name", SERVED_NAME,
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", "16",
        "--host", "0.0.0.0", "--port", "8000",
    ]
    if QUANT != "none":
        cmd += ["--quantization", QUANT]
    if os.environ.get("VLLM_API_KEY"):
        cmd += ["--api-key", os.environ["VLLM_API_KEY"]]
    subprocess.Popen(cmd)
