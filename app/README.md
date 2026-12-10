# Student Study Support Assistant

Qwen3-8B fine-tuned with QLoRA (LoRA r=8, merged), served with vLLM on a **Modal L4** GPU,
with a **Streamlit** chat frontend.

```
streamlit_app.py  ──HTTPS + Bearer key──▶  Modal: vLLM (OpenAI API) on L4
                                             /vol/merged  (bf16 weights → FP8 on load)
```

## Backend (Modal)

- `backend/modal_app.py` serves only: no training code.
- Weights: the merged fine-tuned model in the `study-assistant-vol` volume (`/vol/merged`).
- Quantization: vLLM `--quantization fp8`. L4 (Ada, sm_89) runs FP8 natively, so the weights
  take ~8.5 GB instead of ~16 GB and the rest of the 24 GB goes to KV cache. Quality stays close to bf16.
  Set `QUANT=none` at deploy time to serve bf16 instead.
- Auth: vLLM `--api-key` read from the Modal secret `study-assistant-key` (`VLLM_API_KEY`).
- Scales to zero after 5 min idle; a cold start takes a few minutes.

```bash
pip install modal
modal secret create study-assistant-key VLLM_API_KEY=sk-...   # once
modal deploy backend/modal_app.py
```

The endpoint is OpenAI-compatible:

```bash
curl $SERVE_URL/v1/chat/completions -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"study-assistant","messages":[{"role":"user","content":"Explain deadlocks"}],
       "chat_template_kwargs":{"enable_thinking":false}}'
```

## Frontend (Streamlit)

Locally:

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # fill API_KEY
streamlit run streamlit_app.py
```

Streamlit Community Cloud: create the app from this repo with main file `streamlit_app.py`,
then paste `API_KEY` (SERVE_URL is built in) into **App settings → Secrets**.
