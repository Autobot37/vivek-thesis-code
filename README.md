# Student Study Support Assistant: thesis code

B.Tech. project code for *Impact of IT Tools on Engineering Students' Academic Experience: A Survey Design and an AI Student Support Prototype* (Vivek Ranjan, supervised by Dr. Bhanuman Barman, NIT Patna).

The prototype is Qwen3-8B adapted with a rank-8 LoRA adapter through context distillation, served with vLLM on a Modal L4 GPU, with a Streamlit dashboard and chat front end.

## Layout

| Folder | What it contains |
|---|---|
| `pipeline/` | Full Modal pipeline used for the experiments: data generation, QLoRA training, evaluation (`modal_app.py`, `common.py`), the original HTML dashboard, results JSON and run logs |
| `app/backend/` | Serve-only Modal app: merged model on one NVIDIA L4 with FP8 weights through vLLM's OpenAI-compatible API |
| `app/` | Streamlit dashboard (overview, dataset, training, evaluation, chat, limitations) and the data/results it shows |
| `thesis/` | LaTeX source of the thesis in the NITP template, plus the compiled `main.pdf` |
| `slides/` | LaTeX Beamer presentation and compiled `main.pdf` |

## Reproduce

```bash
pip install modal
modal setup
# 1. Train and evaluate (writes to the Modal volume)
cd pipeline
modal run modal_app.py::generate_data
modal run modal_app.py::train_lora
modal run modal_app.py::evaluate
# 2. Serve the merged model on an L4 (needs a Modal secret "study-assistant-key" with VLLM_API_KEY)
cd ../app
modal deploy backend/modal_app.py
# 3. Run the dashboard
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # fill in SERVE_URL and API_KEY
streamlit run streamlit_app.py
```

## Build the documents

```bash
cd thesis && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd ../slides && xelatex main && xelatex main
```

## Results (10 held-out prompts)

| System | All rules pass | Avg words | Verify line |
|---|---|---|---|
| base model + short prompt | 0% | 496 | 0% |
| base model + long teacher prompt | 100% | 228 | 100% |
| fine-tuned model + short prompt | 80% | 306 | 90% |

Training: 90 pairs, 3 epochs, 56 s, 21.8 M trainable parameters out of 8.2 B.
