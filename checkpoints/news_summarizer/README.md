# News summarizer — LoRA adapter (Qwen3-0.6B)

A small **LoRA adapter** that turns a day's financial-news articles into a structured
`news_features` summary (English summary + sentiment / event_type / expected_impact / importance).
It is the student model of this project's distillation: trained to imitate a Qwen3-Next-80B
teacher, so it runs that job cheaply on a small GPU.

The repo ships the small config + this card; the **weights download from the release**.

## What's here

| File | Where | What |
|---|---|---|
| `adapter_model.safetensors` | **[⬇ release download](https://github.com/wjean96/mla-trading-agent/releases/download/news-summarizer-v1/adapter_model.safetensors)** | the trained LoRA weights (~40 MB) — put it in this folder |
| `adapter_config.json` | in the repo | the PEFT/LoRA config (base model id + which layers) |

## LoRA configuration

| | |
|---|---|
| Base model | `Qwen/Qwen3-0.6B` |
| PEFT type | LoRA, `task_type=CAUSAL_LM` |
| Rank `r` / `alpha` / dropout | 16 / 32 / 0.05 |
| **Target layers** | `q_proj, k_proj, v_proj, o_proj` (attention) + `gate_proj, up_proj, down_proj` (MLP) — i.e. **all linear projections in every transformer block** |

Only these adapter matrices were trained; the base weights are frozen. That is why the shipped
file is tiny (40 MB) versus the ~1.2 GB base.

## Training (for reference)

- Data: 17,470 (articles → summary) pairs distilled from the 80B teacher (company + macro news).
- 3 epochs, bf16, effective batch 16. Final **eval_loss 1.005**, token accuracy **0.73**.

## How to use

```bash
# 1) get the base model once (the adapter loads on top of it)
git lfs install
git clone --depth 1 https://huggingface.co/Qwen/Qwen3-0.6B models/base/Qwen3-0.6B
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "models/base/Qwen3-0.6B"            # or "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).to("cuda")
model = PeftModel.from_pretrained(model, "checkpoints/news_summarizer").eval()
```

Or use the repo helper: `python -m mla.infer --role news_summarizer` (see
[src/mla/infer.py](../../src/mla/infer.py)).

## Input / output

- **Input**: the day's articles as `{"articles": [{"title": ..., "summary": ...}, ...]}`, with
  the summarizer system prompt (see `mla.labeling.news_summary.COMPANY_SYSTEM` / `MACRO_SYSTEM`).
- **Output** (JSON): `daily_news_summary`, `sentiment`, `event_type`, `expected_impact`,
  `importance`.
