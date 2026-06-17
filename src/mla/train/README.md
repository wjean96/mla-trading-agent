# Stage 7 — Training the student models (LoRA SFT)

This is where the agent actually **learns**. If you have never trained a model before, read
this top to bottom — every term is explained as it comes up.

## The big idea: one teacher, two students (knowledge distillation)

We use a large, expensive **teacher** LLM (an 80B model) to create training data, then train
**small, cheap student** models to imitate it. After training you throw the teacher away and run
only the small students.

There are **two students**, each doing one job:

| Student | Base model | Job |
|---|---|---|
| **[A] news summarizer** | **Qwen3-0.6B** | read a day's news articles → write a structured summary |
| **[B] trading agent** | **Qwen3-1.7B** (or a larger base, e.g. `Qwen3-4B`) | read (summary + indicators + position) → output `action`, `reason`, `confidence`, `risk_control` |

The **same teacher (80B)** produces the labels for both: it writes the news summaries (which
train [A]) and the trading reasons (which train [B]). The trading agent is the bigger model
because its job is harder; summarization is easy, so [A] can be tiny.

> The whole economic argument: **pay the big teacher once** to label the data, then run the
> **two small students forever** for free.

## What "training" means here

Each student is shown thousands of input→output examples and its weights are nudged until its
output matches the teacher's. We do **not** retrain the whole model — that would be slow and need
a big GPU. Instead we use **LoRA** (Low-Rank Adaptation):

- the base model's weights are **frozen** (never change);
- we insert tiny **adapter** matrices and train only those (a few million numbers instead of
  hundreds of millions). It is fast, uses little memory, and the result is a small adapter file
  loaded on top of the base.

We train in **bf16** (a compact 16-bit number format) so the model fits in memory, and only the
model's *answer* is scored — the *question* (prompt) is masked, so it is graded on what it should
generate, not on repeating the input.

## Data each student expects (under `<data_dir>/sft/`)

One JSON object per line (`{instruction, input, output}`):

- trading agent → `sft_train.jsonl` / `sft_val.jsonl`
  (`input` = features + news summary + position, `output` = action/reason/confidence/risk_control)
- news summarizer → `sft_news_train.jsonl` / `sft_news_val.jsonl`
  (`input` = the day's articles, `output` = the structured summary)

`train` is what the model learns from; `val` (validation) is a held-out slice used only to check
it is not just memorizing. These files come from the earlier labeling stages.

## How to run

```bash
# 1) one-time: clone the two small base models INTO the repo (so a fresh checkout is
#    self-contained). Needs git-lfs (the model weights are large LFS files).
git lfs install
git clone --depth 1 https://huggingface.co/Qwen/Qwen3-0.6B models/base/Qwen3-0.6B
git clone --depth 1 https://huggingface.co/Qwen/Qwen3-1.7B models/base/Qwen3-1.7B

# 2) train each student (--role picks which one; hyper-params come from configs/default.yaml)
python -m mla.train.sft --role news_summarizer     # student [A], Qwen3-0.6B
python -m mla.train.sft --role trading_agent       # student [B], Qwen3-1.7B  (default)

# quick smoke test first (a few steps, just to confirm it runs):
python -m mla.train.sft --role trading_agent --max-steps 50
```

`models/` is git-ignored, so the cloned weights are never committed back. `base_model` in the
config points at `models/base/<name>`; if that local path is missing, training falls back to the
Hugging Face id automatically. A progress bar shows the loss going down. On a modern GPU each
student trains in minutes; the result is a **LoRA adapter** saved to
`models/<base>-mla-<role>-lora/`.

## Settings you can change (`configs/default.yaml`)

Each student has its own section — `news_summarizer` and `trading_agent`:

| Key | Plain-English meaning |
|---|---|
| `base_model` | which base model to fine-tune (`Qwen3-0.6B` / `Qwen3-1.7B`) |
| `epochs` | how many times to pass over the data (more = learns more, but can overfit) |
| `batch_size` / `grad_accum` | examples per step / steps to accumulate (memory vs. stability) |
| `lr` | learning rate — how big each update step is |
| `lora_r` / `lora_alpha` | size/strength of the LoRA adapters |
| `max_length` | longest input (in tokens) the model reads per example |
| `train_file` / `val_file` | which SFT files under `<data_dir>/sft/` to use |

## Which layers LoRA adapts

`target_modules: all-linear` puts a LoRA adapter on **every linear projection in every
transformer block** — attention `q_proj, k_proj, v_proj, o_proj` and MLP `gate_proj, up_proj,
down_proj`. Only these small adapter matrices are trained (base frozen), which is why a shipped
adapter is ~40 MB versus the ~1.2 GB base. The exact list is recorded in each adapter's
`adapter_config.json`.

## Shipped adapters (`checkpoints/`)

Trained adapters are committed under `checkpoints/<role>/` so a fresh clone of the repo is ready
to run — you only download the base model. See
[`checkpoints/news_summarizer/`](../../../checkpoints/news_summarizer/) for the model card.

## Using a trained student

The output is an **adapter**, not a full model — load it on top of its base. Easiest is the repo
helper, which uses the same prompt format as training:

```bash
python -m mla.infer --role news_summarizer     # loads checkpoints/ adapter + demos a sample
python -m mla.infer --role trading_agent
```

Or load it directly:

```python
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("models/base/Qwen3-0.6B", dtype=torch.bfloat16).to("cuda")
model = PeftModel.from_pretrained(base, "checkpoints/news_summarizer").eval()
```

At run time the two students chain: the **0.6B summarizer** condenses the news, then the
**1.7B trading agent** reads that summary (plus indicators and position) and makes the call. The
trading agent then drives evaluation and the closed-loop backtest (stage 8).
