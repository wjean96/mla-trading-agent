# Trading agent — LoRA adapter (Qwen3-1.7B)

The **deployed** student: reads the observable input (stock + trend + macro + event + news
summary + position) and outputs `{action, reason, confidence, risk_control}`. Distilled from the
Qwen3-Next-80B teacher and trained on data **≤ 2024-12-31** (so 2025 is a true out-of-sample
window for the backtest).

The repo ships the small `adapter_config.json` + this card; the **weights download from the
release**.

## What's here

| File | Where | What |
|---|---|---|
| `adapter_model.safetensors` | **[⬇ release download](https://github.com/wjean96/mla-trading-agent/releases/download/trading-agent-v1/adapter_model.safetensors)** | the trained LoRA weights (~66 MB) — put it in this folder |
| `adapter_config.json` | in the repo | the PEFT/LoRA config (base model id + which layers) |

## LoRA configuration

| | |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` (a larger base such as `Qwen3-4B` also works) |
| Rank `r` / `alpha` / dropout | 16 / 32 / 0.05 |
| Target layers | `q,k,v,o_proj` + `gate,up,down_proj` (all linear projections, every block) |

## How to use

```bash
git lfs install
git clone --depth 1 https://huggingface.co/Qwen/Qwen3-1.7B models/base/Qwen3-1.7B
python -m mla.infer --role trading_agent          # loads this adapter + demos a sample
```

## Out-of-sample result (2025)

Loses to buy-and-hold but cuts drawdown — see [`docs/results.md`](../../docs/results.md). Mean over
NVDA + AAPL: agent **+3.9%** vs B&H **+23.2%**, with lower max drawdown on both. The agent defends in
panic/high-vol and under-captures trends.
