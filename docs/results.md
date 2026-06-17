# Results

All numbers are regenerable: `mla.labeling.build_sft` (dataset) → `mla.train.sft` (training) →
`mla.eval.backtest` + `mla.viz.backtest_charts` (out-of-sample backtest + charts).

## Dataset

Pooled across a **9-ticker tech basket** (NVDA, AAPL, MSFT, GOOGL, AMZN, META, TSLA, AVGO, AMD),
2011–2026: **2,989** labeled decision points after the keep rule.

| action | count | share |
|---|---|---|
| Hold Cash | 990 | 33% |
| Hold Long | 980 | 33% |
| Open Long | 507 | 17% |
| Sell | 512 | 17% |

Hold : Trade ≈ **1.9 : 1** — Hold is intentionally the majority (most days you do nothing), which
also biases the agent toward *not* trading (a protective, but limiting, default).

## Student training (trading agent, Qwen3-1.7B + LoRA)

Trained on rows with `date <= 2024-12-31` (`eval.train_cutoff`) so 2025 is a true held-out future.

| epoch | eval_loss | token acc |
|---|---|---|
| 1 | 0.78 | 0.77 |
| 3 | 0.66 | 0.79 |

- Held-out val **action accuracy ≈ 77%** (4-class; random 25%), 100% valid JSON. The split is
  uneven by action: Hold ≈ 85%, **Open Long ≈ 70%, Sell ≈ 60%** — the *trade-timing* actions are
  the hard part (the imbalance + the intrinsic difficulty), not the Hold majority.
- A larger base (Qwen3-4B) lowered `eval_loss` (better text) but did **not** improve action
  accuracy — the ceiling is the rule-labels / data, not model size.

## Out-of-sample backtest (2025)

The trained agent is run **day-by-day** over 2025 (closed loop: it reads the same observable
input as in training, picks an action, and the long-only state machine updates the position).

| 2025 OOS | MLA agent | Buy & Hold | excess | max drawdown (agent / B&H) | trades / win |
|---|---|---|---|---|---|
| NVDA | +15.2% | +34.8% | −19.6% | **−28.5% / −36.9%** | 12 / 67% |
| AAPL | −7.4% | +11.5% | −18.9% | **−25.3% / −30.2%** | 7 / 57% |
| **mean** | **+3.9%** | **+23.2%** | **−19.3%** | | |

The agent **loses to buy-and-hold** — the honest result an in-sample-only test would have hidden —
but **cuts the drawdown** on both names.

![NVDA 2025 OOS equity, scenario bands](figures/backtest_2025_NVDA_equity.png)

The flat stretches are the agent in **cash**: through the Feb–May event-shock band it side-steps the
−30%+ drawdown, then under-participates in the summer/autumn uptrend.

### Where the P&L comes from (NVDA, by scenario, $)

| scenario | MLA agent | Buy & Hold |
|---|---|---|
| uptrend | +2,972 | **+6,080** |
| sideways | +42 | +222 |
| high_volatility | **−569** | **−1,353** |
| downtrend | −1,002 | −847 |
| **event_shock** | **+77** | **−617** |

![NVDA P&L by scenario](figures/backtest_2025_NVDA_by_scenario.png)

**The agent defends in shock / high-volatility (in `event_shock` it stays positive while B&H loses)
but under-captures the uptrend** — it gives up roughly half of the trend upside. That trade-off is
the whole story: lower drawdown, lower return.

## Takeaways

- Cross-domain transfer (VLA → finance) **works structurally**: the agent produces coherent,
  position-aware, explainable decisions, and a small distilled 1.7B reproduces the 80B teacher.
- It does **not** beat buy-and-hold OOS — but the failure is precisely diagnosed (too conservative
  in trends, defensive in panic) with a clear roadmap: a **regime filter**, **event memory**, and
  **RL fine-tuning** with a risk-adjusted reward.
