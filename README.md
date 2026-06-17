# MLA — Market-Language-Action Agent for Explainable Stock Trading

> Porting the **VLA (Vision-Language-Action)** paradigm from robotics/autonomous driving to finance.
> An LLM agent that takes market state + news + macro + position and outputs **a trading action together with its reason** — in natural language.

```
VLA (robotics):     Visual observation + Language instruction        → Action
MLA (this work):    Market indicators + News + Macro + Position state → Trading action + Reason
```

No images are used, so this is an **LLM (not VLM)** based agent. The focus is **explainability and cross-domain transfer**, not raw profitability.

> ### Scope & intent
> This project was built as a **course assignment**. Its goal is to **attach explainable reasoning to automated trading decisions** — i.e., to make an agent that says *why* it buys/sells/holds — and to demonstrate that the VLA "action + reason" structure transfers to a financial domain.
>
> **Improving real-world trading profitability is *not* the main objective.** Accordingly, the agent is *not* tuned to beat the market, and the honest out-of-sample result (it under-performs buy-and-hold) is treated as a finding to *diagnose and explain*, not a number to maximize. Please read the results in that light.

---

## TL;DR

- **Two student models you actually run**: a **news summarizer** (`Qwen3-0.6B` — turns each day's news into a structured summary) and a **trading agent** (`Qwen3-1.7B`, or a larger base such as `Qwen3-4B` — takes that summary + indicators + position and outputs the buy/sell/hold action + reason). Both are small and LoRA-fine-tuned.
- **Teacher–Student distillation**: one large LLM (Qwen3-Next-80B) is the **teacher** — it writes the news summaries and the trading *reason* labels for **both** students, then is discarded. Pay the big model once, run the two small ones forever.
- **Hybrid signal labeling**: technical trigger (observable) **AND** triple-barrier (future-confirmed) — future info is used *only* to select which points to label, **never as an input feature** (no look-ahead leakage).
- **Honest out-of-sample evaluation**: trained on ≤2024, back-tested on 2025. The agent under-performs buy-and-hold, and a **per-scenario breakdown shows exactly why** (whipsaw in chop/panic regimes).
- Universe: a **tech basket** (NVDA, AAPL, MSFT, GOOGL, AMZN, META, TSLA, AVGO, AMD), daily, long-only, 2011–2026; the backtest above reports NVDA & AAPL.

---

## Pipeline

```
[1] Data collection      market + macro (yfinance, FRED) + news/events (FNSPID, Finnhub, AlphaVantage, curated calendar)
        │
[2] Signal labeling      hybrid = technical trigger  AND  triple-barrier
        │
[3] Candidate building   zone dedup + position state machine + hard contradiction rules
        │
[4] Input assembly       6 observable blocks  (stock · trend · macro · event · news · position)
        │                    news block = per-day news_features (LLM summary of body text, cached; see labeling/README.md)
        │
[5] Teacher labeling     Qwen3-Next-80B: action fixed → reason / confidence / risk_control (English)
        │
[6] SFT dataset          instruction / input / output  (JSONL)
        │
[7] Student SFT          two students: news summarizer (Qwen3-0.6B) + trading agent (Qwen3-1.7B), LoRA  (see train/README.md)
        │
[8] Eval & backtest      action accuracy · ablation · confusion matrix · closed-loop backtest · scenario breakdown
```

See [`pipeline/README.md`](pipeline/README.md) for the exact run order.

---

## Key results — 2025 out-of-sample backtest

Trained on data **≤ 2024** (`eval.train_cutoff`), then back-tested **day-by-day** on the held-out
**2025** window. Regenerate with `python -m mla.eval.backtest` → `python -m mla.viz.backtest_charts`.

| 2025 OOS | MLA agent | Buy & Hold | excess | max drawdown (agent / B&H) | trades / win |
|---|---|---|---|---|---|
| NVDA | +15.2% | +34.8% | −19.6% | **−28.5% / −36.9%** | 12 / 67% |
| AAPL | −7.4% | +11.5% | −18.9% | **−25.3% / −30.2%** | 7 / 57% |
| **mean** | **+3.9%** | **+23.2%** | **−19.3%** | | |

The agent **loses to buy-and-hold** — the honest, scientifically meaningful result (the project is
not tuned for profit). But it **cuts the drawdown** on both names: it sits in cash through the
shock / high-volatility regimes and gives up upside in the trends.

![NVDA 2025 OOS equity, scenario bands](docs/figures/backtest_2025_NVDA_equity.png)

The flat blue stretches are the agent sitting in **cash**: through the Feb–May **event-shock** band
(purple) it side-steps the −30%+ drawdown, then under-participates in the summer/autumn **uptrend**
where buy-and-hold pulls ahead.

**Where the P&L comes from (NVDA, by scenario):** the agent *defends* in shock/high-vol but
*under-captures* trends — exactly the trade-off above (in `event_shock`, B&H **loses** while the
agent stays flat). The per-day `scenario` label that drives this is shipped in the dataset.

![NVDA P&L by scenario](docs/figures/backtest_2025_NVDA_by_scenario.png)

> Diagnosis → solution: the agent is too conservative in trends and acts late. A **regime filter**
> (trade trends, stay flat in chop/panic) and **RL fine-tuning** are the clear next steps.

More figures in [`docs/figures/`](docs/figures/); per-run CSVs + `summary.json` in
`results/backtest/<run>/`.

---

## Repository layout

```
mla-trading-agent/
├── README.md                 # this file
├── requirements.txt
├── .gitignore                # excludes data/ models/ (large files)
├── configs/
│   └── default.yaml          # ticker, period, barrier params, model, LoRA hyper-params
├── src/mla/
│   ├── data/                 # [1] market+macro & news collection
│   ├── labeling/             # [2-3-4-5-6] signals, candidates, inputs, teacher, SFT
│   ├── train/                # [7] LoRA SFT
│   ├── infer.py              # load a trained student (base + adapter) and run it
│   ├── eval/                 # [8] closed-loop backtest + metrics
│   └── viz/                  # backtest charts (equity, by-scenario)
├── checkpoints/              # trained LoRA adapters, shipped WITH the repo (~40 MB each)
├── pipeline/                 # run scripts (the order = the story)
├── docs/                     # method.md, results.md, figures/
├── results/                  # lightweight output charts
└── data/                     # gitignored; sample/ holds tiny reproducible samples
```

---

## How to run — execution order

Install once (`transformers==4.57.1` is pinned; see `requirements.txt`):

```bash
pip install -e .                              # installs the `mla` package + deps
cp configs/default.yaml configs/local.yaml    # optional: override ticker/period/paths
```

Then run the stages **in order**. Click a stage for its detailed README.

1. **[Dataset construction](src/mla/data/README.md)** — two commands: shared (once) + per-ticker
   ```bash
   export FINNHUB_API_KEY=...  ALPHAVANTAGE_API_KEY=...     # recent news (optional)
   python -m mla.data.collect_shared      # market + macro + events + FNSPID ~22 GB (run once)
   python -m mla.data.collect_tickers     # per-ticker panels + recent news (loops universe)
   ```
2. **[Labeling → SFT dataset](src/mla/labeling/README.md)** (stages 2–6) — includes the **[news summarizer](src/mla/labeling/news_summary.md)**; method in [`docs/method.md`](docs/method.md)
   ```bash
   python -m mla.labeling.signal_zones        # 2  signals
   python -m mla.labeling.news_summary        #    news_features (LLM)
   python -m mla.labeling.candidates          # 3  decision points
   python -m mla.labeling.assemble_inputs     # 4  observable input blocks
   python -m mla.labeling.teacher_label       # 5  teacher reason (LLM)
   python -m mla.labeling.build_sft           # 6  pooled sft_train/val.jsonl
   ```
3. **[Student LoRA SFT](src/mla/train/README.md)** — train the two students (stage 7); beginner-friendly walkthrough
   ```bash
   git lfs install                                                          # one-time
   git clone --depth 1 https://huggingface.co/Qwen/Qwen3-0.6B models/base/Qwen3-0.6B  # base models into the repo
   git clone --depth 1 https://huggingface.co/Qwen/Qwen3-1.7B models/base/Qwen3-1.7B
   python -m mla.train.sft --role news_summarizer             # student [A] (0.6B)
   python -m mla.train.sft --role trading_agent               # student [B] (1.7B, default)
   ```
4. **Closed-loop backtest** (stage 8) — the trading agent (trained on `<= eval.train_cutoff`) is run day-by-day over the held-out `eval.backtest` window; method/results in [`docs/results.md`](docs/results.md)
   ```bash
   python -m mla.eval.backtest                 # -> results/backtest/<run>/{<T>_daily.csv, summary.json}
   python -m mla.viz.backtest_charts           # -> equity + by-scenario charts
   ```

Exact step-by-step order with inputs/outputs: **[`pipeline/README.md`](pipeline/README.md)**.

### Just want to run a trained student?

Skip training — download a trained LoRA adapter and run it on its base. Both adapters ship their
`adapter_config.json` + [model card] in the repo; only the weights come from the
[releases](https://github.com/wjean96/mla-trading-agent/releases).

| Student | Base (clone once) | Adapter weights (⬇ release) | Run |
|---|---|---|---|
| **trading agent** | `Qwen/Qwen3-1.7B` | [trading-agent-v1](https://github.com/wjean96/mla-trading-agent/releases/download/trading-agent-v1/adapter_model.safetensors) → `checkpoints/trading_agent/` | `python -m mla.infer --role trading_agent` |
| news summarizer | `Qwen/Qwen3-0.6B` | [news-summarizer-v1](https://github.com/wjean96/mla-trading-agent/releases/download/news-summarizer-v1/adapter_model.safetensors) → `checkpoints/news_summarizer/` | `python -m mla.infer --role news_summarizer` |

```bash
git lfs install
git clone --depth 1 https://huggingface.co/Qwen/Qwen3-1.7B models/base/Qwen3-1.7B
# put the downloaded adapter_model.safetensors into checkpoints/trading_agent/
python -m mla.infer --role trading_agent
```

Model cards: [trading_agent](checkpoints/trading_agent/README.md) ·
[news_summarizer](checkpoints/news_summarizer/README.md). See also [train/README.md](src/mla/train/README.md).

> **API keys** (free) for recent news: [Alpha Vantage](https://www.alphavantage.co), [Finnhub](https://finnhub.io). Set them as environment variables (or a local `.env`) — **never commit keys**.

---

## Data sources

| Layer | Source | Coverage |
|---|---|---|
| Stock / commodities / FX / indices / treasury / VIX | yfinance | 2000–2026 |
| Rates / inflation (CPI) | FRED | monthly |
| Company news | FNSPID + Finnhub + Alpha Vantage | 2011–2026 |
| Macro news (war/pandemic/crisis keywords) | FNSPID | 2007–2023 |
| Market-event calendar (curated) | hand-curated | 2000–2026 |

See [`docs/method.md`](docs/method.md) for details and known coverage gaps.

---

## Limitations & future work

- Small dataset (~3,000 labeled decision points across a 9-ticker basket).
- Single-snapshot input → **partial observability**: a discrete shock is only reflected on the day it happens. → *event-memory state with an observable recovery signal.*
- Loses to buy-and-hold OOS, concentrated in chop/panic. → **regime filter**.
- Behavior-cloning ceiling = the labeling rule. → **RL fine-tuning** (the same IL→RL motivation as in autonomous driving) with risk-adjusted reward, keeping reason generation for explainability.

---

## Citation

```bibtex
@misc{mla-trading-agent,
  title  = {Market-Language-Action Agent for Explainable Stock Trading},
  author = {Won, Jongjin},
  year   = {2026},
  note   = {https://github.com/wjean96/mla-trading-agent}
}
```

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE).
API keys and downloaded data are **not** included.
