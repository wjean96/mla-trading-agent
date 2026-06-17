# Labeling — from panels to the SFT dataset (stages 2–6)

This package turns the collected panels + news into the training dataset for the trading agent.
Run the stages in order (each reads the previous one's output):

Per-ticker labeling artifacts live in their own folder, **`signals/<TICKER>/`** (the filenames
inside drop the redundant ticker suffix). Stage 6 pools them into one cross-ticker dataset.

| # | Stage | Module | Output |
|---|---|---|---|
| 2 | Hybrid signal labeling | [`signal_zones.py`](signal_zones.py) | `signals/<T>/signals.csv`, `zones.csv` |
| — | News summarization | [`news_summary.py`](news_summary.py) → [news_summary.md](news_summary.md) | `news/news_features_*.json` |
| 3 | Candidate building | [`candidates.py`](candidates.py) | `signals/<T>/candidates.csv` |
| 4 | Input assembly | [`assemble_inputs.py`](assemble_inputs.py) | `signals/<T>/candidates_full.jsonl` |
| 5 | Teacher labeling | [`teacher_label.py`](teacher_label.py) | `signals/<T>/labeled.jsonl` |
| 6 | SFT dataset build | [`build_sft.py`](build_sft.py) (+ [`build_news_sft.py`](build_news_sft.py)) | `sft/sft_train.jsonl`, `sft_val.jsonl` (+ `sft_news_*` for the summarizer) |

```bash
python -m mla.labeling.signal_zones        # 2
python -m mla.labeling.news_summary        # news_features (see news_summary.md)
python -m mla.labeling.candidates          # 3
python -m mla.labeling.assemble_inputs     # 4
python -m mla.labeling.teacher_label       # 5  (needs the LLM backend)
python -m mla.labeling.build_sft           # 6  (pooled across the universe)
```

Each runs over the whole `project.universe` by default; add `--tickers NVDA AAPL` to scope.

---

## Stage 2 — Hybrid signal labeling

Turns a per-ticker panel into buy/sell signal points. A point is labeled only if **both**
conditions hold, so labels are recognizable *and* confirmed:

1. **Technical trigger** — observable that day (drives the model's reason).
2. **Triple-barrier confirmation** — the future move confirms the direction (selects which
   points to label; never used as a model input).

| | Buy triggers (any) | Sell triggers (any) |
|---|---|---|
| | golden cross | death cross |
| | MACD up-cross (hist crosses 0↑) | MACD down-cross |
| | RSI oversold rebound (prev < `rsi_oversold`, rising) | RSI > `rsi_overbought` |
| | Bollinger %b < `bollinger_low` | Bollinger %b > `bollinger_high` |

## Volatility-adaptive barriers (multi-ticker)

Fixed `±%` barriers only suit one ticker's volatility. Instead the barriers scale with each
ticker's own recent volatility, so a single config works across the whole universe:

```
sigma_H        = volatility_20d (daily %) * sqrt(horizon)   # per ticker AND day
upper_barrier% = barrier_up_k * sigma_H
lower_barrier% = barrier_dn_k * sigma_H
```

From the trigger close, look forward `horizon` days; whichever barrier is hit first wins.
A **buy** is kept iff the **upper** barrier is hit first; a **sell** iff the **lower** is.
Everything else (time barrier, or the wrong barrier) is discarded as ambiguous.

`barrier_up_k = 1.0`, `barrier_dn_k = 0.75` reproduces ≈ `+8% / -6%` for NVDA, while a
lower-volatility name like AAPL automatically gets smaller barriers (so it isn't starved of
signals).

## Outputs

Under `<data_dir>/signals/`:

| File | Contents |
|---|---|
| `signals/<T>/signals.csv` | one row per labeled signal (trigger, barrier, fwd_ret, indicators) |
| `signals/<T>/zones.csv` | adjacent same-side signals merged into zones |

Future fields (`fwd_ret`, `barrier_hit`, `barrier_*_pct`) are **log-only** — kept for analysis,
never fed to the model.

## Run

```bash
python -m mla.labeling.signal_zones                 # all tickers in configs/default.yaml
python -m mla.labeling.signal_zones --tickers NVDA  # a subset
```

## Config (`configs/default.yaml` → `labeling`)

| Key | Meaning |
|---|---|
| `horizon` | barrier look-forward in trading days |
| `barrier_up_k` / `barrier_dn_k` | upper/lower barrier in units of the H-day expected move |
| `rsi_oversold` / `rsi_overbought` | RSI trigger thresholds |
| `bollinger_low` / `bollinger_high` | Bollinger %b trigger thresholds |
| `zone_gap` | merge same-side signals within N trading days |

## Example (2011–2026)

| Ticker | signals | buy avg fwd | sell avg fwd |
|---|---|---|---|
| NVDA | 508 | +9.3% | −7.0% |
| AAPL | 537 | +5.8% | −4.2% |

AAPL's smaller forward moves reflect its smaller (volatility-scaled) barriers — the point of
adaptive barriers is comparable signal counts across tickers without per-ticker tuning.

---

## Stage 3 — Candidate building (`candidates.py`)

Signals are not yet training samples. This turns them into **decision points**:

1. **Zone dedup** — keep the first signal of each zone as its representative.
2. **Hard-contradiction rules** — drop signals that plainly contradict the observable context
   (e.g. buying at RSI > 82, or selling mid strong-uptrend). Treated as "never happened".
3. **Position state machine** — walk every trading day; only valid transitions fire
   (cash → `Open Long`, long → `Sell`, per `configs/default.yaml → action`). On the other days,
   sample `Hold Cash` / `Hold Long` evenly over time (`candidates.hold_per_side`) so the four
   actions are balanced.

Future fields (`fwd_ret`, `barrier`) are kept with a `_log` suffix — analysis only, never input.
Example (NVDA): 508 signals → 252 zones → **359 candidates** (Open Long 70 / Sell 69 / Hold ×110).

## Stage 4 — Input assembly (`assemble_inputs.py`)

Attaches every observable block to each candidate → `signals/<T>/candidates_full.jsonl`:
`stock_features`, `trend_context` (compressed medium-term trend), `macro_features`,
`event_context` (curated calendar), **`news_features`** (the company + shared-macro summary from
[news_summary.md](news_summary.md)), and `position_state`. The action is carried fixed; `_log`
future info is kept out of the model input. A rule-based **`scenario`** label
(uptrend / downtrend / sideways / high_volatility / event_shock, mirroring `config.scenario`) is
also computed and stored per sample — for analysis / regime breakdown only, **not** a model input.

## Stage 5 — Teacher labeling (`teacher_label.py`)

The teacher LLM does **not** choose the action (already fixed) — it judges whether the action is
**explainable** from the observable blocks and writes the `reason` / `risk_control` (English),
plus `confidence`, `evidence_strength`, `contradiction`, `filter_decision`. Concurrent
(`--workers`) and resume-safe (append to `signals/<T>/labeled.jsonl`). Runs on the `llm` backend
(local vLLM 80B by default).

## Stage 6 — SFT dataset build (`build_sft.py`)

Applies the keep rule (`contradiction=false AND evidence_strength!=weak`), formats each sample
into `{instruction, input, output}`, and **pools all tickers** into one dataset with a
deterministic action-stratified split → `sft/sft_train.jsonl`, `sft_val.jsonl` (+ `sft_all.jsonl`,
`drops.jsonl`). `input` = the observable blocks (incl. `news_features`); `output` =
`action` + `reason` + `confidence` + `risk_control`; `scenario` is carried top-level for analysis
(not in `input`). This is what [stage 7](../train/README.md) trains the trading agent on.

---

## News summarization (separate step)

Turning each day's raw news into a structured `news_features` summary has its own doc:
**→ [news_summary.md](news_summary.md)** (code: [`news_summary.py`](news_summary.py)).
