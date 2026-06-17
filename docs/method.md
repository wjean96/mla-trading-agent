# Method

## 1. Input — 6 observable blocks

At each decision point the model sees only **observable, past-or-present** information:

| Block | Contents |
|---|---|
| `stock_features` | OHLCV, return_1d/5d, MA5/20/60 relation, RSI14, MACD, Bollinger, ATR, volatility |
| `trend_context` | return_20d/60d, % from 20d-high/low & 52w-high, MA20 slope, max drawdown, trend streak, vol trend |
| `macro_features` | gold / USD / oil / S&P / NASDAQ returns, treasury yields & term spread, VIX, fed funds, CPI YoY, market regime |
| `event_context` | curated market-event calendar (war / pandemic / crisis), active flag + severity |
| `news_features` | daily news summary + sentiment + event type + impact + importance (teacher-interpreted) |
| `position_state` | cash/long, entry price, unrealized return, holding period |

**Output**: `{ action, reason (English), confidence, risk_control (English) }`,
action ∈ {Open Long, Hold Cash, Hold Long, Sell}.

## 2. Hybrid signal labeling

A point is labeled only if **both** hold:

1. **Technical trigger** (observable that day) — buy: golden cross / MACD up-cross / RSI oversold rebound / Bollinger lower; sell: the mirror conditions.
2. **Triple-barrier confirmation** (López de Prado) — from the trigger close, look forward H days; whichever of +UP% / −DN% / time-barrier is hit first decides direction. Buy kept iff upper hit first; sell kept iff lower hit first.

> **No look-ahead leakage.** The future (barrier) result is used *only* to select which points to label. It is stored in a `_log` field and **never** enters the model input.

Defaults: H=10, +8% / −6%, RSI 35/70, Bollinger 0.10/0.90.

## 3. Position state machine

The hybrid signals are converted into position-aware actions by walking trading days:

```
cash  --buy signal-->  Open Long  --(holding)-->  Hold Long  --sell signal-->  Sell --> cash
cash  --no signal-->   Hold Cash
```

This enforces valid transitions (no buy while long, no sell while flat) and makes `position_state` deterministic and consistent. Hold Cash / Hold Long samples are drawn from non-signal days to balance the action classes.

## 4. Temporal encoding (trend_context)

Discrete events are only weakly represented by a single-day snapshot, so trailing **compressed trend statistics** are added (multi-horizon returns, range position, drawdown, streaks). All are backward-looking (rolling / shift / pct_change) — no leakage. Raw N-day sequences were avoided to limit tokens and over-fitting on a small dataset.

## 5. Teacher → Student

- **Teacher** (Qwen3-Next-80B): the action is fixed by rule; the LLM is a *validator/explainer* that produces the reason, confidence and risk-control — in a single pass with constrained JSON output. (The same teacher also writes the day's news summary in a separate step, which is distilled into the small news-summarizer student.)
- **Students** (LoRA, bf16): a **trading agent** (Qwen3-1.7B; a larger base such as Qwen3-4B also works) and a **news summarizer** (Qwen3-0.6B). LoRA r=16/α=32 on every transformer block's `q,k,v,o + gate,up,down` (~1% of params trainable), prompt-masked (loss on completion only).

## 6. Scenario taxonomy (rule-based)

Five mutually-exclusive regimes, evaluated top-to-bottom:

1. **event_shock** — VIX > 30 or 20-day drawdown ≤ −20% (market-defined panic; not the calendar)
2. **uptrend** — return_20d > +5% and MA20 rising
3. **downtrend** — return_20d < −5% and MA20 falling
4. **high_volatility** — VIX > 22 or VIX change > +4
5. **sideways** — otherwise

Used to break down backtest P&L by regime.

## Known data-coverage gaps

- Article-level news is dense only from ~2007 (macro) / 2011 (NVDA company news); pre-2011 is sparse → training window starts 2011.
- 2024+ has **no macro news** (FNSPID ends 2023); the curated event calendar and macro features cover that period.
