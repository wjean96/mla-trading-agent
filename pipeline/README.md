# Pipeline — run order

Each stage reads the previous stage's output. Run them in order (every stage loops the whole
`project.universe`; add `--tickers NVDA AAPL` to scope).

| # | Stage | Module (`src/mla/...`) | Output |
|---|---|---|---|
| 1 | **Collect shared data** (once) | `data.collect_shared` | `processed/macro_daily.csv`, `news/event_context_daily.csv`, `news/raw/macro_news.jsonl`, `news/raw/company_<T>.jsonl` |
| 1 | **Collect per-ticker data** | `data.collect_tickers` | `processed/panel_<T>.csv`, `news/raw/{finnhub,alphavantage}_<T>.jsonl` |
| — | **Canonical store** (optional) | `data.store_import` / `data.materialize` | `data/store/mla.db` (source of truth; working files are regenerable) |
| 2 | Hybrid signal labeling | `labeling.signal_zones` | `signals/<T>/signals.csv`, `zones.csv` |
| — | News summarization (LLM) | `labeling.news_summary` | `news/news_features_<T>.json`, `news_features_macro.json` |
| 3 | Build candidates (state machine) | `labeling.candidates` | `signals/<T>/candidates.csv` |
| 4 | Assemble 6-block inputs | `labeling.assemble_inputs` | `signals/<T>/candidates_full.jsonl` |
| 5 | Teacher labeling (Qwen3-Next-80B) | `labeling.teacher_label` | `signals/<T>/labeled.jsonl` |
| 6 | Build SFT dataset (pooled) | `labeling.build_sft` (+ `labeling.build_news_sft`) | `sft/sft_train.jsonl`, `sft_val.jsonl` (+ `sft_news_*` for the summarizer) |
| 7 | Student LoRA SFT (two students) | `train.sft --role {news_summarizer,trading_agent}` | `models/<base>-mla-<role>-lora/` |
| 7 | Run a trained student | `infer --role <role>` | console (action/reason JSON) |
| 8 | Closed-loop backtest + metrics | `eval.backtest` (+ `eval.metrics`) | `results/backtest/<run>/{<T>_daily.csv,_trades.csv,summary.json}` |
| 8 | Charts from the backtest CSVs | `viz.backtest_charts` | `results/backtest/<run>/figures/{<T>_equity.png,_by_scenario.png}` |

```bash
# stages 1–7 (local vLLM serving Qwen3-Next-80B for stages "news_summary" + 5)
python -m mla.data.collect_shared
python -m mla.data.collect_tickers
python -m mla.labeling.signal_zones
python -m mla.labeling.news_summary
python -m mla.labeling.candidates
python -m mla.labeling.assemble_inputs
python -m mla.labeling.teacher_label
python -m mla.labeling.build_sft
python -m mla.labeling.build_news_sft        # summarizer SFT pairs
python -m mla.train.sft --role news_summarizer
python -m mla.train.sft --role trading_agent   # trains on rows <= eval.train_cutoff
python -m mla.infer --role trading_agent       # sanity check
python -m mla.eval.backtest                     # stage 8: OOS backtest (eval.backtest window)
python -m mla.viz.backtest_charts               # stage 8: equity + by-scenario charts
```

## Notes
- **The LLM stages** (`news_summary`, teacher `stage 5`) use the `llm` backend — a local
  Qwen3-Next-80B vLLM server (~4 GPUs) by default, or OpenAI. **Training (stage 7) needs the GPUs**,
  so stop the server first to free memory.
- The **temporal split** for honest OOS: train on `<= 2024-12-31`, back-test on 2025
  (`configs/default.yaml → eval`).
- API keys (Alpha Vantage, Finnhub) are needed only for *recent* news — set them in a local `.env`.
