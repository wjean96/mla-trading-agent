#!/usr/bin/env python3
"""Stage 6 — build the final SFT dataset (pooled across the universe).

Applies the keep rule (``contradiction=false AND evidence_strength!=weak``) to the teacher
output, then formats each surviving sample into the ``{instruction, input, output}`` SFT spec:

    input  : observable blocks only (stock · trend · macro · event · news_features · position)
    output : action (fixed) + reason + confidence + risk_control

``news_features`` is the upstream news summary (company + shared macro) — already an observable
input, not the teacher's invention. Samples from all tickers are **pooled** into one dataset so
the trading agent generalizes across the universe.

Outputs (under ``<data_dir>/sft/``):
    sft_all.jsonl                full pooled dataset (kept)
    sft_train.jsonl / sft_val.jsonl   action-stratified split (deterministic)
    drops.jsonl                  dropped samples + reason

Run:
    python -m mla.labeling.build_sft                 # all config tickers, pooled
    python -m mla.labeling.build_sft --tickers NVDA AAPL
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict, Counter

from mla.config import load_config, data_dir, resolve_universe
from mla.labeling.assemble_inputs import classify_scenario

INSTRUCTION = (
    "You are an explainable long-only stock trading agent. "
    "Given the stock's technical indicators, macro/market context, a curated market-event "
    "context, the day's news features, and the current position state, decide the trading "
    "action and explain the reason. "
    "Action must be one of: Open Long, Hold Cash, Hold Long, Sell. "
    "Write 'reason' and 'risk_control' in English."
)


def keep(t: dict) -> bool:
    """Returns whether a teacher-labeled sample passes the keep rule."""
    return (not t["contradiction"]) and t["evidence_strength"] != "weak"


def to_sft(s: dict) -> dict:
    """Formats one labeled sample into the SFT record.

    ``input`` holds only what the model reads. ``scenario`` is carried as a top-level field for
    analysis (e.g. regime breakdown) — it is **not** inside ``input``, so the model is not trained
    on it. ``mla.train.sft`` drops all non-instruction/input/output columns, so it is ignored at
    training time.
    """
    t = s["teacher"]
    return {
        "instruction": INSTRUCTION,
        "input": {
            "ticker": s["ticker"],
            "date": s["date"],
            "stock_features": s["stock_features"],
            "trend_context": s.get("trend_context", {}),
            "macro_features": s["macro_features"],
            "event_context": s["event_context"],
            "news_features": s["news_features"],           # upstream summary (company + macro)
            "position_state": s["position_state"],
        },
        "output": {
            "action": s["action"],                         # rule-fixed label
            "reason": t["reason"],
            "confidence": t["confidence"],
            "risk_control": t["risk_control"],
        },
        # analysis-only; NOT a model input. Computed from features if not already stored, so it
        # works on labeled data built before scenarios were added (no teacher re-run needed).
        "scenario": s.get("scenario") or classify_scenario(
            s.get("trend_context", {}), s.get("macro_features", {})),
    }


def _write(path: Path, rows) -> None:
    """Writes an iterable of dict rows as JSONL."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    """Pools labeled samples across tickers, filters, and writes the SFT split."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.universe")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    out_dir = ddir / "sft"
    out_dir.mkdir(parents=True, exist_ok=True)

    kept, drops = [], []
    for t in args.tickers or resolve_universe(cfg):
        path = ddir / "signals" / t / "labeled.jsonl"
        if not path.exists():
            print(f"   [skip] {t}: {path} not found (run teacher_label first)")
            continue
        for l in open(path, encoding="utf-8"):
            s = json.loads(l)
            (kept if keep(s["teacher"]) else drops).append(s)

    if not kept:
        raise SystemExit("no kept samples — run the upstream stages first.")

    sft = [to_sft(s) for s in sorted(kept, key=lambda x: (x["date"], x["ticker"]))]
    _write(out_dir / "sft_all.jsonl", sft)

    # deterministic action-stratified split (every step-th sample of each action -> val)
    by_action = defaultdict(list)
    for r in sft:
        by_action[r["output"]["action"]].append(r)
    step = max(1, round(1 / args.val_ratio))
    train, val = [], []
    for rows in by_action.values():
        for i, r in enumerate(rows):
            (val if i % step == 0 else train).append(r)
    train.sort(key=lambda x: x["input"]["date"])
    val.sort(key=lambda x: x["input"]["date"])
    _write(out_dir / "sft_train.jsonl", train)
    _write(out_dir / "sft_val.jsonl", val)

    _write(out_dir / "drops.jsonl", [
        {"ticker": s["ticker"], "date": s["date"], "action": s["action"],
         "evidence_strength": s["teacher"]["evidence_strength"],
         "contradiction": s["teacher"]["contradiction"], "reason": s["teacher"]["reason"]}
        for s in drops])

    vc = Counter(r["output"]["action"] for r in sft)
    print(f">> SFT pooled: keep {len(sft)} / drop {len(drops)}")
    print(f"   action mix: {dict(sorted(vc.items()))}")
    print(f"   train {len(train)} / val {len(val)} -> {out_dir}/sft_train.jsonl, sft_val.jsonl")


if __name__ == "__main__":
    main()
