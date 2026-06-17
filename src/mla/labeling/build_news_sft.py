#!/usr/bin/env python3
"""Build the SFT dataset for the news-summarizer student (distillation set).

Pairs each summarized day's **articles** (the input the teacher saw) with the teacher's
**news_features** record (the output), pooling company + shared macro into one dataset. Training
the 0.6B student on this reproduces the 80B teacher's summaries — at a fraction of the cost.

Each pair: ``{instruction (the system prompt), input: {articles: [...]}, output: news_features}``.

Inputs:  ``news/news_features_<T>.json``, ``news/news_features_macro.json`` (+ the raw news index)
Output:  ``sft/sft_news_train.jsonl``, ``sft/sft_news_val.jsonl``

Run:
    python -m mla.labeling.build_news_sft
"""

import json
import argparse
from pathlib import Path
from typing import List

from mla.config import load_config, data_dir, resolve_universe
from mla.labeling import news_summary as ns


def _pairs(idx: dict, feats: dict, instruction: str, window: int, cap: int) -> List[dict]:
    """Builds (articles -> features) SFT pairs for one feature cache.

    Args:
        idx: News index (date -> articles) from :mod:`news_summary`.
        feats: ``date -> news_features`` cache (the teacher's outputs).
        instruction: The system prompt that produced the features (company or macro).
        window: Prior-day window (must match the run that produced ``feats``).
        cap: Max articles per day (must match the producing run).

    Returns:
        A list of ``{instruction, input, output}`` SFT records.
    """
    out = []
    for date, feat in feats.items():
        arts = ns.gather(idx, date, window, cap)
        if not arts:                                   # defensive: skip no-article days
            continue
        out.append({"instruction": instruction, "input": {"articles": arts}, "output": feat})
    return out


def _write(path: Path, rows) -> None:
    """Writes an iterable of dict rows as JSONL."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    """Pools company + macro summary pairs and writes the train/val split."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    out_dir = ddir / "sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    nscfg = dict(cfg.news_summary)
    win, cap = nscfg["window_days"], nscfg["max_articles_per_day"]

    pairs: List[dict] = []
    macro_fp = ddir / "news" / "news_features_macro.json"
    if macro_fp.exists():
        macro_feats = json.loads(macro_fp.read_text(encoding="utf-8"))
        pairs += _pairs(ns.build_macro_index(ddir), macro_feats, ns.MACRO_SYSTEM, win, cap)
        print(f">> macro: {len(macro_feats)} days")

    for t in resolve_universe(cfg):
        fp = ddir / "news" / f"news_features_{t}.json"
        if not fp.exists():
            continue
        feats = json.loads(fp.read_text(encoding="utf-8"))
        n0 = len(pairs)
        pairs += _pairs(ns.build_company_index(ddir, t), feats, ns.COMPANY_SYSTEM, win, cap)
        print(f">> {t}: {len(pairs) - n0} pairs")

    if not pairs:
        raise SystemExit("no summary pairs — run news_summary first.")

    # deterministic split (every step-th pair -> val)
    step = max(1, round(1 / args.val_ratio))
    train = [p for i, p in enumerate(pairs) if i % step != 0]
    val = [p for i, p in enumerate(pairs) if i % step == 0]
    _write(out_dir / "sft_news_train.jsonl", train)
    _write(out_dir / "sft_news_val.jsonl", val)
    print(f">> news-summarizer SFT: {len(pairs)} pairs -> train {len(train)} / val {len(val)} "
          f"({out_dir}/sft_news_train.jsonl)")


if __name__ == "__main__":
    main()
