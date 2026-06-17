#!/usr/bin/env python3
"""Stage 5 — teacher pass: validate each fixed action and generate its reason.

The teacher (a large LLM) is **not** a labeler — the action is already fixed by rules. It judges
whether that action is explainable from the **observable** information (technical, macro, event,
the pre-computed news summary, position) and writes the supporting ``reason`` and
``risk_control``. News is already summarized upstream (``news_features``), so the teacher only
reasons over it — it does not re-summarize headlines.

Inputs:  ``signals/<T>/candidates_full.jsonl``
Output:  ``signals/<T>/labeled.jsonl`` (input + a ``teacher`` block; append/resume safe)

Run:
    python -m mla.labeling.teacher_label                 # all config tickers
    python -m mla.labeling.teacher_label --tickers NVDA --workers 16
"""

import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from mla.config import load_config, data_dir, resolve_universe
from mla.llm import get_client, complete_json

SYSTEM = (
    "You validate training data for an explainable trading agent. A trading action is ALREADY "
    "fixed by rules. Your job is NOT to change it, but to judge whether it is explainable from "
    "the currently observable information (technical indicators, macro, market events, the day's "
    "news summary, and the position) and to generate the supporting rationale. Rules: never "
    "change the action; future information is not provided, so do not guess it; if the evidence "
    "is weak or contradicts the observation, say so honestly via evidence_strength=weak or "
    "contradiction=true; in 'reason', also reference the trend_context (medium-term trend, "
    "distance from highs/lows, drawdown) when relevant. Write 'reason' and 'risk_control' in "
    "English. Output one JSON object only."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "is_explainable": {"type": "boolean"},
        "evidence_strength": {"type": "string", "enum": ["strong", "medium", "weak"]},
        "contradiction": {"type": "boolean"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "main_evidence": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5},
        "reason": {"type": "string"},
        "risk_control": {"type": "string"},
        "filter_decision": {"type": "string", "enum": ["keep", "drop"]},
    },
    "required": ["is_explainable", "evidence_strength", "contradiction", "confidence",
                 "main_evidence", "reason", "risk_control", "filter_decision"],
    "additionalProperties": False,
}


def build_user(sample: dict) -> str:
    """Builds the teacher prompt from a sample's observable blocks (no future info)."""
    obs = {
        "ticker": sample["ticker"],
        "date": sample["date"],
        "fixed_action": sample["action"],                      # do not change
        "technical_trigger": sample.get("_log", {}).get("trigger", ""),
        "position_state": sample["position_state"],
        "stock_features": sample["stock_features"],
        "trend_context": sample.get("trend_context", {}),
        "macro_features": sample["macro_features"],
        "event_context": sample["event_context"],
        "news_features": sample["news_features"],
    }
    return ("Below is one moment's observable information and a trading action already fixed by "
            "rules (fixed_action). Judge whether the action is explainable from the observable "
            "information and generate the supporting reason and risk_control. Do not change the "
            "action. Answer in JSON only.\n\n" + json.dumps(obs, ensure_ascii=False))


def label_ticker(ticker: str, ddir: Path, cfg, workers: int, limit: int = 0) -> None:
    """Runs the teacher over one ticker's candidates, appending to ``labeled_<T>.jsonl``.

    Args:
        ticker: Ticker symbol.
        ddir: Data directory.
        cfg: Loaded configuration.
        workers: Number of concurrent requests.
        limit: If > 0, only process the first ``limit`` samples (debug).
    """
    src = ddir / "signals" / ticker / "candidates_full.jsonl"
    dst = ddir / "signals" / ticker / "labeled.jsonl"
    samples = [json.loads(l) for l in open(src, encoding="utf-8")]
    if limit:
        samples = samples[:limit]

    done = set()
    if dst.exists():
        for l in open(dst, encoding="utf-8"):
            try:
                r = json.loads(l)
                done.add(r["date"] + r["action"])
            except json.JSONDecodeError:
                pass
    todo = [s for s in samples if (s["date"] + s["action"]) not in done]

    client, model = get_client(cfg)
    tc = cfg.teacher
    print(f">> {ticker}: total {len(samples)}, done {len(done)}, todo {len(todo)} "
          f"(workers={workers}, model={model})")

    def work(s):
        try:
            lab = complete_json(client, model, SYSTEM, build_user(s), SCHEMA,
                                temperature=tc["temperature"], max_tokens=tc["max_tokens"])
            return s, lab, None
        except Exception as e:                                  # noqa: BLE001 (log + continue)
            return s, None, repr(e)[:120]

    ok = err = 0
    with open(dst, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        for s, lab, e in ex.map(work, todo):
            if lab is None:
                err += 1
                print(f"   [err] {s['date']} {s['action']}: {e}")
                continue
            s["teacher"] = lab
            fout.write(json.dumps(s, ensure_ascii=False) + "\n")
            fout.flush()
            ok += 1
    print(f">> {ticker} done: ok {ok}, err {err} -> {dst}")


def main() -> None:
    """Runs the teacher labeling pass for each ticker in the universe."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--tickers", nargs="+", help="default: config project.universe")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="0 = all; else cap per ticker (debug)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ddir = data_dir(cfg)
    for t in args.tickers or resolve_universe(cfg):
        if not (ddir / "signals" / t / "candidates_full.jsonl").exists():
            print(f"   [skip] {t}: signals/{t}/candidates_full.jsonl not found (run assemble_inputs first)")
            continue
        label_ticker(t, ddir, cfg, args.workers, args.limit)


if __name__ == "__main__":
    main()
