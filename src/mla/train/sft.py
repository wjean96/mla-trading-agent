#!/usr/bin/env python3
"""Train the student model with LoRA SFT (knowledge distillation from the teacher).

The teacher (a large LLM) wrote the ``reason`` for each labeled decision; this fine-tunes a
**small** student to reproduce the whole ``{action, reason, confidence, risk_control}`` output
from the observable input. Training uses **LoRA**: the base model is frozen and only small
adapter matrices are learned (fast, fits a modest GPU). Only the assistant completion is scored
by the loss — the prompt is masked.

Inputs: ``<data_dir>/sft/<train_file>`` and ``<val_file>`` (JSONL of
``{instruction, input, output}``); hyper-parameters come from ``cfg.student``.
Output: a LoRA adapter at ``<models_dir>/<base>-mla-lora``.

Run:
    git lfs install                                                          # one-time
    git clone --depth 1 https://huggingface.co/Qwen/Qwen3-1.7B models/base/Qwen3-1.7B  # get the base
    python -m mla.train.sft --role trading_agent     # train with configs/default.yaml
    python -m mla.train.sft --role trading_agent --max-steps 50   # quick smoke test
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # ease fragmentation
import json
import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from mla.config import load_config, data_dir, ROOT


def resolve_model(name: str) -> str:
    """Resolves a base model to a local repo path if it exists, else a Hugging Face id.

    ``base_model`` may be a repo-relative path (``models/base/Qwen3-1.7B``, after a local
    ``git clone``) or a hub id (``Qwen/Qwen3-1.7B``). A local clone is preferred so a fresh
    checkout is self-contained.

    Args:
        name: The configured ``base_model`` value.

    Returns:
        An absolute local path (if the clone exists) or ``name`` unchanged.
    """
    local = ROOT / name
    return str(local) if local.exists() else name


def to_conversational(ex: dict) -> dict:
    """Converts an ``{instruction, input, output}`` row to prompt/completion form.

    The user prompt (instruction + JSON input) is masked from the loss; only the assistant
    completion (the JSON output) is learned.

    Args:
        ex: One SFT example with ``instruction``, ``input``, ``output`` fields.

    Returns:
        ``{"prompt": [...], "completion": [...]}`` for :class:`trl.SFTTrainer`.
    """
    user = ex["instruction"] + "\n\n[INPUT]\n" + json.dumps(ex["input"], ensure_ascii=False, default=str)
    asst = json.dumps(ex["output"], ensure_ascii=False, default=str)
    return {"prompt": [{"role": "user", "content": user}],
            "completion": [{"role": "assistant", "content": asst}]}


def main() -> None:
    """Parses arguments, loads config, and runs LoRA SFT for one of the student models.

    ``--role`` selects which student to train (each has its own config section, base model and
    SFT files): ``trading_agent`` (Qwen3-1.7B) or ``news_summarizer`` (Qwen3-0.6B).
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--role", default="trading_agent",
                     choices=["trading_agent", "news_summarizer"])
    role = pre.parse_known_args()[0].role

    cfg = load_config()
    s = getattr(cfg, role)
    sft_dir = data_dir(cfg) / "sft"
    models_dir = Path(cfg.paths["models_dir"])

    ap = argparse.ArgumentParser(parents=[pre], description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=s.base_model)
    ap.add_argument("--train", default=str(sft_dir / s.get("train_file", "sft_train.jsonl")))
    ap.add_argument("--val", default=str(sft_dir / s.get("val_file", "sft_val.jsonl")))
    ap.add_argument("--out", help="default: models/<base>-mla-<role>-lora (derived from --model)")
    ap.add_argument("--epochs", type=float, default=s.epochs)
    ap.add_argument("--bs", type=int, default=s.batch_size)
    ap.add_argument("--grad-accum", type=int, default=s.grad_accum)
    ap.add_argument("--lr", type=float, default=float(s.lr))
    ap.add_argument("--max-len", type=int, default=s.max_length)
    ap.add_argument("--train-cutoff", default=cfg.eval.get("train_cutoff"),
                    help="train only on SFT rows with date <= this (YYYY-MM-DD); 'none' to disable")
    ap.add_argument("--max-steps", type=int, default=-1, help="debug: cap steps if > 0")
    args = ap.parse_args()

    # Output dir follows the ACTUAL base model (so --model overrides land in a distinct folder).
    if args.out is None:
        args.out = str(models_dir / f"{Path(args.model).name.lower()}-mla-{role}-lora")

    if not Path(args.train).exists():
        raise SystemExit(f"training file not found: {args.train}\n"
                         f"build the SFT dataset first (labeling stages -> sft/).")

    model_path = resolve_model(args.model)
    has_val = Path(args.val).exists()
    files = {"train": args.train, **({"val": args.val} if has_val else {})}
    ds = load_dataset("json", data_files=files)

    # Temporal split: train (and select on val) using only rows up to the cutoff, so the backtest
    # window stays a true held-out future. Each SFT row carries input.date.
    cutoff = None if str(args.train_cutoff).lower() in ("none", "") else args.train_cutoff
    if cutoff:
        n0 = len(ds["train"])
        # rows without a date (e.g. the news-summarizer's {articles:[...]}) are kept as-is
        ds = ds.filter(lambda r: "date" not in r["input"] or str(r["input"]["date"])[:10] <= cutoff)
        print(f">> train_cutoff <= {cutoff}: train {n0} -> {len(ds['train'])} rows")

    ds = ds.map(to_conversational, remove_columns=ds["train"].column_names)
    print(f">> train {len(ds['train'])}" + (f" / val {len(ds['val'])}" if has_val else "")
          + f"  | base {model_path}")

    lora = LoraConfig(r=s.lora_r, lora_alpha=s.lora_alpha, lora_dropout=s.lora_dropout,
                      bias="none", task_type="CAUSAL_LM", target_modules=s.target_modules)

    train_cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        eval_strategy="epoch" if has_val else "no",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        max_length=args.max_len,
        packing=False,
        gradient_checkpointing=True,
        report_to="none",
        disable_tqdm=False,
        max_steps=args.max_steps,
        dataset_num_proc=1,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
    )

    # Load the base in bf16 (fp32 load can OOM on small GPUs).
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    trainer = SFTTrainer(model=base, args=train_cfg, train_dataset=ds["train"],
                         eval_dataset=ds.get("val"), peft_config=lora)
    print(f">> device: {trainer.model.device}, dtype: {next(trainer.model.parameters()).dtype}")
    trainer.train()

    trainer.save_model(args.out)                 # save the LoRA adapter
    trainer.processing_class.save_pretrained(args.out)
    print(f">> done. LoRA adapter saved to: {args.out}")


if __name__ == "__main__":
    main()
