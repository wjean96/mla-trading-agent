#!/usr/bin/env python3
"""Load a trained student (base + LoRA adapter) and run it.

Loads the base model plus the shipped LoRA adapter from ``checkpoints/<role>/`` (falling back to
a freshly trained ``models/<base>-mla-<role>-lora/``), then generates the structured JSON output.
The prompt is built exactly as in training (instruction + ``[INPUT]`` + JSON), so the adapter
behaves the same at inference time.

Run:
    python -m mla.infer --role news_summarizer          # demo on a held-out sample
    python -m mla.infer --role trading_agent
"""

import json
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from mla.config import load_config, data_dir, ROOT
from mla.train.sft import resolve_model


def adapter_dir(role: str, cfg) -> str:
    """Returns the adapter path for a role: shipped ``checkpoints/<role>/`` else trained output."""
    ckpt = ROOT / "checkpoints" / role
    if (ckpt / "adapter_config.json").exists():
        return str(ckpt)
    base = getattr(cfg, role).base_model.split("/")[-1].lower()
    return str(ROOT / cfg.paths["models_dir"] / f"{base}-mla-{role}-lora")


def load_student(role: str, cfg):
    """Loads ``(model, tokenizer)`` for a role = its base model + the LoRA adapter.

    Args:
        role: ``news_summarizer`` or ``trading_agent``.
        cfg: Loaded configuration.

    Returns:
        A ``(PeftModel, tokenizer)`` tuple ready for :func:`generate_json`.
    """
    base = resolve_model(getattr(cfg, role).base_model)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(model, adapter_dir(role, cfg)).eval()
    return model, tok


def generate_json(model, tok, instruction: str, input_obj: dict, max_new_tokens: int = 400) -> dict:
    """Runs the student on one example and parses its JSON output.

    Args:
        model: A loaded student model.
        tok: Its tokenizer.
        instruction: The task instruction / system prompt (same one used in training).
        input_obj: The structured input (e.g. ``{"articles": [...]}``).
        max_new_tokens: Generation cap.

    Returns:
        The parsed JSON dict, or ``{"_raw": <text>}`` if the output is not valid JSON.
    """
    user = instruction + "\n\n[INPUT]\n" + json.dumps(input_obj, ensure_ascii=False, default=str)
    ids = tok.apply_chat_template([{"role": "user", "content": user}],
                                  add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    text = text.split("</think>")[-1].strip()          # drop any Qwen3 thinking block
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"_raw": text}


def main() -> None:
    """Loads a role's student and demos it on a held-out sample from its val file."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--role", default="news_summarizer",
                    choices=["news_summarizer", "trading_agent"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    val = data_dir(cfg) / "sft" / getattr(cfg, args.role).get("val_file", "sft_val.jsonl")
    sample = json.loads(open(val, encoding="utf-8").readline())

    print(f">> loading {args.role} (adapter: {adapter_dir(args.role, cfg)})")
    model, tok = load_student(args.role, cfg)
    pred = generate_json(model, tok, sample["instruction"], sample["input"])

    print("\n=== student output ===")
    print(json.dumps(pred, ensure_ascii=False, indent=2)[:800])
    print("\n=== teacher target ===")
    print(json.dumps(sample["output"], ensure_ascii=False, indent=2)[:800])


if __name__ == "__main__":
    main()
