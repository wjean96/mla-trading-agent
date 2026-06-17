"""LLM client helpers for structured (JSON-schema) completions.

Supports two backends, selected by ``cfg.llm.backend``:
    openai: the hosted OpenAI API (no GPU needed); key from ``OPENAI_API_KEY``.
    vllm:   a local OpenAI-compatible server (e.g. a served Qwen model); no per-call cost.

Both speak the OpenAI chat-completions API, so the same call works for either.
"""

import json
import time

from openai import OpenAI

from mla.config import Cfg, require_env


def get_client(cfg: Cfg):
    """Builds the LLM client and model name for the configured backend.

    Args:
        cfg: A loaded configuration (uses the ``llm`` section).

    Returns:
        A ``(client, model_name)`` tuple.

    Raises:
        SystemExit: If ``llm.backend`` is not ``openai`` or ``vllm``.
    """
    backend = cfg.llm.backend
    if backend == "openai":
        return OpenAI(api_key=require_env("OPENAI_API_KEY")), cfg.llm.openai_model
    if backend == "vllm":
        return OpenAI(base_url=cfg.llm.vllm_base_url, api_key="EMPTY"), cfg.llm.vllm_model
    raise SystemExit(f"unknown llm.backend '{backend}' (use 'openai' or 'vllm')")


def complete_json(client, model: str, system: str, user: str, schema: dict,
                  temperature: float = 0.2, max_tokens: int = 700, retries: int = 4) -> dict:
    """Runs a chat completion constrained to a JSON schema and returns the parsed dict.

    Args:
        client: An OpenAI (or OpenAI-compatible) client from :func:`get_client`.
        model: Model name.
        system: System prompt.
        user: User prompt.
        schema: A JSON Schema (strict: must set ``additionalProperties: false`` and list
            every property in ``required``).
        temperature: Sampling temperature.
        max_tokens: Max output tokens.
        retries: Number of attempts on transient errors.

    Returns:
        The model's response parsed as a dict.

    Raises:
        Exception: Re-raises the last error if all retries fail.
    """
    response_format = {"type": "json_schema",
                       "json_schema": {"name": "output", "strict": True, "schema": schema}}
    for i in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model, temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                response_format=response_format,
            )
            out = json.loads(resp.choices[0].message.content)
            if not isinstance(out, dict):
                raise ValueError(f"expected a JSON object, got {type(out).__name__}")
            return out
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
