"""Configuration loading utilities.

Reads ``configs/default.yaml`` (and an optional ``configs/local.yaml`` override) and
exposes it with attribute access. API keys are always read from the environment, never
from the config file.

Typical usage example:

    from mla.config import load_config, data_dir

    cfg = load_config()
    ticker = cfg.project.ticker
    out = data_dir(cfg) / "raw"
"""

import os
from pathlib import Path
from typing import Optional, Union

import yaml

# Repository root, resolved from this file's location: src/mla/config.py -> parents[2].
ROOT: Path = Path(__file__).resolve().parents[2]


class Cfg(dict):
    """A ``dict`` that also supports attribute access for nested keys.

    Example:
        ``cfg.project.ticker`` is equivalent to ``cfg["project"]["ticker"]``.
    """

    def __getattr__(self, key: str):
        """Returns the value for ``key``, wrapping nested dicts as :class:`Cfg`.

        Args:
            key: Top-level configuration key.

        Returns:
            The value, wrapped in :class:`Cfg` if it is itself a mapping.

        Raises:
            AttributeError: If ``key`` is not present in the configuration.
        """
        try:
            val = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Cfg(val) if isinstance(val, dict) else val


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merges ``override`` into ``base`` in place.

    Args:
        base: The mapping to update.
        override: The mapping whose values take precedence.

    Returns:
        The mutated ``base`` mapping.
    """
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def load_config(path: Optional[Union[str, Path]] = None) -> Cfg:
    """Loads the default config and merges a local override if present.

    Args:
        path: Path to the YAML config. Defaults to ``configs/default.yaml`` at the
            repository root. If a sibling ``local.yaml`` exists, it is deep-merged on top.

    Returns:
        The merged configuration as a :class:`Cfg`.
    """
    cfg_path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    local = cfg_path.parent / "local.yaml"
    if local.exists():
        with open(local, encoding="utf-8") as f:
            _deep_merge(cfg, yaml.safe_load(f) or {})
    return Cfg(cfg)


def data_dir(cfg: Cfg) -> Path:
    """Returns the absolute data directory for the given config.

    Relative paths in ``cfg.paths.data_dir`` are resolved against the repository root.

    Args:
        cfg: A loaded configuration.

    Returns:
        The absolute path to the data directory.
    """
    d = Path(cfg.paths.data_dir)
    return d if d.is_absolute() else ROOT / d


def resolve_universe(cfg: Cfg) -> list:
    """Resolves the ticker universe from the config.

    ``cfg.project.universe`` may be either an inline list of tickers, or a path to a text
    file with one ticker per line (``#`` comments and blank lines are ignored). Relative
    file paths resolve against the repository root.

    Args:
        cfg: A loaded configuration.

    Returns:
        The list of ticker symbols.

    Raises:
        SystemExit: If a universe file path is given but does not exist.
    """
    uni = cfg.project.universe
    if isinstance(uni, (list, tuple)):
        return list(uni)
    path = Path(uni)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise SystemExit(f"universe file not found: {path}")
    tickers = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            tickers.append(line)
    return tickers


def require_env(name: str) -> str:
    """Returns a required environment variable or exits with a helpful message.

    Args:
        name: Name of the environment variable (e.g. ``"FINNHUB_API_KEY"``).

    Returns:
        The variable's value.

    Raises:
        SystemExit: If the variable is unset or empty.
    """
    val = os.environ.get(name)
    if not val:
        raise SystemExit(
            f"Environment variable {name} is not set.\n"
            f"Export it or add it to a local .env (see src/mla/data/README.md)."
        )
    return val
