#!/usr/bin/env python3
"""Canonical SQLite data store — the single source of truth.

The store holds the **canonical** copy of collected data in one SQLite file. Working files
(``news/raw/*.jsonl``, panels, ...) are *derived* and disposable: if they are deleted, they
can be regenerated from the store with :mod:`mla.data.materialize`. This protects the data
from accidental deletion of the working files.

Three tables (see :func:`init_schema`):

    news    immutable news rows (company + macro). Re-ingesting the same row is a no-op.
    prices  per-ticker OHLCV. Revisable (a later fetch overwrites a row).
    series  market / macro time series (gold, dxy, indices, rates, VIX, FRED). Revisable.

A ``catalog`` VIEW reports, per (kind, scope, ticker, source), the first/last date and row
count — i.e. exactly "which tickers exist and how far the data goes", computed live.

Safety:
    * The store is **append/upsert only** — there is no delete path in this module.
    * :func:`snapshot` copies the DB file (to ``backups/``) before any mutation, so every
      update is recoverable.
"""

import json
import shutil
import sqlite3
import datetime as dt
from pathlib import Path
from typing import Iterable, List, Dict

STORE_REL = "store/mla.db"          # under the data dir
MACRO_TICKER = "_MACRO_"            # ticker sentinel for scope='macro' news

SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    scope       TEXT NOT NULL,      -- 'company' | 'macro'
    ticker      TEXT NOT NULL,      -- 'NVDA' ... or '_MACRO_'
    date        TEXT NOT NULL,      -- 'YYYY-MM-DD'
    source      TEXT NOT NULL,      -- 'fnspid' | 'finnhub' | 'alphavantage'
    title       TEXT NOT NULL,
    summary     TEXT,
    url         TEXT,
    extra       TEXT,               -- JSON: source-specific fields (publisher, categories, ...)
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (scope, ticker, date, source, title)
);
CREATE INDEX IF NOT EXISTS ix_news_lookup ON news (scope, ticker, date);

CREATE TABLE IF NOT EXISTS prices (
    ticker      TEXT NOT NULL,
    date        TEXT NOT NULL,
    open        REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL,
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS series (
    name        TEXT NOT NULL,      -- 'gold', 'dxy', 'ust_10y', 'vix', 'cpi', ...
    date        TEXT NOT NULL,
    value       REAL,
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (name, date)
);

CREATE VIEW IF NOT EXISTS catalog AS
    SELECT 'news' AS kind, scope, ticker, source,
           MIN(date) AS first_date, MAX(date) AS last_date, COUNT(*) AS rows
      FROM news GROUP BY scope, ticker, source
    UNION ALL
    SELECT 'prices' AS kind, 'company' AS scope, ticker, 'yfinance' AS source,
           MIN(date), MAX(date), COUNT(*) FROM prices GROUP BY ticker
    UNION ALL
    SELECT 'series' AS kind, 'macro' AS scope, name AS ticker, 'market' AS source,
           MIN(date), MAX(date), COUNT(*) FROM series GROUP BY name;
"""


def store_path(ddir: Path) -> Path:
    """Returns the store DB path under a data directory."""
    return ddir / STORE_REL


def _now() -> str:
    """Current UTC timestamp as an ISO string (used for ``ingested_at``)."""
    return dt.datetime.utcnow().isoformat(timespec="seconds")


def connect(ddir: Path) -> sqlite3.Connection:
    """Opens (creating if needed) the store and ensures the schema exists.

    Args:
        ddir: Data directory (the DB lives at ``<ddir>/store/mla.db``).

    Returns:
        An open SQLite connection with the schema initialized.
    """
    path = store_path(ddir)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def snapshot(ddir: Path, backups_dir: Path) -> Path | None:
    """Copies the current DB to ``backups_dir`` before a mutation.

    Args:
        ddir: Data directory containing the store.
        backups_dir: Directory to write the timestamped snapshot into.

    Returns:
        The snapshot path, or ``None`` if there is no DB yet (nothing to back up).
    """
    src = store_path(ddir)
    if not src.exists():
        return None
    backups_dir.mkdir(parents=True, exist_ok=True)
    dst = backups_dir / f"mla_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
    # sqlite3 backup API copies a consistent snapshot even with WAL in flight.
    with sqlite3.connect(src) as s, sqlite3.connect(dst) as d:
        s.backup(d)
    return dst


def upsert_news(conn: sqlite3.Connection, rows: Iterable[Dict]) -> int:
    """Inserts news rows, ignoring any that already exist (immutable, no loss).

    Args:
        conn: Open store connection.
        rows: Dicts with keys ``scope, ticker, date, source, title`` (required) and optional
            ``summary, url, extra`` (``extra`` may be a dict — it is JSON-encoded).

    Returns:
        The number of rows newly inserted (duplicates are silently skipped).
    """
    now = _now()
    payload = []
    for r in rows:
        extra = r.get("extra")
        payload.append((
            r["scope"], r["ticker"], r["date"][:10], r["source"], (r.get("title") or "").strip(),
            r.get("summary"), r.get("url"),
            json.dumps(extra, ensure_ascii=False) if isinstance(extra, (dict, list)) else extra,
            now,
        ))
    cur = conn.executemany(
        "INSERT OR IGNORE INTO news "
        "(scope, ticker, date, source, title, summary, url, extra, ingested_at) "
        "VALUES (?,?,?,?,?,?,?,?,?)", payload)
    conn.commit()
    return cur.rowcount


def upsert_prices(conn: sqlite3.Connection, rows: Iterable[Dict]) -> int:
    """Upserts OHLCV rows (a later fetch updates an existing ``(ticker, date)``).

    Args:
        conn: Open store connection.
        rows: Dicts with ``ticker, date`` and any of ``open/high/low/close/adj_close/volume``.

    Returns:
        The number of rows inserted or updated.
    """
    now = _now()
    payload = [(r["ticker"], r["date"][:10], r.get("open"), r.get("high"), r.get("low"),
                r.get("close"), r.get("adj_close"), r.get("volume"), now) for r in rows]
    cur = conn.executemany(
        "INSERT INTO prices (ticker, date, open, high, low, close, adj_close, volume, ingested_at) "
        "VALUES (?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(ticker, date) DO UPDATE SET "
        "open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close, "
        "adj_close=excluded.adj_close, volume=excluded.volume, ingested_at=excluded.ingested_at",
        payload)
    conn.commit()
    return cur.rowcount


def upsert_series(conn: sqlite3.Connection, rows: Iterable[Dict]) -> int:
    """Upserts ``(name, date, value)`` time-series points (revisable).

    Args:
        conn: Open store connection.
        rows: Dicts with ``name, date, value``.

    Returns:
        The number of rows inserted or updated.
    """
    now = _now()
    payload = [(r["name"], r["date"][:10], r.get("value"), now) for r in rows]
    cur = conn.executemany(
        "INSERT INTO series (name, date, value, ingested_at) VALUES (?,?,?,?) "
        "ON CONFLICT(name, date) DO UPDATE SET value=excluded.value, ingested_at=excluded.ingested_at",
        payload)
    conn.commit()
    return cur.rowcount


def last_date(conn: sqlite3.Connection, kind: str, **keys) -> str | None:
    """Returns the latest stored date for a slice, or ``None`` if empty.

    Used by incremental updates to fetch only the gap. Examples::

        last_date(conn, "news", scope="company", ticker="NVDA", source="finnhub")
        last_date(conn, "prices", ticker="NVDA")
        last_date(conn, "series", name="vix")

    Args:
        conn: Open store connection.
        kind: ``news`` | ``prices`` | ``series``.
        **keys: Column filters for that table.

    Returns:
        The max ``date`` matching the filters, or ``None``.
    """
    where = " AND ".join(f"{k}=?" for k in keys)
    sql = f"SELECT MAX(date) FROM {kind}" + (f" WHERE {where}" if where else "")
    row = conn.execute(sql, tuple(keys.values())).fetchone()
    return row[0] if row else None


def catalog(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    """Returns the catalog rows (kind, scope, ticker, source, first/last date, row count)."""
    return conn.execute(
        "SELECT * FROM catalog ORDER BY kind, ticker, source").fetchall()


def print_catalog(conn: sqlite3.Connection) -> None:
    """Prints the catalog as a readable table."""
    rows = catalog(conn)
    print(f"{'kind':7} {'scope':8} {'ticker':10} {'source':12} {'first':10}  {'last':10}  rows")
    for r in rows:
        print(f"{r['kind']:7} {r['scope']:8} {r['ticker']:10} {r['source']:12} "
              f"{r['first_date']:10}  {r['last_date']:10}  {r['rows']}")


if __name__ == "__main__":     # quick catalog dump:  python -m mla.data.store
    import argparse
    from mla.config import load_config, data_dir
    ap = argparse.ArgumentParser(description="Show the data store catalog.")
    ap.add_argument("--config")
    a = ap.parse_args()
    print_catalog(connect(data_dir(load_config(a.config))))
