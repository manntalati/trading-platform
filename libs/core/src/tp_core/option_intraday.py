"""Five-minute bars of short-dated option contracts: real prices for 0DTE and 1DTE research.

``tp-data options intraday`` fetches, for each expiry of an underlying (SPY and QQQ: they list
an expiry every session), the 5-minute bars of every contract within a band around the money,
over the expiry's last two sessions: the session before it (when the contract is 1DTE) and the
expiry day itself (0DTE):

    raw/alpaca/option_bars_5m/ingest_date=.../                     the bars as fetched (immutable)
    clean/option_bars_5m/underlying=SPY/expiration=YYYY-MM-DD/     one file per expiry

An expiry already stored is complete (its sessions are over), so a run only fetches what's
new. Bars are trades, not quotes: an interval with no trade has no bar, and a close is the last
trade, which can sit anywhere inside the spread. Timestamps are each bar's start, in UTC.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa

from tp_core.calendar import NEW_YORK
from tp_core.storage import Lake, read_parquet_dir, write_parquet

RAW_DATASET = "alpaca/option_bars_5m"
CLEAN_DATASET = "option_bars_5m"
SCHEMA = pa.schema(
    [
        ("contract", pa.string()),  # OCC symbol
        ("underlying", pa.string()),
        ("expiration", pa.date32()),
        ("strike", pa.float64()),
        ("right", pa.string()),  # C or P
        ("timestamp", pa.timestamp("us", tz="UTC")),  # the bar's start
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("trade_count", pa.float64()),
        ("vwap", pa.float64()),
        ("ingested_at", pa.timestamp("us", tz="UTC")),
    ]
)
COLUMNS = tuple(SCHEMA.names)


def _expiry_dir(lake: Lake, underlying: str, expiration: date) -> Path:
    base = lake.clean_dir(CLEAN_DATASET) / f"underlying={underlying}"
    return base / f"expiration={expiration.isoformat()}"


def save_expiry(lake: Lake, underlying: str, expiration: date, bars: pd.DataFrame) -> Path:
    """Store one expiry's bars (``COLUMNS``), replacing what was there."""
    out = bars[list(COLUMNS)].sort_values(["contract", "timestamp"]).reset_index(drop=True)
    return write_parquet(out, _expiry_dir(lake, underlying, expiration) / "part.parquet", SCHEMA)


def stored_expiries(lake: Lake, underlying: str) -> set[date]:
    """The expiries of ``underlying`` already stored."""
    base = lake.clean_dir(CLEAN_DATASET) / f"underlying={underlying}"
    if not base.exists():
        return set()
    return {
        date.fromisoformat(d.name.split("=", 1)[1])
        for d in base.glob("expiration=*")
        if any(d.glob("*.parquet"))
    }


def stored_underlyings(lake: Lake) -> list[str]:
    base = lake.clean_dir(CLEAN_DATASET)
    if not base.exists():
        return []
    return sorted(d.name.split("=", 1)[1] for d in base.glob("underlying=*"))


def load_expiry(lake: Lake, underlying: str, expiration: date) -> pd.DataFrame:
    """One expiry's bars with ``session`` (the New York date of each bar), sorted by contract
    and time; empty when it isn't stored."""
    df = read_parquet_dir(_expiry_dir(lake, underlying, expiration), SCHEMA)
    if df.empty:
        return pd.DataFrame(columns=[*COLUMNS, "session"])
    stamps = pd.to_datetime(df["timestamp"], utc=True)
    df = df.assign(timestamp=stamps, session=stamps.dt.tz_convert(NEW_YORK).dt.date)
    return df.sort_values(["contract", "timestamp"]).reset_index(drop=True)
