"""Five-minute bars of SPY's and QQQ's short-dated contracts (``tp_core.option_intraday``), for
the 0DTE and 1DTE spread study (strategy 18).

For each expiry from ``start`` to the last completed session, the contracts listed for it with a
strike within ``band`` of the underlying's close two sessions before it (known before the 1DTE
session opens: the band is about where the money was, not where it went), both sides, and their
bars over the session before the expiry and the expiry day. The contracts endpoint is asked once
a month and side; the bars endpoint takes up to ``BATCH`` contracts a request.

An expiry already stored is skipped, and so is one the listing showed has no contracts (a day
an underlying had no expiry), so a run only fetches what's new. An expiry whose bars failed is
left unstored and tried again on the next run.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from tp_core import option_intraday
from tp_core.bars import load_bars
from tp_core.calendar import last_completed_session, previous_session, sessions
from tp_core.storage import Lake, new_run_id, write_raw
from tp_ingest.sources.base import OptionIntradaySource

log = logging.getLogger(__name__)
BAND = 0.04  # of the reference close, each side: about 48 strikes of SPY
BATCH = 100  # contracts a bars request
START = date(2024, 2, 1)  # Alpaca's option history begins in February 2024
UNLISTED = "_unlisted.json"


@dataclass
class OptionIntradayResult:
    run_id: str
    expiries: int = 0  # stored this run
    contracts: int = 0
    bars: int = 0
    skipped: int = 0  # stored before, or known to have none listed
    unlisted: int = 0  # no contract expiring that day
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        parts = [
            f"run {self.run_id}: {self.expiries} expiries, {self.contracts} contracts, "
            f"{self.bars} bars",
            f"{self.skipped} already stored",
        ]
        if self.unlisted:
            parts.append(f"{self.unlisted} sessions without an expiry")
        if self.errors:
            parts.append(f"{len(self.errors)} failed (run it again)")
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _unlisted_path(lake: Lake, underlying: str) -> Any:
    return lake.clean_dir(option_intraday.CLEAN_DATASET) / f"underlying={underlying}" / UNLISTED


def _read_unlisted(lake: Lake, underlying: str) -> set[date]:
    path = _unlisted_path(lake, underlying)
    if not path.exists():
        return set()
    return {date.fromisoformat(d) for d in json.loads(path.read_text())}


def _write_unlisted(lake: Lake, underlying: str, days: set[date]) -> None:
    path = _unlisted_path(lake, underlying)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(d.isoformat() for d in days)))


def reference_closes(lake: Lake, underlying: str) -> pd.Series:
    """The underlying's raw daily closes by session (the strikes are in raw dollars)."""
    bars = load_bars(lake, [underlying])
    return bars.set_index("session")["close"].astype(float).sort_index()


def reference(closes: pd.Series, expiration: date) -> float | None:
    """The close two sessions before ``expiration``: the last one known before its 1DTE
    session opens."""
    before = previous_session(previous_session(expiration))
    known = closes[closes.index <= before]
    return float(known.iloc[-1]) if len(known) else None


def run_option_intraday(
    lake: Lake,
    source: OptionIntradaySource,
    underlyings: Sequence[str],
    *,
    now: datetime,
    start: date = START,
    band: float = BAND,
    minutes: int = 5,
) -> OptionIntradayResult:
    run_id = new_run_id(now)
    result = OptionIntradayResult(run_id)
    end = last_completed_session(now)
    for underlying in underlyings:
        try:
            closes = reference_closes(lake, underlying)
        except KeyError as exc:
            result.errors[underlying] = f"no daily bars: tp-data bars backfill ({exc})"
            continue
        done = option_intraday.stored_expiries(lake, underlying)
        unlisted = _read_unlisted(lake, underlying)
        wanted = [d for d in sessions(start, end) if d not in done and d not in unlisted]
        result.skipped += len(sessions(start, end)) - len(wanted)
        refs = {d: reference(closes, d) for d in wanted}
        wanted = [d for d in wanted if refs[d] is not None]
        months: dict[tuple[int, int], list[date]] = {}
        for d in wanted:
            months.setdefault((d.year, d.month), []).append(d)
        for days in months.values():
            levels = [refs[d] or 0.0 for d in days]
            strikes = (min(levels) * (1 - band), max(levels) * (1 + band))
            window = (days[0], days[-1])
            try:
                sides = [
                    source.listed_contracts(underlying, right=r, expiration=window, strikes=strikes)
                    for r in ("C", "P")
                ]
            except Exception as exc:  # one month failing must not lose the rest
                log.exception("listing %s contracts for %s failed", underlying, days[0])
                what = f"{underlying} {days[0]:%Y-%m} listing"
                result.errors[what] = f"{type(exc).__name__}: {exc}"
                continue
            listed = pd.concat(sides, ignore_index=True)
            listed = listed.assign(expiration=pd.to_datetime(listed["expiration"]).dt.date)
            for expiry in days:
                ref = refs[expiry] or 0.0
                mine = listed[
                    (listed["expiration"] == expiry) & ((listed["strike"] / ref - 1).abs() <= band)
                ].sort_values(["right", "strike"])
                if mine.empty:
                    unlisted.add(expiry)
                    result.unlisted += 1
                    continue
                _fetch_expiry(lake, source, underlying, expiry, mine, now, run_id, minutes, result)
        _write_unlisted(lake, underlying, unlisted)
    return result


def _fetch_expiry(
    lake: Lake,
    source: OptionIntradaySource,
    underlying: str,
    expiry: date,
    contracts: pd.DataFrame,
    now: datetime,
    run_id: str,
    minutes: int,
    result: OptionIntradayResult,
) -> None:
    first = previous_session(expiry)
    names = list(contracts["contract"])
    parts = []
    for i in range(0, len(names), BATCH):
        batch = names[i : i + BATCH]
        try:
            parts.append(source.option_intraday_bars(batch, first, expiry, minutes))
        except Exception as exc:
            log.exception("bars of %s's %s expiry failed", underlying, expiry)
            result.errors[f"{underlying} {expiry}"] = f"{type(exc).__name__}: {exc}"
            return
    bars = pd.concat([p for p in parts if len(p)], ignore_index=True) if parts else pd.DataFrame()
    terms = contracts.set_index("contract")[["strike", "right"]]
    if bars.empty:
        bars = pd.DataFrame(columns=list(option_intraday.COLUMNS))
    else:
        bars = bars.join(terms, on="contract").assign(
            underlying=underlying, expiration=expiry, ingested_at=now
        )
    bars = bars[list(option_intraday.COLUMNS)]
    if len(bars):
        write_raw(
            lake,
            option_intraday.RAW_DATASET,
            bars,
            run_id=f"{run_id}-{underlying}-{expiry:%Y%m%d}",
            partition={"ingest_date": now.date().isoformat()},
            schema=option_intraday.SCHEMA,
        )
    option_intraday.save_expiry(lake, underlying, expiry, bars)
    result.expiries += 1
    result.contracts += int(bars["contract"].nunique()) if len(bars) else 0
    result.bars += len(bars)
    log.info("%s %s: %d contracts, %d bars", underlying, expiry, len(names), len(bars))
