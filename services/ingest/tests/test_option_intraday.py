"""Fetching the 5-minute bars of short-dated contracts for strategy 18 (a fake source with an
expiry every session but Wednesdays, and $1 strikes)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import pytest

from tp_core import option_intraday
from tp_core.bars import load_bars
from tp_core.calendar import NEW_YORK, previous_session, sessions
from tp_core.occ import format_occ
from tp_core.storage import Lake
from tp_ingest.jobs.bars import run_backfill
from tp_ingest.jobs.option_intraday import BAND, reference, run_option_intraday
from tp_ingest.sources.alpaca import option_intraday_bars_from_raw
from tp_ingest.sources.base import LISTED_COLUMNS, OPTION_INTRADAY_COLUMNS
from tp_ingest.sources.fake import FakeSource

NOW = datetime(2024, 7, 12, 22, 0, tzinfo=UTC)
START = date(2024, 7, 1)


@dataclass
class Dailies:
    """Every session but Wednesdays has an expiry; strikes every dollar; each contract trades
    at 9:30 and 15:55 of each session asked for."""

    fail_on: frozenset[date] = frozenset()
    listings: list[tuple[str, str, tuple[date, date], tuple[float, float]]] = field(
        default_factory=list
    )
    bars: list[tuple[tuple[str, ...], date, date]] = field(default_factory=list)

    def listed_contracts(
        self, underlying: str, *, right: str, expiration: tuple[date, date],
        strikes: tuple[float, float],
    ) -> pd.DataFrame:  # fmt: skip
        self.listings.append((underlying, right, expiration, strikes))
        rows = [
            {"contract": format_occ(underlying, d, right, float(k)), "expiration": d,  # type: ignore[arg-type]
             "strike": float(k), "right": right}
            for d in sessions(*expiration)
            if d.weekday() != 2
            for k in range(int(strikes[0]) + 1, int(strikes[1]) + 1)
        ]  # fmt: skip
        return pd.DataFrame(rows, columns=list(LISTED_COLUMNS))

    def option_intraday_bars(
        self, contracts: Sequence[str], start: date, end: date, minutes: int = 5
    ) -> pd.DataFrame:
        self.bars.append((tuple(contracts), start, end))
        if end in self.fail_on:
            raise RuntimeError("boom")
        rows = [
            {"contract": c, "timestamp": datetime.combine(d, t, tzinfo=NEW_YORK).astimezone(UTC),
             "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.05, "volume": 5.0,
             "trade_count": 2.0, "vwap": 1.0}
            for c in contracts
            for d in sessions(start, end)
            for t in (time(9, 30), time(15, 55))
        ]  # fmt: skip
        return pd.DataFrame(rows, columns=list(OPTION_INTRADAY_COLUMNS))


@pytest.fixture
def lake(tmp_path: Path) -> Lake:
    lake = Lake(tmp_path)
    run_backfill(lake, FakeSource(as_of=NOW.date()), ["SPY"], now=NOW, years=1)
    return lake


def test_each_expiry_s_contracts_near_the_money_over_its_last_two_sessions(lake: Lake) -> None:
    source = Dailies()
    result = run_option_intraday(lake, source, ["SPY"], now=NOW, start=START)
    assert result.ok, result.errors
    wanted = sessions(START, NOW.date())
    listed = [d for d in wanted if d.weekday() != 2]
    assert option_intraday.stored_expiries(lake, "SPY") == set(listed)
    assert result.unlisted == len(wanted) - len(listed)
    closes = load_bars(lake, ["SPY"]).set_index("session")["close"]

    expiry = listed[3]
    bars = option_intraday.load_expiry(lake, "SPY", expiry)
    ref = reference(closes, expiry)
    assert ref is not None
    assert ref == closes[previous_session(previous_session(expiry))]  # known before 1DTE opens
    assert ((bars["strike"] / ref - 1).abs() <= BAND).all()
    assert set(bars["right"]) == {"C", "P"}
    assert set(bars["session"]) == {previous_session(expiry), expiry}
    assert (bars["expiration"] == expiry).all()
    asked = [b for b in source.bars if b[2] == expiry]
    assert asked
    assert asked[0][1] == previous_session(expiry)
    assert all(len(b[0]) <= 100 for b in source.bars)
    assert len(source.listings) == 2  # one month, each side once
    assert any(lake.raw_dir(option_intraday.RAW_DATASET).rglob("*.parquet"))

    again = Dailies()
    second = run_option_intraday(lake, again, ["SPY"], now=NOW, start=START)
    assert (second.expiries, again.bars, again.listings) == (0, [], [])
    assert second.skipped == len(wanted)


def test_an_expiry_whose_bars_failed_is_tried_again(lake: Lake) -> None:
    listed = [d for d in sessions(START, NOW.date()) if d.weekday() != 2]
    bad = listed[2]
    first = run_option_intraday(lake, Dailies(fail_on=frozenset({bad})), ["SPY"], now=NOW,
                                start=START)  # fmt: skip
    assert not first.ok
    assert f"SPY {bad}" in first.errors
    assert bad not in option_intraday.stored_expiries(lake, "SPY")

    source = Dailies()
    second = run_option_intraday(lake, source, ["SPY"], now=NOW, start=START)
    assert second.ok
    assert second.expiries == 1
    assert {b[2] for b in source.bars} == {bad}
    assert bad in option_intraday.stored_expiries(lake, "SPY")


def test_an_underlying_without_daily_bars_is_reported(tmp_path: Path) -> None:
    result = run_option_intraday(Lake(tmp_path), Dailies(), ["QQQ"], now=NOW, start=START)
    assert "QQQ" in result.errors


def test_alpaca_s_intraday_option_bars_are_stamped_at_their_start_in_utc() -> None:
    raw = {"SPY240712P00550000": [
        {"t": "2024-07-12T13:30:00Z", "o": 1.2, "h": 1.3, "l": 1.1, "c": 1.25, "v": 40, "n": 9,
         "vw": 1.22},
        {"t": "2024-07-12T13:35:00Z", "o": 1.25, "h": 1.25, "l": 1.0, "c": 1.0, "v": 12, "n": 3,
         "vw": 1.1},
    ]}  # fmt: skip
    df = option_intraday_bars_from_raw(raw)
    assert list(df.columns) == list(OPTION_INTRADAY_COLUMNS)
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-07-12 09:30", tz=NEW_YORK)
    assert df["timestamp"].iloc[1] - df["timestamp"].iloc[0] == timedelta(minutes=5)
    assert df["close"].tolist() == [1.25, 1.0]
    assert option_intraday_bars_from_raw({}).empty
