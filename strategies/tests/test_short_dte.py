"""Strategy 18 on a synthetic market: a random-walk underlying and its contracts priced by
Black-Scholes on every 5-minute bar, with an expiry every session."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from tp_core.calendar import NEW_YORK, previous_session, session_close, sessions
from tp_core.occ import format_occ
from tp_core.testing import intraday_option_bars
from tp_strategies.library import short_dte as sd

FIRST, LAST = date(2024, 3, 4), date(2024, 5, 10)
VOL = 0.16
SPOT = 500.0  # SPY-like: $1 strikes are a fifth of the 0DTE expected move apart


def walk(days: list[date], seed: int = 3, drift: float = 0.0) -> pd.DataFrame:
    """5-minute bars of XYZ: a random walk from ``SPOT`` at the volatility its options are priced
    at, in calendar time, the nights included (as the options count them)."""
    rng = np.random.default_rng(seed)
    rows, price, closed = [], SPOT, None
    for day in days:
        first = datetime.combine(day, time(9, 30), tzinfo=NEW_YORK)
        if closed is not None:  # the night moves it as much as its options price the night at
            night = (first - closed).total_seconds() / sd.YEAR_SECONDS
            price *= math.exp(rng.normal(0, VOL * math.sqrt(night)))
        closed = session_close(day)
        n = int((session_close(day) - first).total_seconds() // 300)
        steps = rng.normal(drift, VOL * math.sqrt(300 / sd.YEAR_SECONDS), n)  # as priced
        for i in range(n):
            start = price
            price *= math.exp(steps[i])
            at = (first + timedelta(minutes=5 * i)).astimezone(UTC)
            rows.append({"symbol": "XYZ", "timestamp": at, "session": day, "open": start,
                         "high": max(start, price), "low": min(start, price), "close": price,
                         "volume": 1e5, "vwap": price})  # fmt: skip
    return pd.DataFrame(rows)


def chain_bars(stock: pd.DataFrame, expiry: date) -> pd.DataFrame:
    return intraday_option_bars(stock, expiry, VOL)


def underlying(stock: pd.DataFrame) -> sd.Underlying:
    daily = stock.groupby("session").agg(open=("open", "first"), close=("close", "last"))
    return sd.Underlying("XYZ", stock, daily)


@pytest.fixture(scope="module")
def market() -> tuple[pd.DataFrame, list[date]]:
    days = sessions(FIRST, LAST)
    return walk(days), days


def chain_for(stock: pd.DataFrame, expiry: date) -> sd.Chain:
    ch = sd.chain_from_bars("XYZ", expiry, chain_bars(stock, expiry), stock)
    assert ch is not None
    return ch


def test_the_grid_holds_each_contract_s_last_trade(market: tuple[pd.DataFrame, list[date]]) -> None:
    stock, days = market
    ch = chain_for(stock, days[5])
    assert ch.days == (days[4], days[5])
    assert ch.last == (77, 155)
    assert ch.spot[78] == pytest.approx(stock[stock["session"] == days[5]]["close"].iloc[0])
    assert ch.slot(1, 30) == 84  # 10:00 on the expiry day
    assert ch.slot(0, -15) == 75  # 15:45 the session before
    assert (ch.age[:, :156] == 0).all()  # every contract here trades in every bar
    assert ch.settle() == pytest.approx(stock[stock["session"] == days[5]]["close"].iloc[-1])


def test_a_contract_s_fill_is_its_first_trade_in_the_bar_else_its_last_before() -> None:
    day = date(2024, 3, 5)
    before = previous_session(day)
    stamps = [datetime.combine(d, time(9, 30), tzinfo=NEW_YORK) + timedelta(minutes=5 * i)
              for d in (before, day) for i in range(78)]  # fmt: skip
    stock = pd.DataFrame({"timestamp": stamps, "session": [s.date() for s in stamps],
                          "open": 100.0, "close": 100.0})  # fmt: skip
    occ = format_occ("XYZ", day, "P", 99.0)
    trades = pd.DataFrame({
        "contract": occ, "strike": 99.0, "right": "P",
        "timestamp": [stamps[80], stamps[83]], "session": day,
        "open": [0.50, 0.40], "close": [0.45, 0.35],
    })  # fmt: skip
    ch = sd.chain_from_bars("XYZ", day, trades, stock)
    assert ch is not None
    assert np.isnan(ch.mark[0, 79])
    assert ch.mark[0, 81] == 0.45  # carried
    assert ch.age[0, 82] == 2
    assert ch.fill[0, 80] == 0.50  # its first trade in the bar
    assert ch.fill[0, 82] == 0.45  # no trade: the last one before
    assert ch.fill[0, 83] == 0.40


def test_strikes_come_from_the_bars_before_the_entry(
    market: tuple[pd.DataFrame, list[date]],
) -> None:
    stock, days = market
    expiry = days[10]
    paths = sd.paths_for(chain_for(stock, expiry), 0, 30)
    bull = paths.keys[(paths.keys["side"] == 1) & (paths.keys["structure"] == "credit")
                      & np.isclose(paths.keys["delta"].astype(float), 0.2)
                      & (paths.keys["width"] == 2.0)].iloc[0]  # fmt: skip
    assert not bull["call"]  # a put credit spread
    assert bull["short_strike"] < bull["spot"]
    assert bull["long_strike"] == bull["short_strike"] - 2.0

    later = stock.copy()  # the afternoon crashes: nothing chosen at 10:00 may change
    after = (later["session"] == expiry) & (
        pd.to_datetime(later["timestamp"], utc=True).dt.tz_convert(NEW_YORK).dt.time >= time(10)
    )
    later.loc[after, ["open", "close"]] *= 0.9
    again = sd.paths_for(chain_for(later, expiry), 0, 30)
    cols = ["side", "structure", "delta", "width", "long_strike", "short_strike", "spot", "trend"]
    pd.testing.assert_frame_equal(paths.keys[cols], again.keys[cols])


def flat_book(day: date, short_put: list[float], long_put: list[float]) -> sd.Paths:
    """One put credit spread (short 99, long 97) whose leg prices are given slot by slot on the
    expiry day, from the entry at 10:00, the underlying settling at 100."""
    n = 2 * sd.SLOTS
    value = np.full((1, n), np.nan)
    path = np.array(long_put) - np.array(short_put)
    value[0, 84 : 84 + len(path)] = path
    value[0, 84 + len(path) :] = path[-1]
    keys = pd.DataFrame([{
        "underlying": "XYZ", "expiry": day, "session": day, "dte": 0, "entry": 30, "side": 1,
        "structure": "credit", "delta": 0.2, "width": 2.0, "long_strike": 97.0,
        "short_strike": 99.0, "call": False, "spot": 100.0, "entry_slot": 84, "last_slot": 155,
        "flat_1550": 154, "flat_1000": 84, "settle": 0.0, "trend": 1.0,
    }])  # fmt: skip
    return sd.Paths(keys, value, value.copy())


def test_a_spread_held_to_expiry_out_of_the_money_keeps_the_credit_less_costs() -> None:
    book = flat_book(date(2024, 3, 5), [0.50, 0.40, 0.30], [0.20, 0.15, 0.10])
    cfg = sd.Config(take_profit=None, leg_cost=0.01, fee=0.65)
    t = sd.evaluate(book, cfg)
    credit = 0.50 - 0.20 - 2 * 0.01  # sold at its trade less a cent, bought a cent over
    assert t["premium"].iloc[0] == pytest.approx(credit)
    assert t["pnl"].iloc[0] == pytest.approx(100 * credit - 2 * 0.65)  # no fee at expiry
    assert t["reason"].iloc[0] == "expiry"
    assert t["r"].iloc[0] == pytest.approx(t["pnl"].iloc[0] / (100 * (2.0 - credit) + 1.30))


def test_a_stop_fills_at_the_next_bar_and_a_target_too() -> None:
    day = date(2024, 3, 5)
    losing = flat_book(day, [0.50, 0.60, 1.20, 1.50], [0.20, 0.22, 0.30, 0.35])
    t = sd.evaluate(losing, sd.Config(take_profit=None, stop=True, leg_cost=0.0, fee=0.0))
    # credit 0.30; the stop is a loss of the credit: the spread marked at 0.90 (slot 86's close)
    assert t["reason"].iloc[0] == "stop"
    assert t["exit_slot"].iloc[0] == 87
    assert t["pnl"].iloc[0] == pytest.approx(100 * (0.30 - (1.50 - 0.35)))

    winning = flat_book(day, [0.50, 0.30, 0.10, 0.05], [0.20, 0.10, 0.03, 0.02])
    t = sd.evaluate(winning, sd.Config(take_profit=0.5, leg_cost=0.0, fee=0.0))
    assert t["reason"].iloc[0] == "target"  # worth 0.07 at slot 86: more than half made
    assert t["exit_slot"].iloc[0] == 87
    assert t["pnl"].iloc[0] == pytest.approx(100 * (0.30 - 0.03))

    out = sd.evaluate(winning, sd.Config(take_profit=None, flat="15:50", leg_cost=0.0, fee=0.65))
    assert out["reason"].iloc[0] == "flat"
    assert out["exit_slot"].iloc[0] == 154
    assert out["pnl"].iloc[0] == pytest.approx(100 * (0.30 - 0.03) - 4 * 0.65)  # fees both ways


def test_a_debit_spread_in_the_money_at_expiry_is_worth_its_width(
    market: tuple[pd.DataFrame, list[date]],
) -> None:
    stock, days = market
    ch = chain_for(stock, days[12])
    paths = sd.paths_for(ch, 0, 30, [("debit", None, 1.0)])
    cfg = sd.Config(structure="debit", width=1.0, take_profit=None, leg_cost=0.0, fee=0.0)
    t = sd.evaluate(paths, cfg)
    settle = ch.settle()
    for _, row in t.iterrows():
        lo = min(row["long_strike"], row["short_strike"])
        inside = min(max(settle - lo, 0.0), 1.0)
        worth = inside if row["call"] else 1.0 - inside
        assert row["settle"] == pytest.approx(worth)
        assert row["pnl"] == pytest.approx(100 * (worth - row["premium"]))


def test_each_rule_picks_its_side(market: tuple[pd.DataFrame, list[date]]) -> None:
    stock, days = market
    u = underlying(stock)
    books = sd.make_books(u, [chain_for(stock, d) for d in days[1:30]])
    book = books[0]
    trades = sd.evaluate(book.paths, sd.Config())
    trend = sd.select(trades, book.sides, sd.Config(signal="trend"))
    assert len(trend)
    assert (trend["side"] == trend["trend"]).all()
    fade = sd.select(trades, book.sides, sd.Config(signal="fade"))
    assert (fade["side"] == -fade["trend"]).all()
    assert (sd.select(trades, book.sides, sd.Config(signal="bear"))["side"] == -1).all()
    gap = sd.select(trades, book.sides, sd.Config(signal="gap"))
    f = u.features()
    for _, row in gap.iterrows():
        assert row["side"] == np.sign(
            f.loc[row["session"], "session_open"] - f.loc[row["session"], "prev_close"]
        )
    one = sd.select(trades, book.sides, sd.Config(signal="bull"))
    assert one.groupby("session").size().max() == 1  # one spread a day
    assert len(books[1].paths)  # and the 1DTE book, from the session before each expiry
    assert set(books[1].paths.keys["session"]) <= set(days[:29])


def test_the_study_chooses_on_the_earlier_sessions_and_reports_the_later(
    market: tuple[pd.DataFrame, list[date]],
) -> None:
    stock, days = market
    u = underlying(stock)

    def chains() -> list[sd.Chain]:
        return [chain_for(stock, d) for d in days[1:]]

    out = sd.study({"XYZ": (u, chains)})["underlyings"]["XYZ"]
    zero = out["0DTE"]
    assert zero["sessions"] == len(days) - 1
    assert zero["test_from"] == str(sorted(days[1:])[int((len(days) - 1) * sd.TRAIN)])
    assert set(zero["standard"]["credit"]["signals"]) == set(sd.SIGNALS)
    chosen = zero["chosen"]
    assert chosen["train"]["trades"] + chosen["test"]["trades"] == chosen["all"]["trades"]
    assert set(chosen["controls"]) == {"bull", "bear"}
    assert chosen["deflated"]["trials"] > 100
    costs = list(zero["costs"].values())
    free, dear = costs[0], costs[-1]
    if free.get("trades") and dear.get("trades"):
        assert dear["mean"] < free["mean"]
    assert "10:00" in zero["timing"]
    assert "15 minutes before the close" in out["1DTE"]["timing"]


def test_a_fairly_priced_market_has_no_edge_to_find(
    market: tuple[pd.DataFrame, list[date]],
) -> None:
    """Options priced at the volatility the walk has: before costs, selling a credit spread on
    both sides makes about nothing (within the noise of 48 days); held to expiry, the costs
    take exactly two legs' cents and the two opening fees off each one."""
    stock, days = market
    u = underlying(stock)
    book = sd.make_books(u, [chain_for(stock, d) for d in days[1:]], {0: ((30,), sd.SPECS)})[0]
    free_cfg = sd.Config(take_profit=None, leg_cost=0.0, fee=0.0, min_premium=0.0)
    free = pd.concat([book.run(replace(free_cfg, signal=s)) for s in ("bull", "bear")])
    paid = pd.concat(
        [book.run(replace(free_cfg, signal=s, leg_cost=0.01, fee=0.65)) for s in ("bull", "bear")]
    )
    assert len(free) == len(paid) >= 90
    spread = free["pnl"].std() / math.sqrt(len(free))
    assert abs(free["pnl"].mean()) < 3 * spread
    both = free.merge(paid, on=["session", "side"], suffixes=("", "_paid"))
    assert (both["pnl"] - both["pnl_paid"]).to_numpy() == pytest.approx(2 * 0.01 * 100 + 2 * 0.65)


def test_the_config_says_what_it_trades() -> None:
    cfg = sd.Config()
    assert cfg.entry_minutes == 30
    assert sd.Config(dte=1).entry_minutes == -15
    assert "10:00" in cfg.describe()
    assert "15 minutes before the close" in sd.Config(dte=1).describe()
    with pytest.raises(ValueError, match="flat"):
        sd.Config(flat="10:00")
    with pytest.raises(ValueError, match="signal"):
        replace(cfg, signal="moon")
