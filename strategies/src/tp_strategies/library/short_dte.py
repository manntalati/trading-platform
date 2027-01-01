"""Strategy 18: 0DTE and 1DTE vertical spreads on SPY and QQQ, bullish or bearish.

Spec: docs/strategies/18-short-dte.md. Each day the rule picks a direction, then opens one
two-leg spread on the contracts that expire that day (0DTE, at 10:00 New York) or the next
session (1DTE, 15 minutes before the close):

    bullish   a put credit spread (sell the put nearest ``short_delta``, buy one ``width``
              lower) or a call debit spread (buy the call at the money, sell one higher)
    bearish   a call credit spread (sell the call nearest ``short_delta``, buy one higher) or
              a put debit spread (buy the put at the money, sell one lower)

A research backtest on real 5-minute option bars (``tp_core.option_intraday``; Alpaca has
them from February 2024) and the underlying's 5-minute bars (``tp_core.intraday``):

- **No look-ahead.** The direction and the strikes come from the bars that closed before the
  entry (the short strike's delta from the implied volatility of its last trade, the spot from
  the underlying's last 5-minute close); the legs fill at the entry bar's first trade, or their
  last trade before it when they didn't trade in it.
- **Costs.** Bars are trades, not quotes: each leg pays ``leg_cost`` a share over its trade
  price each way (half a spread of a cent or two on SPY's near-the-money contracts), and each
  contract ``fee`` each way (Fidelity's $0.65). Settlement costs nothing.
- **Exits**, the first that comes: a take profit at a share of the most the spread can make,
  a stop at a loss of some multiple of the premium (both checked on each 5-minute close from
  the legs' last trades, filled at the next bar), a forced exit (15:50 on the expiry day, or
  10:00 the next morning for 1DTE), else held to expiry and settled at its intrinsic value on
  the underlying's last 5-minute close. Physical settlement, early assignment and pin risk are
  not modelled: closing before the bell is how a trader avoids them, and the forced exits show
  what that costs.
- **The direction** (``SIGNALS``): the morning's trend (the spot against the session's open),
  its opposite, the overnight gap, the first 5-minute candle against the 12 EMA (strategy 15),
  the previous close against its 50- and 200-day averages (the market's regime), and the two
  controls, always bullish and always bearish. A rule that picks the side is worth something
  only if it beats both controls.

``study`` runs the standard spreads under every direction rule, chooses the structure, strikes
and exits on the earlier ``TRAIN`` share of the sessions and reports them on the rest, and
shows the choice at other costs, entry times, by year and by the VIX.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np
import pandas as pd

from tp_core import option_intraday
from tp_core.bars import load_bars
from tp_core.calendar import NEW_YORK, previous_session, session_close
from tp_core.greeks import greeks_array, implied_vol_array
from tp_core.intraday import load_intraday
from tp_core.macro import load_macro
from tp_core.significance import deflated_sharpe
from tp_core.storage import Lake

Arr = np.ndarray[Any, np.dtype[np.float64]]
SLOTS = 78  # 5-minute bars in a full session
OPEN = time(9, 30)
YEAR_SECONDS = 365 * 24 * 3600
SIGNALS = ("trend", "fade", "gap", "ema", "ma50", "ma200", "bull", "bear")
CONTROLS = ("bull", "bear")
DELTAS = (0.10, 0.20, 0.30)  # the short strike of a credit spread
WIDTHS = (1.0, 2.0, 5.0)  # dollars between the strikes
STOPS = {"credit": 1.0, "debit": 0.5}  # the stop's loss, in multiples of the premium
MAX_AGE = 6  # bars: a strike whose last trade is older than half an hour isn't chosen
TRAIN = 0.6
MIN_TRADES = 30
ENTRY_TIMES = {0: (15, 30, 90, 150, 210, 270), 1: (-15, -30, -60)}  # minutes after the open
EMA_SPAN = 12


@dataclass(frozen=True)
class Config:
    dte: int = 0  # 0: opened on the expiry day; 1: the session before it
    entry: int | None = None  # minutes after the open (negative: before the close); see below
    structure: str = "credit"  # "credit" or "debit"
    short_delta: float = 0.20  # credit: the short strike's delta (absolute)
    width: float = 2.0  # dollars between the strikes
    signal: str = "trend"  # one of SIGNALS
    take_profit: float | None = 0.5  # share of the most the spread can make
    stop: bool = False  # out at a loss of STOPS[structure] times the premium
    flat: str = "settle"  # "settle" (held to expiry), "15:50" (the expiry day), "10:00" (1DTE)
    leg_cost: float = 0.01  # dollars a share per leg, each way, over the trade price
    fee: float = 0.65  # dollars per contract, each way
    min_premium: float = 0.05  # a share: thinner spreads are skipped

    def __post_init__(self) -> None:
        if self.dte not in (0, 1):
            raise ValueError("dte is 0 or 1")
        if self.structure not in STOPS:
            raise ValueError("structure is credit or debit")
        if self.signal not in SIGNALS:
            raise ValueError(f"signal is one of {', '.join(SIGNALS)}")
        if self.flat not in ("settle", "15:50", "10:00") or (
            self.flat == "10:00" and self.dte != 1
        ):
            raise ValueError("flat is settle or 15:50 (or 10:00 the next morning, for 1DTE)")
        if self.width <= 0 or not 0 < self.short_delta < 0.5:
            raise ValueError("the width is positive and the short delta between 0 and 0.5")

    @property
    def entry_minutes(self) -> int:
        """10:00 for 0DTE, 15 minutes before the close for 1DTE, unless given."""
        return self.entry if self.entry is not None else (30 if self.dte == 0 else -15)

    @property
    def spec(self) -> tuple[str, float | None, float]:
        return (self.structure, self.short_delta if self.structure == "credit" else None,
                self.width)  # fmt: skip

    def describe(self, direction: bool = True) -> str:
        when = _when(self.entry_minutes)
        legs = (f"sell the {self.short_delta:.2f}-delta, buy ${self.width:g} further out"
                if self.structure == "credit" else
                f"buy at the money, sell ${self.width:g} further out")  # fmt: skip
        exits = []
        if self.take_profit is not None:
            exits.append(f"take {self.take_profit:.0%} of the most it can make")
        if self.stop:
            exits.append(f"stop at {STOPS[self.structure]:g}x the premium lost")
        exits.append({"settle": "else held to expiry", "15:50": "else out at 15:50",
                      "10:00": "else out at 10:00 the next morning"}[self.flat])  # fmt: skip
        side = f"direction: {self.signal}; " if direction else ""
        return (
            f"{self.dte}DTE {self.structure} spread at {when} ({legs}); {side}"
            f"{', '.join(exits)}; ${self.leg_cost:g} a leg each way, ${self.fee:g} a contract"
        )


def _when(minutes: int) -> str:
    if minutes < 0:
        return f"{-minutes} minutes before the close"
    t = datetime.combine(date(2000, 1, 3), OPEN) + timedelta(minutes=minutes)
    return f"{t:%H:%M}"


# -- the data ---------------------------------------------------------------------------------


@dataclass
class Underlying:
    """What the direction rules read, all known before the entry: the 5-minute bars, the daily
    bars (raw), and the VIX (optional)."""

    symbol: str
    stock: pd.DataFrame  # tp_core.intraday.load_intraday: timestamp, session, open ... close
    daily: pd.DataFrame  # index session: open, close (raw)
    vix: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # by date
    _features: pd.DataFrame | None = None

    def features(self) -> pd.DataFrame:
        """Per session: the open, the previous close, the first candle against the EMA, the
        previous close against its 50- and 200-day averages, and the previous VIX close."""
        if self._features is not None:
            return self._features
        daily = self.daily.sort_index()
        close = daily["close"].astype(float)
        out = pd.DataFrame(index=daily.index)
        out["prev_close"] = close.shift(1)
        for n in (50, 200):  # +1 above the average at the previous close, -1 below
            above = (close - close.rolling(n).mean()).apply(np.sign)
            out[f"ma{n}"] = above.shift(1)
        stock = self.stock.sort_values("timestamp")
        if len(stock):
            ema = stock["close"].astype(float).ewm(span=EMA_SPAN, adjust=False).mean()
            first = stock.assign(ema=ema.to_numpy()).groupby("session").head(1).set_index("session")
            out["ema"] = (first["close"] - first["ema"]).apply(np.sign).reindex(out.index)
            out["session_open"] = first["open"].reindex(out.index)
        else:
            out["ema"] = np.nan
            out["session_open"] = daily["open"]
        out["gap"] = (daily["open"].astype(float) - out["prev_close"]).apply(np.sign)
        if len(self.vix):
            vix = self.vix.sort_index()
            vix.index = pd.Index([pd.Timestamp(d).date() for d in vix.index])
            known = vix.reindex(sorted(set(vix.index) | set(out.index))).ffill().shift(1)
            out["vix"] = known.reindex(out.index)
        else:
            out["vix"] = np.nan
        self._features = out
        return out


def load_underlying(lake: Lake, symbol: str) -> Underlying:
    """``symbol``'s 5-minute and daily bars, and the VIX when it's been downloaded."""
    stock = load_intraday(lake, [symbol])
    try:
        bars = load_bars(lake, [symbol])
    except KeyError:
        bars = pd.DataFrame(columns=["session", "open", "close"])
    daily = bars.set_index("session")[["open", "close"]].astype(float)
    macro = load_macro(lake)
    vix = macro["VIXCLS"].dropna() if "VIXCLS" in macro.columns else pd.Series(dtype=float)
    return Underlying(symbol, stock, daily, vix)


def lake_chains(lake: Lake, u: Underlying) -> Callable[[], Iterator[Chain]]:
    """The stored expiries of ``u`` as chains, read one at a time each time it's called."""
    by_day = dict(iter(u.stock.groupby("session"))) if len(u.stock) else {}

    def chains() -> Iterator[Chain]:
        for expiry in sorted(option_intraday.stored_expiries(lake, u.symbol)):
            pair = [by_day[d] for d in (previous_session(expiry), expiry) if d in by_day]
            if not pair:
                continue
            options = option_intraday.load_expiry(lake, u.symbol, expiry)
            ch = chain_from_bars(u.symbol, expiry, options, pd.concat(pair, ignore_index=True))
            if ch is not None:
                yield ch

    return chains


@dataclass
class Chain:
    """One expiry's contracts on a grid of 5-minute slots: the session before the expiry
    (slots 0 to 77) and the expiry day (78 to 155)."""

    underlying: str
    expiry: date
    days: tuple[date, date]  # the session before, the expiry day
    spot: Arr  # the underlying's close in each slot (NaN: no bar)
    spot_open: Arr
    strike: Arr  # per contract
    call: np.ndarray[Any, np.dtype[np.bool_]]
    mark: Arr  # contracts x slots: the last trade so far (NaN before the first)
    fill: Arr  # the price a market order got in the slot: its first trade, else the last before
    age: Arr  # slots since the last trade
    last: tuple[int, int]  # each session's last slot (an early close ends sooner)

    def slot(self, day: int, minutes: int) -> int:
        """The slot ``minutes`` after the open of ``days[day]`` (negative: before its close)."""
        if minutes < 0:
            close = session_close(self.days[day])
            local = close.astimezone(NEW_YORK)
            minutes = (local.hour * 60 + local.minute - 9 * 60 - 30) + minutes
        return day * SLOTS + minutes // 5

    def at(self, slot: int) -> datetime:
        day = self.days[slot // SLOTS]
        start = datetime.combine(day, OPEN, tzinfo=NEW_YORK)
        return start + timedelta(minutes=5 * (slot % SLOTS))

    def settle(self) -> float:
        """The underlying's last 5-minute close on the expiry day."""
        day = self.spot[SLOTS:]
        ok = day[~np.isnan(day)]
        return float(ok[-1]) if len(ok) else math.nan


def chain_from_bars(
    underlying: str, expiry: date, options: pd.DataFrame, stock: pd.DataFrame
) -> Chain | None:
    """``options``: ``tp_core.option_intraday.load_expiry``; ``stock``: the underlying's
    5-minute bars (at least the expiry's two sessions). None without both sessions' bars."""
    if options.empty or stock.empty or expiry not in set(stock["session"]):
        return None
    pair = (previous_session(expiry), expiry)

    def slots(frame: pd.DataFrame) -> np.ndarray[Any, np.dtype[np.int64]]:
        local = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(NEW_YORK)
        within = ((local.dt.hour * 60 + local.dt.minute - 9 * 60 - 30) // 5).to_numpy()
        day = np.where(frame["session"].to_numpy() == expiry, 1, 0)
        ok = frame["session"].isin(pair).to_numpy() & (within >= 0) & (within < SLOTS)
        return np.where(ok, day * SLOTS + within, -1).astype(np.int64)

    width = 2 * SLOTS
    st = stock[stock["session"].isin(pair)]
    s_slot = slots(st)
    spot = np.full(width, np.nan)
    spot_open = np.full(width, np.nan)
    keep = s_slot >= 0
    spot[s_slot[keep]] = st["close"].to_numpy(dtype=float)[keep]
    spot_open[s_slot[keep]] = st["open"].to_numpy(dtype=float)[keep]

    opt = options[options["session"].isin(pair)]
    o_slot = slots(opt)
    opt = opt[o_slot >= 0]
    o_slot = o_slot[o_slot >= 0]
    terms = opt.drop_duplicates("contract").sort_values(["right", "strike"])
    if terms.empty:
        return None
    row = pd.Series(np.arange(len(terms)), index=terms["contract"].to_numpy())
    r = row.reindex(opt["contract"].to_numpy()).to_numpy()
    close = np.full((len(terms), width), np.nan)
    first = np.full((len(terms), width), np.nan)
    close[r, o_slot] = opt["close"].to_numpy(dtype=float)
    first[r, o_slot] = opt["open"].to_numpy(dtype=float)
    traded = ~np.isnan(close)
    idx = np.where(traded, np.arange(width), -1)
    last_seen = np.maximum.accumulate(idx, axis=1)
    mark = np.where(last_seen >= 0, np.take_along_axis(close, np.maximum(last_seen, 0), 1), np.nan)
    prev = np.concatenate([np.full((len(terms), 1), np.nan), mark[:, :-1]], axis=1)
    fill = np.where(traded, first, prev)
    age = np.where(last_seen >= 0, np.arange(width) - last_seen, np.inf).astype(float)
    ends = []
    for k, day in enumerate(pair):
        local = session_close(day).astimezone(NEW_YORK)
        ends.append(k * SLOTS + (local.hour * 60 + local.minute - 9 * 60 - 30) // 5 - 1)
    return Chain(
        underlying=underlying,
        expiry=expiry,
        days=pair,
        spot=spot,
        spot_open=spot_open,
        strike=terms["strike"].to_numpy(dtype=float),
        call=(terms["right"] == "C").to_numpy(),
        mark=mark,
        fill=fill,
        age=age,
        last=(ends[0], ends[1]),
    )


# -- the spreads ------------------------------------------------------------------------------


@dataclass
class Paths:
    """Every spread a day could have opened (each side, structure, strike and width): who it
    is (``keys``), and its value a share (long legs less short, from the legs' last trades)
    in every slot, as a mark and as a fill."""

    keys: pd.DataFrame
    value: Arr  # paths x slots
    fill: Arr
    width_slots: int = 2 * SLOTS

    def __len__(self) -> int:
        return len(self.keys)

    @staticmethod
    def concat(parts: Sequence[Paths]) -> Paths:
        parts = [p for p in parts if len(p)]
        if not parts:
            return Paths(pd.DataFrame(columns=PATH_KEYS), np.empty((0, 2 * SLOTS)),
                         np.empty((0, 2 * SLOTS)))  # fmt: skip
        return Paths(
            pd.concat([p.keys for p in parts], ignore_index=True),
            np.vstack([p.value for p in parts]),
            np.vstack([p.fill for p in parts]),
        )


PATH_KEYS = [
    "underlying", "expiry", "session", "dte", "entry", "side", "structure", "delta", "width",
    "long_strike", "short_strike", "call", "spot", "entry_slot", "last_slot", "flat_1550",
    "flat_1000", "settle", "trend",
]  # fmt: skip
SPECS: tuple[tuple[str, float | None, float], ...] = (
    *(("credit", d, w) for d in DELTAS for w in WIDTHS),
    *(("debit", None, w) for w in WIDTHS),
)


def paths_for(
    chain: Chain,
    dte: int,
    entry: int,
    specs: Iterable[tuple[str, float | None, float]] = SPECS,
    rate: float = 0.04,
) -> Paths:
    """The spreads ``chain`` could have opened ``dte`` sessions before it expires, ``entry``
    minutes after the open (negative: before the close): strikes from the slot before."""
    day = 1 - dte
    slot = chain.slot(day, entry)
    if slot <= day * SLOTS or slot > chain.last[day]:
        return Paths.concat([])
    spot = chain.spot[slot - 1]
    session_open = chain.spot_open[day * SLOTS]
    if not (spot > 0) or not (session_open > 0):
        return Paths.concat([])
    years = (session_close(chain.expiry) - chain.at(slot)).total_seconds() / YEAR_SECONDS
    marks = chain.mark[:, slot - 1]
    fresh = (chain.age[:, slot - 1] <= MAX_AGE) & (marks > 0)
    vol = implied_vol_array(np.where(fresh, marks, np.nan), spot, chain.strike, years, chain.call,
                            rate)  # fmt: skip
    delta = greeks_array(spot, chain.strike, years, vol, chain.call, rate)["delta"]
    settle = chain.settle()
    rows: list[dict[str, Any]] = []
    values: list[Arr] = []
    fills: list[Arr] = []
    for side, (structure, target, width) in itertools.product((1, -1), specs):
        call = (side > 0) == (structure == "debit")  # bull: call debit or put credit
        mine = (chain.call == call) & fresh
        if structure == "credit":
            otm = mine & ((chain.strike < spot) if not call else (chain.strike > spot))
            if not otm.any():
                continue
            known = otm & np.isfinite(delta)
            gap = np.where(known, np.abs(np.abs(np.nan_to_num(delta)) - (target or 0.0)), np.inf)
            short_i = int(np.argmin(gap))
            if not math.isfinite(gap[short_i]):
                continue
            short_k = chain.strike[short_i]
            long_k = short_k + width if call else short_k - width
        else:
            if not mine.any():
                continue
            gap = np.where(mine, np.abs(chain.strike - spot), np.inf)
            long_i = int(np.argmin(gap))
            long_k = chain.strike[long_i]
            short_k = long_k + width if call else long_k - width
        li = _find(chain, long_k, call)
        si = _find(chain, short_k, call)
        if li is None or si is None or not (fresh[li] and fresh[si]):
            continue
        lo, hi = (-width, 0.0) if structure == "credit" else (0.0, width)
        values.append(np.clip(chain.mark[li] - chain.mark[si], lo, hi))
        fills.append(np.clip(chain.fill[li] - chain.fill[si], lo, hi))
        k_long, k_short = (long_k, short_k)
        intrinsic = (max(settle - k_long, 0) - max(settle - k_short, 0) if call
                     else max(k_long - settle, 0) - max(k_short - settle, 0))  # fmt: skip
        rows.append({
            "underlying": chain.underlying, "expiry": chain.expiry, "session": chain.days[day],
            "dte": dte, "entry": entry, "side": side, "structure": structure, "delta": target,
            "width": width, "long_strike": k_long, "short_strike": k_short, "call": call,
            "spot": spot, "entry_slot": slot, "last_slot": chain.last[1],
            "flat_1550": chain.slot(1, -10), "flat_1000": SLOTS + 6, "settle": intrinsic,
            "trend": float(np.sign(spot - session_open)),
        })  # fmt: skip
    if not rows:
        return Paths.concat([])
    return Paths(pd.DataFrame(rows, columns=PATH_KEYS), np.vstack(values), np.vstack(fills))


def _find(chain: Chain, strike: float, call: bool) -> int | None:
    hit = np.flatnonzero((np.abs(chain.strike - strike) < 1e-6) & (chain.call == call))
    return int(hit[0]) if len(hit) else None


# -- exits and costs --------------------------------------------------------------------------


def evaluate(paths: Paths, cfg: Config) -> pd.DataFrame:
    """Each path's trade under ``cfg``'s exits and costs (the path's own structure and width):
    ``pnl`` in dollars for one spread, ``r`` (on the most it could lose), and how it ended.
    Paths whose premium is under ``min_premium``, or that can't make or lose anything after
    costs, are dropped."""
    k = paths.keys
    n = len(k)
    if not n:
        return k.assign(pnl=[], r=[], reason=[], exit_slot=[])
    c = cfg.leg_cost
    v0 = paths.fill[np.arange(n), k["entry_slot"].to_numpy(dtype=int)]
    paid = v0 + 2 * c  # a share: positive for a debit, negative for a credit received
    credit = (k["structure"] == "credit").to_numpy()
    width = k["width"].to_numpy(dtype=float)
    premium = np.where(credit, -paid, paid)
    max_profit = np.where(credit, premium, width - premium)
    max_loss = np.where(credit, width - premium, premium)
    slots = np.arange(paths.value.shape[1])
    start = k["entry_slot"].to_numpy(dtype=int)[:, None]
    forced = None if cfg.flat == "settle" else ("flat_1550" if cfg.flat == "15:50" else "flat_1000")
    end = (k[forced] if forced else k["last_slot"]).to_numpy(dtype=int)[:, None]
    gain = paths.value - paid[:, None]
    hit = np.zeros_like(gain, dtype=bool)
    with np.errstate(invalid="ignore"):
        if cfg.take_profit is not None:
            hit |= gain >= cfg.take_profit * max_profit[:, None] - 1e-9
        if cfg.stop:
            stop = np.where(credit, STOPS["credit"], STOPS["debit"])
            hit |= -gain >= (stop * premium)[:, None] - 1e-9
    hit &= (slots >= start) & (slots < end)
    triggered = hit.any(axis=1)
    first = np.where(triggered, hit.argmax(axis=1), 0)
    rows = np.arange(n)
    exit_slot = np.where(triggered, first + 1, end[:, 0])
    out_value = paths.fill[rows, np.minimum(exit_slot, paths.fill.shape[1] - 1)]
    closed = triggered | (forced is not None)
    out_value = np.where(closed, out_value - 2 * c, k["settle"].to_numpy(dtype=float))
    contracts_each_way = 2
    fees = cfg.fee * contracts_each_way * (1 + closed.astype(float))
    pnl = 100 * (out_value - paid) - fees
    risk = 100 * max_loss + cfg.fee * contracts_each_way
    gained = gain[rows, np.minimum(first, gain.shape[1] - 1)]
    reason = np.where(
        triggered,
        np.where(gained >= 0, "target", "stop"),
        "flat" if forced else "expiry",
    )
    ok = (premium >= cfg.min_premium) & (max_profit > 0) & (max_loss > 0) & np.isfinite(pnl)
    out = k.assign(premium=premium, pnl=pnl, r=pnl / np.where(risk > 0, risk, np.nan),
                   reason=reason, exit_slot=exit_slot)  # fmt: skip
    kept: pd.DataFrame = out[ok].reset_index(drop=True)
    return kept


def directions(u: Underlying, sessions: Iterable[date]) -> pd.DataFrame:
    """The side (+1 bullish, -1 bearish, 0 none) each rule but the morning's trend picks for
    each session (the trend and its fade depend on the entry time: each path carries it)."""
    f = u.features()
    days = pd.Index(sorted(set(sessions)))
    out = pd.DataFrame(index=days)
    for name in ("gap", "ema", "ma50", "ma200"):
        out[name] = f[name].reindex(days).fillna(0.0).to_numpy()
    out["bull"], out["bear"] = 1.0, -1.0
    out["vix"] = f["vix"].reindex(days).to_numpy()
    return out


def select(trades: pd.DataFrame, sides: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The trades ``cfg`` would have made: its spread, on the side its direction rule picked."""
    structure, delta, width = cfg.spec
    mine = (trades["structure"] == structure) & np.isclose(trades["width"], width)
    if structure == "credit":
        mine &= np.isclose(trades["delta"].astype(float), delta or 0.0)
    t = trades[mine & (trades["entry"] == cfg.entry_minutes)]
    if cfg.signal in ("trend", "fade"):
        want = t["trend"].to_numpy(dtype=float) * (1 if cfg.signal == "trend" else -1)
    else:
        want = sides[cfg.signal].reindex(t["session"]).to_numpy(dtype=float)
    picked: pd.DataFrame = t[(t["side"] == want) & (want != 0)].reset_index(drop=True)
    return picked


# -- how it did -------------------------------------------------------------------------------


def stats(trades: pd.DataFrame, days: Sequence[Any]) -> dict[str, Any]:
    """Per trade (count, bullish share, winners, mean and median dollars a spread, mean return
    on the risk, worst trade, profit factor, how they ended) and for the book (one spread a
    day: total dollars, maximum drawdown in dollars; Sharpe of the daily return on risk, a day
    without a trade counting as nothing)."""
    n_days = len(set(days))
    if trades.empty:
        return {"trades": 0, "sessions": n_days}
    pnl = trades["pnl"].to_numpy(dtype=float)
    daily = _daily(trades, days)
    curve = np.cumsum(pnl[np.argsort(trades["session"].to_numpy(), kind="stable")])
    sd = float(daily.std())
    won, lost = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    reasons = trades["reason"].value_counts(normalize=True)
    return {
        "trades": len(trades),
        "sessions": n_days,
        "bullish": float((trades["side"] > 0).mean()),
        "win_rate": float((pnl > 0).mean()),
        "mean": float(pnl.mean()),
        "median": float(np.median(pnl)),
        "mean_r": float(trades["r"].mean()),
        "worst": float(pnl.min()),
        "total": float(pnl.sum()),
        "max_drawdown": float((curve - np.maximum.accumulate(np.r_[0.0, curve])[1:]).min()),
        "profit_factor": float(won / lost) if lost > 0 else None,
        "sharpe": float(daily.mean() / sd * math.sqrt(252)) if sd > 0 else None,
        "premium": float(trades["premium"].mean()),
        "ended": {str(k): float(v) for k, v in reasons.items()},
    }


def _daily(trades: pd.DataFrame, days: Sequence[Any]) -> pd.Series:
    """The return on risk each session (one spread a day; no trade: 0)."""
    per_day = trades.groupby("session")["r"].sum()
    return per_day.reindex(pd.Index(sorted(set(days))), fill_value=0.0).astype(float)


@dataclass
class Book:
    """Every path of one underlying and DTE, the directions, the sessions and the split."""

    underlying: str
    dte: int
    paths: Paths
    sides: pd.DataFrame
    days: list[date]
    cut: date

    def part(self, which: str) -> list[date]:
        if which == "train":
            return [d for d in self.days if d < self.cut]
        if which == "test":
            return [d for d in self.days if d >= self.cut]
        return list(self.days)

    def run(self, cfg: Config) -> pd.DataFrame:
        return select(evaluate(self.paths, cfg), self.sides, cfg)

    def parts(self, cfg: Config, trades: pd.DataFrame | None = None) -> dict[str, Any]:
        t = self.run(cfg) if trades is None else trades
        early = t["session"] < self.cut
        return {
            "all": stats(t, self.days),
            "train": stats(t[early], self.part("train")),
            "test": stats(t[~early], self.part("test")),
        }


Plan = Mapping[int, tuple[Sequence[int], Sequence[tuple[str, float | None, float]]]]
DEFAULT_PLAN: Plan = {0: ((30,), SPECS), 1: ((-15,), SPECS)}


def make_books(
    u: Underlying, chains: Iterable[Chain], plan: Plan = DEFAULT_PLAN
) -> dict[int, Book]:
    """One pass over the chains: for each DTE in ``plan``, the paths of its spreads at each of
    its entry times, and the split of its sessions."""
    parts: dict[int, list[Paths]] = {dte: [] for dte in plan}
    for ch in chains:
        for dte, (times, specs) in plan.items():
            parts[dte].extend(paths_for(ch, dte, e, specs) for e in times)
    books = {}
    for dte, mine in parts.items():
        paths = Paths.concat(mine)
        days = sorted(set(paths.keys["session"])) if len(paths) else []
        cut = days[int(len(days) * TRAIN)] if len(days) > 1 else (days[0] if days else date.min)
        books[dte] = Book(u.symbol, dte, paths, directions(u, days), days, cut)
    return books


def grid(dte: int) -> Iterator[Config]:
    """Every structure, strike, width, exit and direction the choice is made among."""
    flats = ("settle", "15:50") + (("10:00",) if dte == 1 else ())
    for (structure, delta, width), tp, stop, flat, signal in itertools.product(
        SPECS, (None, 0.5), (False, True), flats, SIGNALS
    ):
        yield Config(dte=dte, structure=structure, short_delta=delta or 0.20, width=width,
                     take_profit=tp, stop=stop, flat=flat, signal=signal)  # fmt: skip


def choose(book: Book, base: Config) -> tuple[Config, list[float]]:
    """The combination in ``grid`` with the best Sharpe on the training sessions (with at least
    ``MIN_TRADES`` trades), at ``base``'s costs, and every combination's training Sharpe (for
    the deflated Sharpe). ``base`` itself when none has that many trades."""
    train = book.part("train")
    cache: dict[tuple[Any, ...], pd.DataFrame] = {}
    best, best_sharpe = base, -math.inf
    sharpes: list[float] = []
    for trial in grid(book.dte):
        trial = replace(trial, leg_cost=base.leg_cost, fee=base.fee, min_premium=base.min_premium)
        key = (trial.take_profit, trial.stop, trial.flat)
        if key not in cache:
            cache[key] = evaluate(book.paths, trial)
        t = select(cache[key], book.sides, trial)
        st = stats(t[t["session"] < book.cut], train)
        sharpe = st.get("sharpe")
        if sharpe is not None:
            sharpes.append(sharpe)
        if st["trades"] >= MIN_TRADES and (sharpe or -math.inf) > best_sharpe:
            best, best_sharpe = trial, sharpe or -math.inf
    return best, sharpes


def _vix_bucket(v: float) -> str:
    if math.isnan(v):
        return "unknown"
    return "under 15" if v < 15 else "15-20" if v < 20 else "20-30" if v < 30 else "30+"


def study_book(book: Book, base: Config | None = None) -> tuple[dict[str, Any], Config | None]:
    """One underlying and DTE: the standard spreads under each direction rule, the choice made
    on the training sessions and how it did after, and the choice at other costs, by year and
    by the VIX (entry times come from ``timing``)."""
    base = base or Config(dte=book.dte)
    out: dict[str, Any] = {
        "underlying": book.underlying,
        "dte": book.dte,
        "sessions": len(book.days),
        "start": str(book.days[0]) if book.days else None,
        "end": str(book.days[-1]) if book.days else None,
        "test_from": str(book.cut),
    }
    if not book.days:
        return out, None
    standard = {
        "credit": replace(base, structure="credit", short_delta=0.20, width=2.0),
        "debit": replace(base, structure="debit", width=2.0),
    }
    out["standard"] = {
        name: {"config": cfg.describe(direction=False),
               "signals": {s: book.parts(replace(cfg, signal=s)) for s in SIGNALS}}
        for name, cfg in standard.items()
    }  # fmt: skip
    chosen, sharpes = choose(book, base)
    trades = book.run(chosen)
    out["chosen"] = {"config": chosen.describe(), "fields": asdict(chosen),
                     "fallback": chosen is base, **book.parts(chosen, trades)}  # fmt: skip
    controls = {s: book.parts(replace(chosen, signal=s))["test"] for s in CONTROLS}
    out["chosen"]["controls"] = controls
    if len(trades) >= 2:
        early = trades[trades["session"] < book.cut]
        dsr = deflated_sharpe(_daily(early, book.part("train")), sharpes)
        out["chosen"]["deflated"] = {
            "trials": dsr.trials,
            "train_sharpe": dsr.sharpe,
            "threshold": dsr.threshold,
            "probability": dsr.probability,
        }
    out["costs"] = {
        f"${leg:g} a leg, ${fee:g} a contract": book.parts(replace(chosen, leg_cost=leg, fee=fee))[
            "test"
        ]
        for leg, fee in ((0.0, 0.0), (0.01, 0.65), (0.02, 0.65), (0.05, 0.65))
    }
    year = pd.to_datetime(trades["session"]).dt.year if len(trades) else pd.Series(dtype=int)
    out["by_year"] = {
        str(y): stats(trades[year == y], [d for d in book.days if d.year == y])
        for y in sorted(year.unique())
    }
    vix = book.sides["vix"]
    bucket = {d: _vix_bucket(float(vix.get(d, math.nan))) for d in book.days}
    tb = trades["session"].map(bucket) if len(trades) else pd.Series(dtype=str)
    out["by_vix"] = {
        b: stats(trades[tb == b], [d for d in book.days if bucket[d] == b])
        for b in ("under 15", "15-20", "20-30", "30+", "unknown")
        if any(v == b for v in bucket.values())
    }
    return out, chosen


def timing(book: Book, cfg: Config) -> dict[str, Any]:
    """``cfg`` at each entry time ``book`` has paths for, on the test sessions."""
    entries = sorted(set(book.paths.keys["entry"])) if len(book.paths) else []
    return {_when(e): book.parts(replace(cfg, entry=e))["test"] for e in entries}


def study(
    underlyings: Mapping[str, tuple[Underlying, Callable[[], Iterable[Chain]]]],
    base: Config | None = None,
) -> dict[str, Any]:
    """Every underlying at 0DTE and 1DTE: ``study_book``, then the chosen spread at other entry
    times. ``chains()`` reads the expiries afresh each pass (they don't all fit in memory)."""
    out: dict[str, Any] = {"underlyings": {}}
    for symbol, (u, chains) in underlyings.items():
        books = make_books(u, chains())
        mine: dict[str, Any] = {}
        chosen: dict[int, Config] = {}
        for dte, book in books.items():
            cfg = replace(base, dte=dte, entry=None, flat="settle") if base else Config(dte=dte)
            mine[f"{dte}DTE"], pick = study_book(book, cfg)
            if pick is not None:
                chosen[dte] = pick
        if chosen:
            plan = {dte: (ENTRY_TIMES[dte], [c.spec]) for dte, c in chosen.items()}
            for dte, book in make_books(u, chains(), plan).items():
                mine[f"{dte}DTE"]["timing"] = timing(book, chosen[dte])
        out["underlyings"][symbol] = mine
    return out
