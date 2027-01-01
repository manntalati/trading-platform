"""Source protocols.

Each method returns a plain DataFrame with the columns listed below, so jobs, tests and future
vendors (Massive/Polygon, IBKR, Databento) are interchangeable.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Protocol

import pandas as pd

BAR_COLUMNS = (
    "symbol",
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trade_count",
    "vwap",
)

CORPORATE_ACTION_COLUMNS = (
    "id",
    "symbol",
    "action_type",
    "ex_date",
    "process_date",
    "record_date",
    "payable_date",
    "new_rate",
    "old_rate",
    "rate",
    "special",
    "foreign",
)


class BarsSource(Protocol):
    name: str
    feed: str

    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> pd.DataFrame:
        """Unadjusted daily bars for sessions in ``[start, end]``; columns ``BAR_COLUMNS``.

        ``timestamp`` is tz-aware UTC.
        """
        ...


class CorporateActionsSource(Protocol):
    def corporate_actions(self, symbols: Sequence[str], start: date, end: date) -> pd.DataFrame:
        """Splits, reverse splits, stock and cash dividends with ex-dates in ``[start, end]``.

        Columns ``CORPORATE_ACTION_COLUMNS``; ``action_type`` is one of
        ``tp_core.schemas.CORPORATE_ACTION_TYPES``.
        """
        ...


class IntradaySource(Protocol):
    name: str
    feed: str

    def intraday_bars(
        self, symbols: Sequence[str], start: date, end: date, minutes: int = 5
    ) -> pd.DataFrame:
        """Unadjusted ``minutes``-minute bars for sessions in ``[start, end]``; columns
        ``BAR_COLUMNS``, ``timestamp`` the bar's start (tz-aware UTC)."""
        ...


class MarketDataSource(BarsSource, CorporateActionsSource, Protocol):
    """Everything the bars jobs need."""


UNDERLYING_COLUMNS = (
    "symbol", "price", "bid", "ask", "quote_at", "trade_at",
    "day_open", "day_high", "day_low", "day_volume", "day_at", "prev_close",
)  # fmt: skip

OPTION_QUOTE_COLUMNS = (
    "contract",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "quote_at",
    "last_price",
    "last_size",
    "trade_at",
    "implied_volatility",
    "delta",
    "gamma",
    "theta",
    "vega",
    "rho",
)

OPTION_CONTRACT_COLUMNS = (
    "contract",
    "style",
    "open_interest",
    "open_interest_date",
    "close_price",
    "close_price_date",
)


StrikeRange = tuple[float, float]  # lowest and highest strike, in dollars


class OptionsSource(Protocol):
    name: str
    options_feed: str

    def underlying_snapshots(self, symbols: Sequence[str]) -> pd.DataFrame:
        """Latest trade and quote per underlying, and the session so far (open, high, low,
        volume) with the previous close; columns ``UNDERLYING_COLUMNS``."""
        ...

    def option_chain(
        self, underlying: str, *, expiration_lte: date, strikes: StrikeRange | None = None
    ) -> pd.DataFrame:
        """Latest quote, trade, IV and greeks per contract (strikes within ``strikes``, in
        dollars, when given); columns ``OPTION_QUOTE_COLUMNS``."""
        ...

    def option_contracts(
        self, underlying: str, *, expiration_lte: date, strikes: StrikeRange | None = None
    ) -> pd.DataFrame:
        """Contract reference data incl. open interest; columns ``OPTION_CONTRACT_COLUMNS``."""
        ...


LISTED_COLUMNS = ("contract", "expiration", "strike", "right")
OPTION_BAR_COLUMNS = (
    "contract",
    "session",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trade_count",
    "vwap",
)


class OptionHistorySource(Protocol):
    """Past option contracts and their daily bars (``tp-data options history``)."""

    def listed_contracts(
        self, underlying: str, *, right: str, expiration: tuple[date, date], strikes: StrikeRange
    ) -> pd.DataFrame:
        """Every contract of one side (``right``: C or P) of ``underlying``, expired or not,
        expiring within ``expiration`` with a strike within ``strikes``; ``LISTED_COLUMNS``."""
        ...

    def option_bars(self, contracts: Sequence[str], start: date, end: date) -> pd.DataFrame:
        """Daily bars of ``contracts`` (at most 100) from ``start`` to ``end``;
        ``OPTION_BAR_COLUMNS``. Sessions without a trade have no bar."""
        ...


OPTION_INTRADAY_COLUMNS = (
    "contract",
    "timestamp",  # the bar's start, UTC
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trade_count",
    "vwap",
)


class OptionIntradaySource(Protocol):
    """Past short-dated contracts and their intraday bars (``tp-data options intraday``)."""

    def listed_contracts(
        self, underlying: str, *, right: str, expiration: tuple[date, date], strikes: StrikeRange
    ) -> pd.DataFrame:
        """As ``OptionHistorySource.listed_contracts``."""
        ...

    def option_intraday_bars(
        self, contracts: Sequence[str], start: date, end: date, minutes: int = 5
    ) -> pd.DataFrame:
        """``minutes``-minute bars of ``contracts`` (at most 100) over the sessions from
        ``start`` to ``end``; ``OPTION_INTRADAY_COLUMNS``. An interval without a trade has
        no bar."""
        ...


class FullSource(MarketDataSource, OptionsSource, IntradaySource, Protocol):
    """Bars, corporate actions and options from one vendor (Alpaca and the fake both are)."""


NEWS_COLUMNS = ("id", "created_at", "headline", "summary", "source", "url", "symbols")


class NewsSource(Protocol):
    name: str

    def news(self, symbols: Sequence[str], start: datetime, end: datetime) -> pd.DataFrame:
        """Headlines tagged with any of ``symbols`` published in ``[start, end]``: NEWS_COLUMNS,
        ``symbols`` comma-separated, ``created_at`` UTC."""
        ...
