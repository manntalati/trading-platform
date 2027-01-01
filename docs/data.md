# Market data

How daily bars get from Alpaca into research code, and the rules they're held to. Commands assume
you're in the repo root with `.env` filled in (see `.env.example`).

## Quick reference

```bash
uv run tp-data check                       # keys, connectivity, clock
uv run tp-data bars backfill --years 5     # one-off: 5y of bars + corporate actions
uv run tp-data bars daily                  # scheduled: latest sessions (+ new symbols)
uv run tp-data bars rebuild                # re-derive clean/ from raw/ (no network)
uv run tp-data bars backfill --source fake # the whole pipeline on synthetic data, no keys
uv run tp-data options snapshot            # today's chains: [options] universe + holdings
uv run tp-data options morning             # SPY/QQQ/IWM chains at ~09:45 (research data)
uv run tp-data options derive              # implied volatility, skew and dealer gamma per day
uv run tp-data macro backfill               # one-off: VIX and Treasury yields from FRED since 1990
uv run tp-data macro daily                  # scheduled: the last 30 days
uv run tp-data fundamentals                 # SEC filings: company facts and earnings dates
uv run tp-data bars intraday --symbols SPY,QQQ --days 250  # 5-minute bars for intraday research
uv run tp-data bars intraday --universe options --days 1000 --resume  # years of a whole universe
uv run tp-data news fetch                   # the last 3 days of headlines (Alpaca's news feed)
uv run tp-data news score                   # Claude scores the unscored ones (ANTHROPIC_API_KEY)
uv run tp-data news show XYZ                # a ticker's recent headlines and scores
```

```python
from tp_core.bars import close_matrix, load_bars
from tp_core.storage import Lake

bars = load_bars(Lake(Path("data")), ["SPY", "QQQ"], start=date(2020, 1, 1))
closes = close_matrix(bars)  # adjusted closes, one column per symbol
```

## Lake layout

```
data/
  raw/                                  immutable: written once per run, never modified
    alpaca/stock_bars_1d/ingest_date=YYYY-MM-DD/run-<run id>.parquet
    alpaca/corporate_actions/ingest_date=YYYY-MM-DD/run-<run id>.parquet
    alpaca/option_chain_snapshots/snapshot_date=YYYY-MM-DD/underlying=<SYM>/run-<run id>.parquet
    fred/macro_1d/ingest_date=YYYY-MM-DD/run-<run id>.parquet
    alpaca/stock_bars_5m/ingest_date=YYYY-MM-DD/run-<run id>.parquet
    sec/company_facts/ingest_date=YYYY-MM-DD/run-<run id>.parquet
    sec/earnings_events/ingest_date=YYYY-MM-DD/run-<run id>.parquet
  clean/                                derived: rebuilt from raw/ on every run
    stock_bars_1d/symbol=<SYM>/part.parquet
    stock_bars_1d_quarantine/part.parquet
    macro_1d/part.parquet
    stock_bars_5m/symbol=<SYM>/part.parquet
    option_iv_daily/part.parquet        30-day IV, skew, call-minus-put IV per underlying per day
    dealer_gamma_daily/part.parquet     dealer gamma (GEX), flip level, OI strikes (unvalidated)
    sec_facts/part.parquet
    earnings_events/part.parquet
  reports/validation/stock_bars_1d-<UTC time>.json
  reports/options_snapshot/<date>-<run id>.json
  reports/options_late/<date>-<run id>.json     the 15:45 strategy 16 snapshot
  reports/options_morning/<date>-<run id>.json  the 09:45 SPY/QQQ/IWM snapshot
  reports/macro/<date>.json
  reports/fundamentals/<date>.json
  features/<name>/<version>/part.parquet  derived: ML feature sets (`tp-ml features`, docs/ml.md)
  features/registry.json
  mlflow/mlflow.db, mlflow/artifacts/   ML experiment runs (`tp-ml runs`, `tp-ml ui`)
```

- **Raw is append-only.** Each run writes new files stamped with `ingested_at` and `run_id`.
  When the same `(symbol, session)` appears in several runs, the clean build uses the latest
  run, so vendor corrections flow through while the history of what we were told is kept.
- **Clean is disposable.** `tp-data bars rebuild` regenerates it from raw at any time, so a bug
  in cleaning or adjustment is fixed by fixing the code and rebuilding, never by editing data.
- Raw bars are requested **unadjusted** (`adjustment=raw`); adjustment is done by us (below).
- Schemas are in `libs/core/src/tp_core/schemas.py` and are enforced on every write.
- `data/` is git-ignored. Back it up separately (later: MinIO/S3).

## Clean bars columns

| Column | Meaning |
|---|---|
| `symbol`, `session` | ticker, NYSE trading date |
| `timestamp` | vendor bar time (UTC); for Alpaca daily bars, midnight New York |
| `open` `high` `low` `close` `volume` | as traded (use for order prices, sizes, liquidity) |
| `trade_count`, `vwap` | from the vendor |
| `split_factor`, `div_factor` | backward adjustment factors (1.0 on the latest bar) |
| `adj_open` … `adj_close` | `raw × split_factor × div_factor` (use for returns and signals) |
| `adj_volume` | `volume / split_factor` (share counts comparable across splits) |
| `feed`, `ingested_at`, `run_id` | lineage |

## Adjustment method

Backward, so the latest price equals the traded price, applied per symbol from the stored
corporate actions:

- **Splits** (forward/reverse, ratio `r = new_rate / old_rate`): earlier prices × `1/r`, volume × `r`.
- **Stock dividends** (`k` new shares per share): treated as a split with `r = 1 + k`.
- **Cash dividends** (`D` per share): earlier prices × `1 − D / close_prev`, `close_prev` being the
  raw close on the session before the ex-date. This makes adjusted returns total returns.
- **Point in time:** an action whose ex-date is after the last stored bar is not applied, and
  the corporate-actions fetch never looks past the last completed session.

Not handled yet (they are rare in the current universe but matter for a broad one): spin-offs,
mergers, rights issues, symbol changes, delistings.

## Validation

Every build runs the checks in `tp_core.validate` and writes a JSON report.

| Check | Severity | Action |
|---|---|---|
| `bad_timestamp`: not midnight New York, not an XNYS session, or in the future | error | quarantined |
| `duplicate`: same symbol/session twice within one run | error | quarantined |
| `bad_price`: an OHLC value missing, zero or negative | error | quarantined |
| `ohlc_inconsistent`: low/high don't bracket open/close | error | quarantined |
| `negative_volume` | error | quarantined |
| `zero_volume` | warning | kept |
| `missing_sessions`: NYSE sessions with no bar inside a symbol's history | warning | kept |
| `price_jump`: adjusted close-to-close move > 20% | warning | kept |
| `adjustment`: a corporate action that could not be applied | warning | kept |

A split missing from the corporate-actions feed shows up as a `price_jump` warning on the ex-date,
which is exactly the case the jump check exists for.

## When the daily job fails

1. `journalctl --user -u tp-bars-daily -n 200` for the log; the newest file in
   `data/reports/validation/` for the full list of issues.
2. Exit `2`: configuration (keys, universe file). Fix `.env` / `config/universes.toml`.
3. Exit `1`: some rows were quarantined. Inspect them:
   ```python
   pd.read_parquet("data/clean/stock_bars_1d_quarantine/part.parquet")
   ```
   Cross-check the bar elsewhere (broker chart, Massive/Polygon, Yahoo). Vendor glitches often
   get corrected; the next run re-fetches the last 5 sessions and supersedes the bad row.
4. Never hand-edit files under `raw/`. If a correction is needed, fix the code (or add an
   override mechanism) and `tp-data bars rebuild`.

## Option chain snapshots

Free historical options chains are scarce, so we build our own: every trading day at 15:45 ET
`tp-data options snapshot` stores the chain (expirations up to `max_dte`: 800 days, so LEAPS
are included) for each underlying in the `[options]` section of `config/universes.toml` (about
100 liquid names across sectors), your `[research] symbols` in `config/universes.local.toml`, and
everything you hold (stocks and the underlyings of your options). Strikes are kept within
`strike_window` (50% to 160% of the underlying's price), which is everything the research prices
and keeps a snapshot of the whole list to a few megabytes; the names you hold are stored whole, so
every contract you own is priced. Every options name also gets daily bars. The 30-day implied
volatility of each snapshot is kept in `clean/option_iv_daily` for the options research's IV rank
([research.md](research.md)).

**Which snapshot a row is.** Since 2026-11-05 each row carries `snapshot_kind`: `morning` (~09:45,
`tp-data options morning`, SPY/QQQ/IWM only), `midday` (from 12:30), `close` (15 minutes before
the close), `late` (strategy 16's quick snapshot at the same time), or `before_open` /
`after_close` (a run outside the session, whose quotes are the last session's). Older rows don't
have it; `load_chain_snapshots` works it out from the clock and the `options_late` reports. The
morning snapshot exists so a contract's 15:45 quote can be matched with the next morning's (by
OCC symbol): overnight option decay, and strategy 16's 15:45 entry against the next open. It
doesn't store the underlyings' own snapshots, so nothing that reads today's bar sees it.

**Derived daily tables** (`tp-data options derive`; every snapshot run also brings them up to
date, and the first run backfills them from 2026-10-07, when the snapshots start). Research data
that no idea or filter reads:

- `clean/option_iv_daily` (`tp_core.volatility`): `iv30` from the day's last snapshot, plus
  `put25_iv30`, `call25_iv30` and `skew25` (25-delta put minus 25-delta call IV, ~30 days; the
  put minus the at-the-money IV is `put25_iv30 - iv30`), and `cp_spread` (call minus put IV at
  matched strikes within 10% of the spot, 10 to 60 days out, open-interest weighted; Cremers and
  Weinbaum). The skew and spread come from the last snapshot **during the session**
  (`research_at`): after the close the vendor's IVs use the after-hours stock price against
  16:00's option quotes, which moved QQQ's spread by up to 10 points.
- `clean/dealer_gamma_daily` (`tp_core.gamma`, **unvalidated**): per underlying per New York date,
  from the day's last snapshot, `gamma × open interest × 100 × spot² × 1%` summed in $bn of
  delta hedging per 1% move, **calls counted positive and puts negative. That sign is an
  assumption** ("customers sell calls and buy puts"); who holds what isn't in our data. Also the
  gamma-flip level (where the total, recomputed from IV across ±10% of the spot, crosses zero),
  the strikes with the most call and put open interest (all expirations, and the next 7 days').
  Shown on the dashboard's market panel, marked unvalidated.

Each row is one contract at one moment (`RAW_OPTION_CHAIN_SCHEMA`): OCC symbol plus parsed
`expiration`/`right`/`strike`/`dte`; the underlying's last trade and quote; the option's bid/ask
and sizes, last trade, implied volatility and greeks from the chain snapshot; and open interest
and the previous close from the contracts endpoint (both as of the prior day).

```python
from tp_core.chains import load_chain_snapshots

spy = load_chain_snapshots(Lake(Path("data")), "SPY")
```

Caveats:

- **Free plan = indicative feed.** Alpaca's free options data is an indicative (derived, delayed)
  feed, not OPRA. Good for IV levels, skew and term structure; don't treat quotes as fills.
  `TP_OPTIONS_FEED=opra` switches once on a paid plan.
- Snapshots are stored as-is, without a clean layer yet: a crossed quote (bid > ask) is counted
  in the job report, not removed.
- A missed day can't be backfilled from Alpaca later; that's the point of running it daily.

## Past option prices (for the playbook's backtest)

`tp-recs calibrate` backtests the options playbook on years of daily bars with modeled option
prices ([research.md](research.md#what-to-run)). For its trades since February 2024 (when
Alpaca's daily option bars start), it also lists the contract each would have used, a target
expiry and strike, in `reports/playbook/wanted_contracts.json`. `tp-data options history` then
finds the listed contract nearest each (the nearest expiry within 35 days, then the nearest
strike within 10%, expired contracts included) and fetches its daily bars:

| Path | What |
|---|---|
| `raw/alpaca/option_bars_1d/ingest_date=.../run-*.parquet` | the bars as fetched (immutable) |
| `clean/option_bars_1d/part.parquet` | one row per contract and session: open, high, low, close, volume, trades, VWAP |
| `clean/option_history_contracts/part.parquet` | which contract each request was matched to (none, if nothing was close) |

Only standard contracts are matched: after a split or a special dividend the old contracts are
renamed (`1RIVN…`, `AAPL1…`) and deliver something other than 100 shares, so their prices don't
compare (and the bars endpoint refuses them). Requests already matched are skipped, so after the
first run (a few thousand contracts, 10 to 30 minutes) it only fetches what new signals add; a
contract whose bars request failed is retried on the next run, and a failing batch of 100 is
split until the contract at fault is found, so it can't cost the others their bars. Bars are trades, not quotes: a session with no
trade has no bar, and a close can sit anywhere inside the spread, so the backtest still charges
half a spread each way on them. The scheduler runs it on Saturdays before the calibration.

## Short-dated option bars (for strategy 18)

`tp-data options intraday` fetches the 5-minute bars of SPY's and QQQ's contracts for each expiry
from February 2024 (when Alpaca's option history starts): every contract listed for the expiry
with a strike within 4% (`--band`) of the close two sessions before it, calls and puts, over the
expiry's last two sessions (the 1DTE session before it and the 0DTE day itself). The contracts
endpoint is asked once a month and side; the bars endpoint 100 contracts a request.

| Path | What |
|---|---|
| `raw/alpaca/option_bars_5m/ingest_date=.../run-*.parquet` | the bars as fetched (immutable) |
| `clean/option_bars_5m/underlying=SPY/expiration=YYYY-MM-DD/part.parquet` | one expiry: contract, strike, right, each bar's start (UTC), open, high, low, close, volume, trades, VWAP |
| `clean/option_bars_5m/underlying=SPY/_unlisted.json` | sessions without an expiry (not asked again) |

An expiry already stored is skipped, so after the first run (a few thousand requests, about half
an hour for both) it only adds the sessions since. An expiry whose bars failed is left out and
fetched on the next run. Like the daily option bars these are trades: an interval without a trade
has no bar, and the backtest charges a cent a leg each way over the trade price.

## Macro series (VIX and Treasury yields)

`tp-data macro daily` downloads five daily series and keeps them like the bars: one immutable raw
file per run, `clean/macro_1d` rebuilt with the latest download winning per series and day
(`tp_core.macro`). They're stored under FRED's names, whichever source served them:

| Source | Series | Needs |
|---|---|---|
| FRED's API | all five | a free key in `FRED_API_KEY` ([get one](https://fred.stlouisfed.org/docs/api/api_key.html)); tried first when set |
| Cboe's history files | `VIXCLS`, `VXVCLS` | nothing |
| The Treasury's daily par yield curve | `DGS3MO`, `DGS2`, `DGS10` | nothing |
| FRED's graph download | all five | nothing; often hangs for non-browser clients, so it is the last resort |

Cboe and the Treasury publish these numbers and FRED republishes them, so the values match.
A host that times out or refuses a connection is skipped for the rest of the run. The summary
says which source served each series; `--source fred-api|publishers|fred-csv` forces one.

| Series | What | Used for |
|---|---|---|
| `VIXCLS` | VIX: the S&P 500's 30-day implied volatility | the volatility regime: calm under 15, stressed over 25 |
| `VXVCLS` | the 3-month VIX | VIX / VIX 3-month above 1 (an inverted volatility curve) marks stress |
| `DGS3MO` | 3-month Treasury yield | the risk-free rate in option pricing (falls back to `TP_RISK_FREE_RATE` when missing or more than ten days old) |
| `DGS2`, `DGS10` | 2- and 10-year Treasury yields | the rate regime (10-year rising, steady or falling against its 200-day average, a quarter point either way) and the curve (10-year minus 3-month: inverted under 0, flat under half a point) |

```python
from tp_core.macro import load_macro
from tp_core.regime import market_regimes

macro = load_macro(Lake(Path("data")))  # one column per series, one row per day
regimes = market_regimes(closes, macro=macro)  # trend, volatility (VIX), breadth, rates, curve
```

Each value is the one for that day's close, so a strategy acting at the next open could have
known it; regime breakdowns attribute each day's return to the labels of the day before anyway.
FRED skips some days the exchange trades (and vice versa); values carry forward up to five days.

## Fundamentals (SEC EDGAR)

`tp-data fundamentals` reads two free documents per company from SEC EDGAR for the bars
universe, your research list and your holdings (funds have none): the **company facts** (every
figure tagged in its 10-Q and 10-K filings) and the **submissions** (its list of filings). The
SEC asks every client to say who it is: set `TP_SEC_USER_AGENT` to a name and an email address
in `.env`. Requests are paced under EDGAR's limit of ten a second.

| Kept | From | Used for |
|---|---|---|
| Diluted EPS, net income, revenue, gross profit | each quarter (the fourth is the year less three quarters) | trailing twelve months, P/E, earnings surprises |
| Stockholders' equity, total assets, shares outstanding | each reporting date | book to market, gross profitability, market cap |
| Earnings releases (8-K, item 2.02) | the filings list, with the acceptance time | when results became public |

**Point in time.** Every figure carries the date it was filed, and a figure only counts from
then (`tp_core.fundamentals`, `as_of=`): a backtest can't see a quarter's results before they
were published. A later filing that restates a quarter counts from its own date; the first
publication date is kept as `known`. Results are public at the earnings release when there is
one (a release after the close counts for the next session), else at the 10-Q or 10-K.

```python
from tp_core.fundamentals import load_facts, quarterly, snapshot, sue

facts = load_facts(Lake(Path("data")))
eps = quarterly(facts, "XYZ", "eps_diluted", as_of=date(2024, 6, 30))
surprises = sue(eps)  # Bernard-Thomas standardized unexpected earnings
known = snapshot(facts, ["XYZ", "ABC"], date(2024, 6, 30))  # trailing EPS, equity, assets...
```

EPS is per share as reported: compare it across a split with `split_adjusted_eps` (scales each
quarter by the split factor of the day it was filed). EDGAR has XBRL figures from 2009 on; tags
differ between companies and years (revenue has four common ones), so a company can lack a
concept for some quarters.

## Intraday bars

`tp-data bars intraday` downloads 5-minute bars (`--minutes` for another length) for a few
symbols over the last `--days` sessions, regular hours only (9:30 to 16:00 New York), into
`clean/stock_bars_5m` (`tp_core.intraday.load_intraday`). Prices are raw: fine within a day,
which is what intraday research needs. Run it by hand when you want more history; downloading an
overlapping window again replaces bars rather than duplicating them. Alpaca's intraday history
goes back to 2016.

`--universe options` (or `bars`, or `all` with your research list) takes a whole universe instead
of `--symbols`. A long download goes ten symbols and 60 sessions a request, each piece stored
before the next, so it never holds years of bars for every name in memory; a failed request is
reported and the rest go on, and `--resume` skips the pieces already stored, so running the same
command again finishes an interrupted download. About 100 symbols over four years is roughly 8
million bars and a few minutes of requests.

## News and sentiment

`tp-data news fetch` stores the headlines tagged with the bars universe, your research list and
your holdings from Alpaca's news feed (free with the market data keys) under
`raw/alpaca/news/`. `tp-data news score` has Claude score each one, in batches of 40, from -1
(clearly bad news for the stock of the companies named) to +1 (clearly good), reading only the
headline and the start of its summary. Scores go to `clean/news_sentiment/`. The reply has to
fit a fixed JSON shape, so it always parses, and a batch that fails is retried on the next run.

A headline counts for the session whose close comes after it: published after 16:00 New York
time, or on a weekend or holiday, it belongs to the next session. The ML features
`news_sentiment_5d` and `news_count_5d` ([ml.md](ml.md#features)) are built from that, and
`tp-ml rank --features all` / `tp-ml meta --features all` try them.

The recommendations read each name's last five sessions of headlines
([research.md](research.md#news-in-the-ideas)): Claude's score where it scored them, else a rough
keyword score worked out on the spot ("beats", "raises guidance" count for, "misses",
"downgrade", "probe" against), never stored, so the ML features only ever see Claude's.

Scoring costs API tokens (a few hundred headlines a day: cents with the default model), so the
scheduler only scores with `TP_NEWS_SCORING=on` in `.env`; `TP_NEWS_MODEL` picks the model
(default: `TP_CLAUDE_MODEL`; a Haiku model is plenty for this). Fetching runs either way:
before the open, midday and in the evening on trading days. The history starts when you start
collecting: Alpaca's feed goes back years, so `tp-data news fetch --days 365` gets a year of
headlines to score if you want a longer sample (and a bigger bill).

## Known limitations

- **Survivorship bias.** `config/universes.toml` lists today's large caps. Backtests on it
  overstate returns; don't make cross-sectional claims from it.
- **Free-tier feeds.** Historical SIP is free only for data older than 15 minutes; the daily
  job runs at 18:30 ET so this is never an issue.
- **Alpaca history starts in 2016.** Longer studies (e.g. Faber's 10-month MA) need another
  source for the early years; see the notebooks.
