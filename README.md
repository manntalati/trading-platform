# trading-platform

A personal trading research and execution platform: a research stack (data, backtesting,
strategies, options analytics), a human-in-the-loop decision-support bot, and the platform that
runs it (message bus, Kubernetes, observability). The full plan is in
[`docs/project-plan.md`](docs/project-plan.md).

**Ground rules:** the bot proposes and a human decides; paper before real money; hard risk caps
live outside strategy code; backtests are hypotheses, not evidence.

**Setting it up:** [docs/setup.md](docs/setup.md) lists every key, one-time download and
schedule in order; `uv run tp-doctor` checks your machine against it and prints the command for
whatever is missing.

## Layout

```
libs/core/         tp_core        shared library: config, data storage + validation, metrics, portfolio
libs/trading/      tp_trading     strategy contract, event-driven backtester, simulated execution
services/ingest/   tp_ingest      data jobs and vendor adapters
services/broker/   tp_broker      read-only brokerage sync (Fidelity via SnapTrade, Alpaca, demo)
services/api/      tp_api         dashboard API: REST + live WebSocket
services/risk/     tp_risk        pre-trade risk limits, kill switch, drawdown monitor (tp-risk)
services/paper/    tp_paper       paper trading on Alpaca's paper account (tp-paper)
apps/dashboard/                   dashboard web app (React + TypeScript + Vite)
strategies/        tp_strategies  strategy library (tp-backtest), research versions, ideas
research/          tp_research    Phase 0 exercises; notebooks/ holds jupytext .py notebooks
infra/                            deployment (systemd/cron now; Docker, k3s, Terraform later)
docs/                             plan, ADRs (docs/decisions), Phase 0 notes (docs/phase0)
```

It's a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/): one lockfile, one
virtualenv, each package importable from the others. See
[ADR 0001](docs/decisions/0001-monorepo-layout.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you).

```bash
make sync            # uv sync --locked: all packages + dev tools into .venv
make check           # ruff lint + format check, mypy --strict, pytest (what CI runs)
make sync-research   # optional: jupyterlab, jupytext, yfinance, matplotlib, statsmodels
```

## Market data

Daily bars for the 50-symbol universe in `config/universes.toml` come from Alpaca into a local
Parquet lake (`data/`, git-ignored), with explicit split/dividend adjustment and validation on
every load. Details: [docs/data.md](docs/data.md).

```bash
cp .env.example .env                      # add Alpaca *paper* keys
uv run tp-data check                      # verify keys + connectivity
uv run tp-data bars backfill --years 5    # one-off history
uv run tp-data bars daily                 # what the scheduler runs each weekday evening
uv run tp-data bars backfill --source fake --years 1   # try it all without keys
uv run tp-data options snapshot           # today's option chains for the [options] universe
```

Scheduling (systemd timers or cron) is in [infra/](infra/README.md).

## Portfolio

Your Fidelity account, read-only through SnapTrade, measured against SPY, QQQ and 60/40.
Setup and caveats: [docs/portfolio.md](docs/portfolio.md).

```bash
uv run tp-broker link                     # one-time: connect Fidelity (read-only)
uv run tp-broker sync                     # snapshot holdings + transactions
uv run tp-broker show                     # print the latest portfolio
uv run tp-broker check                    # trades missing? compares SnapTrade with the lake
uv run tp-broker sync --source fake       # demo portfolio, no keys needed
uv run tp-ideas                           # rules-based research ideas, with the numbers behind each
uv run tp-recs show                       # the latest stored options ideas (new ones starred)
uv run tp-recs scorecard                  # how past recommendations have done since
uv run tp-journal take XYZ                # check the gates, then write down that you took an idea
uv run tp-journal review                  # what you took and passed on, and how it went
uv run tp-jobs status                     # the job scheduler: each job's last run and next window
uv run tp-models monitor                  # the ML strategies' models: retrain if due, drift, live accuracy
```

`tp-api` runs a job scheduler while it's up: the data jobs in their windows on the exchange
calendar (catching up after the computer slept) and new recommendations whenever new data lands.
On a Mac, `make mac-agent` keeps it running from login ([docs/setup.md](docs/setup.md#6-schedules)).

How the ideas are generated: [docs/ideas.md](docs/ideas.md). Options research (swing, LEAPS
and premium-selling ideas with the contract each would use, the smile and skew, and what to do
with the options you hold): [docs/research.md](docs/research.md). Your own tickers go in
`config/universes.local.toml` (git-ignored). Testing options strategies:
[docs/options-backtesting.md](docs/options-backtesting.md).

## Dashboard

A FastAPI service with live prices over WebSocket, serving a React dashboard: portfolio and what
you're up or down (options included), every position's statistics (options with live quotes,
greeks, odds and scenarios) and a Claude chat about each ([docs/positions.md](docs/positions.md)),
every trade (yours and the paper bot's) with its P&L, how you trade (win rate, typical return,
how long you hold calls and shares), options ideas refreshed as data lands with a track record of
how past ones did, paper trading, benchmarks, ideas, strategies, options and system health. `tp-api` rebuilds the
UI when its source changed. Details: [docs/dashboard.md](docs/dashboard.md).

```bash
make web-install web-build                # once: build the UI (needs Node 22+)
uv run tp-api --quotes fake               # http://127.0.0.1:8000 (API docs at /docs)
```

UI development (hot reload): [apps/dashboard/README.md](apps/dashboard/README.md).

## Research and strategies

Strategies live in `strategies/` with a written spec in [`docs/strategies/`](docs/strategies/)
before any code; notebooks in [`research/`](research/README.md) run them against the lake.
Library strategies implement one contract that both backtests and paper-trades
([docs/backtesting.md](docs/backtesting.md), [ADR 0003](docs/decisions/0003-strategy-contract.md)):

```bash
uv run tp-backtest list
uv run tp-backtest run ma-timing --start 2018-01-01      # tear sheet vs SPY; saved under data/reports/backtests
uv run tp-backtest validate --all                       # the plan's backtest gate before paper trading
uv run tp-backtest research vrp                         # vectorized research backtests: pairs, vrp, orb
uv run tp-backtest regime ts-momentum                   # switched off in stressed markets, or not
uv run tp-backtest search                               # 41 rule sets, guarded against overfitting
```

Every order passes the plan's pre-trade limits (`config/risk.toml`), which strategies cannot see
or change: position, sector and gross caps, daily loss limit, stale data, liquidity, no shorts,
plus a kill switch and a per-strategy drawdown limit. See [docs/risk.md](docs/risk.md).

The first six paper-trade (`config/paper.toml`); by the plan each is an experiment until it
passes the backtest gate (`tp-backtest validate`, shown under Paper trading in the dashboard).
7 to 9 run on the same engine and can be added to the paper book once validated; 10 and 11 are
research backtests (`tp-backtest research vrp|orb`) until the paper bot can place option and
intraday orders. 12 and 13 are machine-learning strategies ([docs/ml.md](docs/ml.md)). 12 takes
strategy 5's signals, filtered by a model trained on their past outcomes. 13 is strategy 3's
portfolio, ranked by a model instead of by 12-1 momentum.

| # | Strategy | Spec |
|---|---|---|
| 1 | 10-month MA timing (Faber) | [01-ma-timing.md](docs/strategies/01-ma-timing.md) |
| 2 | Time-series momentum (Moskowitz, Ooi, Pedersen) | [02-ts-momentum.md](docs/strategies/02-ts-momentum.md) |
| 3 | Cross-sectional momentum 12-1 (Jegadeesh, Titman) | [03-xs-momentum.md](docs/strategies/03-xs-momentum.md) |
| 4 | Dual momentum (Antonacci) | [04-dual-momentum.md](docs/strategies/04-dual-momentum.md) |
| 5 | RSI(2) mean reversion (Connors, Alvarez) | [05-rsi2.md](docs/strategies/05-rsi2.md) |
| 6 | Leveraged ETF momentum rotation, daily (high risk by design) | [06-leveraged-momentum.md](docs/strategies/06-leveraged-momentum.md) |
| 7 | Pairs trading on cointegration (long-only engine version; long/short in research) | [07-pairs.md](docs/strategies/07-pairs.md) |
| 8 | Factor portfolios: value, quality, low volatility | [08-factors.md](docs/strategies/08-factors.md) |
| 9 | Post-earnings-announcement drift (SUE) | [09-pead.md](docs/strategies/09-pead.md) |
| 10 | Volatility risk premium: buy-write and put-write (research) | [10-vrp.md](docs/strategies/10-vrp.md) |
| 11 | Opening-range breakout on 5-minute bars (research) | [11-orb.md](docs/strategies/11-orb.md) |
| 12 | RSI(2) with a meta-labeling filter (machine learning) | [12-rsi2-meta.md](docs/strategies/12-rsi2-meta.md) |
| 13 | Cross-sectional ranking model, top large caps (machine learning) | [13-ml-rank.md](docs/strategies/13-ml-rank.md) |
| 14 | Timing by a rule bred by the grammar search | [14-rule-timing.md](docs/strategies/14-rule-timing.md) |
| 15 | The first 5-minute candle against the 12 EMA, and which tickers to day trade it on (research) | [15-open-ema.md](docs/strategies/15-open-ema.md) |
| 17 | IBS mean reversion on QQQ (Pagonidis): hold one session after a close near the day's low | [17-ibs.md](docs/strategies/17-ibs.md) |
| 18 | 0DTE and 1DTE vertical spreads on SPY and QQQ, bullish or bearish, on real 5-minute option bars (research) | [18-short-dte.md](docs/strategies/18-short-dte.md) |

## Machine learning

Point-in-time features, triple-barrier and rule-based labels, purged cross-validation,
volatility forecasts, regimes and experiment tracking with MLflow ([docs/ml.md](docs/ml.md)):

```bash
uv run tp-ml features                                   # versioned feature set in the lake
uv run tp-ml meta                                       # evaluate the RSI(2) meta-labeling filter
uv run tp-ml rank                                       # cross-sectional ranking vs 12-1 momentum
uv run tp-ml vol                                        # volatility forecasts (GARCH, HAR) vs the VIX
uv run tp-ml regime                                     # market regimes (hidden Markov model)
uv run tp-ml runs                                       # what's been tried; tp-ml ui for MLflow
```

Where the project stands against the plan, and what's next: [docs/progress.md](docs/progress.md).

## Paper trading

A bot trades the library strategies on Alpaca's **paper** account, unattended: after each close
it runs every strategy, risk-checks the orders and queues them; before the next open it sends
them as market-on-open orders; then it records the fills and reconciles with the broker. Each
strategy has its own capital sleeve (`config/paper.toml`) and its progress toward the plan's
paper gate (60 trading days, 30 trades) is tracked on the dashboard, where you can also veto a
queued order or stop everything. Nothing can trade a live account. See
[docs/paper-trading.md](docs/paper-trading.md).

```bash
uv run tp-paper bot                       # runs the daily cycle; or the tp-paper-bot service
uv run tp-paper status                    # add --broker fake to try it offline
```

## Branches

Work lands on feature branches named `step<phase>/<feature>`, one feature per branch, e.g.
`step0/monorepo-scaffold`. The phase number matches the roadmap in the project plan.

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`, `mypy` and
`pytest` on every push and pull request, after a `uv sync --locked` that fails if `uv.lock` is
stale.
