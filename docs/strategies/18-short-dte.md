# Strategy 18: 0DTE and 1DTE vertical spreads on SPY and QQQ

- Family: short-dated options, defined risk (two-leg verticals), either direction
- Sources: for the premium a seller collects, the volatility risk premium (index options have
  usually been priced above the volatility that followed; see strategy 10); for the morning's
  direction, Gao, Han, Li and Zhou, "Market Intraday Momentum" (Journal of Financial Economics,
  2018), where SPY's first half hour predicted its last; for a warning, Beckmeyer, Branger and
  Gayda, "Retail Traders Love 0DTE Options... But Should They?" (working paper, 2023), which
  found retail buyers of 0DTE S&P 500 options lost money on average once the spread was paid.
  Citations from general knowledge; check the details against the sources.
- Code: [`library/short_dte.py`](../../strategies/src/tp_strategies/library/short_dte.py)
  (`tp-backtest research short-dte`; research only)
- Stage: 1 (research backtest)

## Economic rationale

A spread that expires today or tomorrow is mostly a bet on how far the index gets by the close,
against what the options priced in. Selling one (a credit spread) collects premium for standing
on the other side of hedgers and lottery-ticket buyers: it wins most days, a little each time,
and gives it back on the day the market runs through the short strike. Buying one (a debit
spread) is the opposite bet, cheap and usually lost, paying when a move carries. The long leg
caps the loss either way, which is what makes these tradable in a small account.

Which side to be on is the open question. "Bullish and bearish markets" can mean the regime
(the index above or below its 50- or 200-day average), or the day itself (the morning's trend,
the overnight gap, the first candle against the EMA). The study tests each against the two
controls, always bullish and always bearish: in a market that rose through most of 2024 and
2025, always bullish is a hard bar, and a rule that picks the side is worth something only if
it beats it on the sessions it didn't see.

## Rules

| | |
|---|---|
| Data | Alpaca's 5-minute option bars (trades) for every SPY and QQQ contract within 4% of the money, over each expiry's last two sessions (`tp-data options intraday`, from February 2024); the underlying's 5-minute bars (`tp-data bars intraday`) |
| Entry | 0DTE: 10:00 on the expiry day. 1DTE: 15 minutes before the close (15:45) the session before |
| Direction | one of the rules below, from what was known at the entry |
| Bullish | put credit spread (sell the put whose delta is nearest 0.20, buy one $2 lower) or call debit spread (buy the call nearest the spot, sell one $2 higher) |
| Bearish | call credit spread (sell the 0.20-delta call, buy one $2 higher) or put debit spread (buy the put nearest the spot, sell one $2 lower) |
| Strikes | The spot is the underlying's last 5-minute close before the entry; each contract's delta comes from the implied volatility of its last trade (Black-Scholes, to the expiry's close). A contract without a trade in the last half hour isn't chosen |
| Fills | Each leg at the entry bar's first trade (else its last trade before), $0.01 a share worse, each way; $0.65 a contract each way (Fidelity's); `--leg-cost`, `--fee` |
| Take profit | 50% of the most the spread can make, checked on each 5-minute close, filled at the next bar |
| Stop | Optional: a loss of the credit (credit spreads: buying back at twice the credit) or half the debit (debit spreads) |
| Flat | Held to expiry and settled at intrinsic value on the underlying's last 5-minute close (no fee), or closed at 15:50 on the expiry day; for 1DTE also 10:00 the next morning |
| Size | One spread (one contract a leg), at most one a day per underlying and DTE |
| Skipped | Spreads worth under $0.05 a share after costs, or that can't make or lose anything |

Results are in dollars for one spread, and R: the P&L over the most the spread could lose
(the width less the credit, or the debit, plus the opening fees). The Sharpe ratio is of the
daily R, a day without a trade counting as nothing.

## Direction rules

| Rule | Bullish when | Known at the entry because |
|---|---|---|
| `trend` | the spot is above the session's open | 0DTE: the first half hour; 1DTE: the day so far |
| `fade` | below it (the opposite bet) | same |
| `gap` | the session opened above the previous close | the open |
| `ema` | the first 5-minute candle closed above the 12 EMA of 5-minute closes (strategy 15) | 9:35 |
| `ma50`, `ma200` | the previous close was above its 50- or 200-day average | the previous close |
| `bull`, `bear` | always, never (the controls) | |

## The study

For each underlying and for 0DTE and 1DTE, on the later 40% of the sessions (the test) after
everything chosen has been chosen on the earlier 60%:

| Section | What it answers |
|---|---|
| The standard credit and debit spreads under each rule | Does any rule pick the side better than always bullish or always bearish? |
| Chosen on the training sessions | The best of 768 combinations (1,152 for 1DTE): 12 spreads (credit at 0.10, 0.20, 0.30 delta, or debit; $1, $2 or $5 wide) × take profit or not × stop or not × when to be flat × 8 rules, by training Sharpe with at least 30 trades. How it does on the test, beside the same spread always bullish and always bearish |
| Deflated Sharpe | How likely the chosen one's training Sharpe beats the best a search of that size finds by luck (Bailey and López de Prado) |
| Costs | The choice at $0, $0.01, $0.02 and $0.05 a leg |
| Entry time | 0DTE from 9:45 to 14:00; 1DTE 15, 30 and 60 minutes before the close |
| By year and by the VIX | Whether it holds across 2024, 2025 and 2026, and in calm and stressed markets (the VIX at the previous close) |

## How to run

```bash
uv run tp-data bars intraday --symbols SPY,QQQ --days 750 --resume   # 5-minute bars, 3 years
uv run tp-data macro backfill                                        # the VIX (the by-VIX table)
uv run tp-data options intraday        # SPY and QQQ option bars from Feb 2024 (~30 min the first time)
uv run tp-backtest research short-dte                  # the study; kept in reports/research/
uv run tp-backtest research short-dte --underlyings SPY --leg-cost 0.02   # SPY alone, dearer fills
```

`tp-data options intraday` only fetches expiries it hasn't stored, so run it again now and then
to add the latest.

## What to check (fill in from your run)

| Underlying | DTE | Rule | Trades | Won | Mean $ | Sharpe | Max drawdown $ |
|---|---|---|---|---|---|---|---|
| SPY | 0 | chosen, test | _from your run_ | | | | |
| SPY | 0 | always bullish, test | | | | | |
| SPY | 1 | chosen, test | | | | | |
| QQQ | 0 | chosen, test | | | | | |
| QQQ | 1 | chosen, test | | | | | |

Read the worst trade and the drawdown before the win rate: a credit spread that wins 85% of the
days can still lose money, one maximum loss taking ten or more days of gains.

## Before trading it

- **Fills are trades, not quotes.** Alpaca's option history is trades (bars); a close can sit
  anywhere inside the spread. SPY's near-the-money 0DTE contracts are a cent or two wide most of
  the day, so $0.01 a leg is about half the spread; a two-leg order at the mid often doesn't
  fill. Rerun with `--leg-cost 0.02` before believing a small edge, and expect QQQ to be a
  little wider than SPY.
- **Assignment and pin risk.** SPY and QQQ options are American and settle in shares. A spread
  held to the close with the short strike in the money is assigned 100 shares a contract over
  the weekend or overnight, and one that finishes between the strikes leaves shares that the long
  leg no longer covers. The backtest settles at intrinsic value; closing by 15:50 avoids the
  problem and the `15:50` exit shows what that costs.
- **The account.** Fidelity needs options approval for spreads, and a margin account for credit
  spreads (check your account's options level). In a margin account under $25,000, closing a
  0DTE spread the day it was opened is a day trade: four in five business days and the pattern
  day trader rule restricts the account. A spread left to expire isn't a day trade; a 1DTE
  spread held overnight isn't one either.
- **One spread's worst day.** A $2-wide credit spread can lose about $180 a contract. Size so
  that several maximum losses in a row are survivable.
- **Paper first.** Fidelity is read-only here; nothing places an order on it. Alpaca's paper
  account takes multi-leg option orders, which is where a runner would start.

## Known failure regimes

- **Trend days against the position**: a credit spread on the wrong side of a day that runs
  2% loses the full width by the afternoon; the stop only caps it if the market trades through
  the level rather than gapping.
- **Volatility spikes** (the VIX above 30, event days: CPI, FOMC, jobs reports): premiums are
  richer, and so are the moves; the by-VIX table shows which wins.
- **Quiet, grinding markets for debit spreads**: time decay takes most of the premium by
  midday.
- **Short history**: Alpaca's option bars begin in February 2024, so the test is a little over a
  year of sessions. A rule chosen on that is a hypothesis, not a finding.

## Promotion notes

Needs intraday execution: a runner that reads the 10:00 (or 15:45) bars, picks the strikes, and
places the two legs as one multi-leg order on Alpaca paper, with the exits managed on 5-minute
closes. Build it only if the study's choice beats both controls on the test sessions at
$0.02 a leg, holds in each year, and keeps a drawdown the account can carry; then the 60-day
paper gate before anything else.
