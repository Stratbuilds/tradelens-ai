# Backtest engine v1 (Day 8)

`src/backtest.py` replays one fully stated rule over end-of-day bars for
one symbol: long only, one position at a time, no leverage.

## The rule

- **Enter** when the fast EMA crosses above the slow EMA at a day's close
  (default EMA 20/50, from the Day 5 indicators module).
- **Exit** when the fast EMA crosses below the slow EMA at a day's close.
- Optional fixed stop-loss / target (percent from the entry fill) and an
  optional maximum holding period in bars.
- Position size is a fixed fraction of current equity (default 25%),
  rounded down to whole shares and never more than cash after costs.

This rule is a *test harness*, not a recommendation. Nothing here says an
EMA crossover makes money; the engine exists so any rule's replay is
charged real costs and denied lookahead before anyone believes it.

## Honesty mechanics

1. **No lookahead.** A signal from day T's close fills at day T+1's open,
   never on the signal bar. A test proves signals are prefix-invariant:
   appending future bars never changes an earlier signal.
2. **Costs on every fill.** Brokerage (percent, optional INR cap), a
   bundled other-charges percent, an optional flat fee per order, and
   adverse slippage in basis points (buys fill higher, sells lower).
   Defaults (0.03% brokerage capped at INR 20, 0.10% other charges,
   5 bps slippage) are **illustrative assumptions, not a quote from any
   broker and not current statutory rates**. Set them to your broker's
   actual charges before reading anything into a result. Every trade
   reports gross P&L, net P&L, and total costs (charges + slippage drag)
   separately, so the cost bite is always visible.
3. **Pessimistic intrabar fills.** Daily bars don't reveal whether the
   high or low came first, so if one bar touches both stop and target,
   the stop fills first. If a bar gaps open beyond the stop, the fill is
   the open — a stop-loss does not guarantee its price.
4. **End of data** force-closes an open position at the last close minus
   slippage and costs (`exit_reason: end_of_data`), so statistics never
   silently omit the open trade.
5. **No optimisation.** There is deliberately no parameter search.
   Trying many EMA pairs and reporting the best is how backtests lie.
   Day 9 adds walk-forward splits and overfitting red flags; until then,
   treat any single-run number as weak evidence, especially with few
   trades. CAGR is only reported for periods of a year or more —
   annualising a few weeks would manufacture a big number from noise.
6. **Skipped signals are counted.** If a signal cannot be sized (price
   too high for the budget) it is recorded as skipped, not silently
   dropped or filled with imaginary fractional shares.

## Known limitations

- Prices from the Day 3 pipeline are **unadjusted**: splits, bonuses and
  dividends create artificial jumps that can fake signals and P&L.
- Using today's liquid universe for past periods carries **survivorship
  bias** (companies that later failed or were delisted are missing).
- Daily bars hide the intraday path; stop/target fills are conventions,
  stated above, not observed executions.
- One symbol, long only, no corporate actions, no taxes on profits, no
  interest on idle cash. A backtest cannot prove future performance.

## Sample run (plumbing check only)

The repo's 60 invented `DEMO` bars (`data/sample_prices_tidy.csv`,
labelled sample) are too short to warm up EMA 20/50 and cross, so the
demo uses shorter periods purely so the machinery runs end to end —
not a parameter recommendation:

```bash
python -m src.backtest data/sample_prices_tidy.csv --symbol DEMO \
    --capital 100000 --fast 5 --slow 20
python -m src.backtest data/sample_prices_tidy.csv --symbol DEMO \
    --capital 100000 --fast 5 --slow 20 \
    --trades-csv outputs/backtest_trades.csv \
    --equity-csv outputs/backtest_equity.csv
```

Result on the invented data: 1 trade (signal 2026-09-11, entry next open
2026-09-14, force-closed at end of data), gross INR 3,010.35, total
costs INR 95.29, net INR 2,915.05 on INR 1,00,000. One invented trade
with a "100% win rate" proves nothing about any strategy — it only
proves entries, costs, the equity curve and the summary arithmetic run.
That is exactly the kind of number this project refuses to dress up.
