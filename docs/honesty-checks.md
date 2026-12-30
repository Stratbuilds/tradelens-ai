# Backtest honesty checks (Day 9)

`src/honesty.py` sits on top of the Day 8 backtest engine and asks:
*should anyone believe this result?* It never tunes parameters, never
picks a winner, and never calls a backtest "proven".

## The checks

1. **Chronological split** (default 60/40). The same stated config runs
   on the earlier segment and the later segment, in time order — never
   shuffled, because shuffling a time series leaks the future into the
   past. The later segment gets indicator warm-up from the bars just
   before it (past data, so no lookahead) but only trades *entering*
   inside it count. Profitable early + unprofitable later raises
   `out_of_sample_collapse` (severe): that is what overfitting or a
   changed market looks like.
2. **Walk-forward folds** (default 3). Successive later test windows
   with expanding history, same config every fold. Nothing is fitted
   on the history — the EMA rule has no fitted parameters, and this
   module refuses to invent a fitting step just to look sophisticated.
   Inconsistent folds are flagged, not averaged away.
3. **Trade-count warnings.** Under 10 trades = severe ("an anecdote,
   not evidence"); under 30 = warn. Thresholds are stated a priori in
   `HonestyThresholds`, not chosen after seeing results.
4. **Concentration warnings.** If one trade supplied over 50% of gross
   profit (or the top 3 over 80%), the result rests on luck-sized
   foundations. Costs eating over 30% of gross profit is flagged too:
   small changes in assumed brokerage/slippage could flip the sign.
5. **Uncertainty shown, not hidden.** Win rate carries a Wilson 95%
   interval (1 win from 1 trade is "100%" with an interval of roughly
   21–100% — that width is the honest part). Expectancy per trade
   carries a normal-approximation interval; if it includes zero, the
   trades do not establish that the rule makes money after costs.
6. **Parameter sensitivity, reported whole.** Nearby EMA pairs are
   replayed and *every* combination is reported (grid capped at 25 —
   a robustness check, not a search). If only a narrow peak is
   profitable while neighbours lose, that is an overfitting red flag.
   There is deliberately no "best" in the output: choosing the best
   row afterwards would be optimisation on the same data and would
   invalidate the out-of-sample checks above.

## Verdict

`evidence_strength` is one of `insufficient`, `weak`, or `moderate` —
capped at moderate by design. One symbol, assumed costs/fills,
unadjusted prices (splits/dividends distort them), and survivorship
bias in any present-day universe mean a single backtest can never be
strong evidence, and no backtest proves future performance.

## Sample run (plumbing check only)

On the 60 invented `DEMO` bars (labelled sample, `--fast 5 --slow 20`
only so the machinery runs):

```bash
python -m src.honesty data/sample_prices_tidy.csv --symbol DEMO \
    --fast 5 --slow 20
```

The audit returns `insufficient`: 1 trade, net INR 2,915.05 after
INR 95.29 costs, win rate 100% with a 20.65–100% Wilson interval,
no out-of-sample trades, and only 1 of 8 nearby EMA pairs profitable
(median net INR 0). That is the module working as intended — the
Day 8 headline number, correctly, is not believed.
