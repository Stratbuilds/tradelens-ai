# Market context tagger (Day 4)

`src/market_context.py` stamps every paper trade with the market conditions
known **before entry**: Nifty 50 trend + India VIX band. Day 10 analytics
will use these tags to ask "in which conditions did my setups actually work,
in my own journal?" Context describes conditions; it does not explain
trades, cause outcomes, or predict anything.

## The no-lookahead rule

Default mode `prior_close`: a trade entered on date D is tagged from the
most recent index observation **strictly before D** (a Monday entry uses
Friday's close). Using D's own close would leak information that did not
exist at entry into every later claim. Mode `same_day_close` exists for
end-of-day journal review only; its tags carry `lookahead_risk=True` and a
warning, and must never feed a backtest.

If there is no observation before entry the label is `unknown`. If the
latest observation is more than 7 calendar days before entry the tag is
flagged `stale`. Nothing is guessed or forward-filled.

## Rules (fixed in advance, not fitted)

Trend needs at least 50 observations before entry, otherwise
`insufficient_history`:

| Label | Rule (Nifty closes up to the tag date) |
|---|---|
| `uptrend` | close > 50-day average **and** 20-day average > 50-day average |
| `downtrend` | close < 50-day average **and** 20-day average < 50-day average |
| `sideways` | anything else |

India VIX bands (descriptive, chosen a priori — not signals):

| Band | VIX level |
|---|---|
| `calm` | < 13 |
| `normal` | 13 – <18 |
| `elevated` | 18 – <25 |
| `stressed` | ≥ 25 |

Combined label: `<trend>_<band>`, e.g. `sideways_elevated`. Each tag also
records the values behind it: as-of date, Nifty/VIX closes, both averages,
% distance from the 50-day average, VIX change over 5 observations, and how
many observations were used — so any label can be audited by hand.

These thresholds are simple and arbitrary by design. They were **not**
tuned on trade outcomes; tuning them on the same journal they later
"explain" would be overfitting (see Day 9 honesty checks).

## Input data

Same policy as prices (Day 3): download index history **manually** from
NSE, keep raw files local in `data/raw/` (gitignored), no automated
scraping, no real index history in this repo.

Combined CSV:

```csv
date,nifty_close,india_vix_close
2026-01-01,26123.45,13.21
```

Or two separate index-history files (date + close columns, the shape of
NSE's index download), merged on date. Dates present in only one file are
excluded and reported — a missing VIX is never filled with an invented
reading. Conflicting duplicate dates are refused; identical duplicates
collapse.

```bash
# sample data (invented) + sample journal
python -m src.market_context data/sample_market_context.csv \
    --journal data/sample_paper_trades.csv

# real, manually downloaded files kept local
python -m src.market_context --nifty data/raw/nifty50.csv \
    --vix data/raw/india_vix.csv --journal data/my_journal.csv \
    --out data/processed/tagged_journal.csv

# single entry date
python -m src.market_context data/sample_market_context.csv \
    --entry-date 2026-11-10
```

## Sample data

`data/sample_market_context.csv` is 75 invented weekday rows
(6 Aug – 18 Nov 2026, smooth made-up regimes, `is_sample=true` on every
row) covering the sample journal's entry dates. Tagging the 12 sample
trades gives 5 different labels (`uptrend_elevated`, `sideways_elevated`,
`sideways_normal`, `sideways_calm`, `uptrend_calm`) — that only proves the
software runs. It says nothing about real markets or any strategy.

## Limitations

- Daily closes only: intraday conditions at the actual entry time are not
  captured; prior-close context can be a day old by design.
- Moving-average trend is a crude, lagging description, not "the market
  regime" in any deep sense.
- VIX bands are fixed levels; what counts as "calm" drifts across years.
- Correlation is not causation: trades doing well in `uptrend_calm` does
  not prove the context caused it, especially on small samples (Day 9/10
  will show trade counts next to every such claim).
