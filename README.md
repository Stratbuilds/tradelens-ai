# TradeLens AI

**AI Trading Journal + Strategy Honesty Checker** — paper trading only.

Most traders remember their winning trades and fool themselves. TradeLens AI is
the strict teacher: it records every paper trade with its reason, tags the setup
and the market context, backtests the rules with real costs, and produces a
plain-English coach report backed by the trader's own numbers.

> Status: building in public, one piece per day, 22 Dec 2026 – 10 Jan 2027.
> Not investment advice. No real-money trading, no buy/sell tips, no
> prediction claims.

## What it will do

1. **Trade journal** — log paper trades (stock, entry, stop-loss, target,
   reason in plain words) with validation.
2. **AI setup tagging** — classify setups (breakout / pullback / momentum /
   news-based) and flag missing risk rules, structured output.
3. **Market context** — stamp each trade with the market trend and
   volatility at entry (Nifty trend, India VIX).
4. **Honesty audit** — cost-aware backtesting, walk-forward checks,
   overfitting red flags.
5. **Coach report** — weekly plain-English report; every claim traceable to
   computed numbers.

## Built so far

- **Day 1 (21 Dec):** repo scaffold, blueprint, roadmap.
- **Day 2 (22 Dec):** trade journal data model (`src/journal.py`) with strict
  validation — no plain-words reason, no trade; stop/target must sit on the
  correct side of entry; moved stops stay visible. Includes 12 labelled
  sample paper trades (`data/sample_paper_trades.csv`, invented for testing,
  not real trades) and unit tests. Schema: [docs/journal-schema.md](docs/journal-schema.md).

- **Day 3 (23 Dec):** NSE price data pipeline (`src/prices.py`) for a
  20-symbol liquid large-cap universe (`data/universe.csv`). It ingests
  bhavcopy files downloaded **manually** from NSE (UDiFF, legacy and full
  layouts), validates every bar, and writes a source manifest with SHA-256
  hashes, row counts and coverage gaps. No automated scraping and no real
  price history in this repo — NSE's terms prohibit both; raw files stay
  local in `data/raw/`. Prices are unadjusted (splits/dividends not
  applied). Details: [docs/price-data.md](docs/price-data.md).

- **Day 4 (24 Dec):** market context tagger (`src/market_context.py`) —
  stamps each trade with the Nifty trend (20-day vs 50-day average) and
  India VIX band known **before entry** (prior close only, so no
  lookahead leaks into later claims). Needs 50 observations or it says
  `insufficient_history` instead of guessing. Includes 75 invented sample
  index rows (`data/sample_market_context.csv`, labelled sample). Details:
  [docs/market-context.md](docs/market-context.md).

- **Day 5 (25 Dec):** indicators module (`src/indicators.py`) — EMA20/50,
  Wilder RSI14, Wilder ATR14 (+ ATR as % of price) and relative volume vs
  the prior 20 days, all end-of-day with no lookahead (proven by a
  prefix-invariance test) and blank warm-up values instead of guesses.
  Includes 60 invented sample bars for a fictional `DEMO` symbol
  (`data/sample_prices_tidy.csv`, labelled sample). Indicators describe
  the past; they are not signals or predictions. Details:
  [docs/indicators.md](docs/indicators.md).

- **Day 6 (26 Dec):** setup classifier (`src/classifier.py`) — structured
  output (classified setup, agreement with the stated setup, evidence
  list, risk flags) from a deterministic rule-based v0: phrase scoring
  over the trader's reason plus fixed thresholds over optional
  pre-entry indicator/context features. Tied or missing evidence stays
  `unknown` instead of guessing. LLM-ready interface included (schema-
  bound prompt + strict output validator); no LLM is called and no
  accuracy is claimed. Details: [docs/classifier.md](docs/classifier.md).

- **Day 7 (27 Dec):** risk-rule checker (`src/risk.py`) — INR position
  sizing from a stated paper capital (risk budget + position cap,
  quantity always rounded down so neither limit is exceeded), per-trade
  rule audits (risk % of capital, position %, reward:risk, stop
  distance, stop widened after entry) and portfolio checks (total open
  risk, single-symbol exposure, daily risk). Defaults are a-priori rules
  of thumb, not fitted or personalised advice; a stop-loss does not
  guarantee the exit price. Details: [docs/risk-rules.md](docs/risk-rules.md).

- **Day 8 (28 Dec):** backtest engine v1 (`src/backtest.py`) — EMA-crossover
  replay for one symbol, long only, with the honesty mechanics built in:
  close-based signals fill at the *next* open (no lookahead), brokerage +
  other charges + adverse slippage on every fill, stop-before-target when
  one daily bar touches both, gap-through-stop fills at the open, and
  end-of-data force-close with costs. No parameter optimisation (Day 9
  adds walk-forward/overfitting checks); cost defaults are illustrative
  assumptions, not broker quotes. Details: [docs/backtest.md](docs/backtest.md).

- **Day 9 (29 Dec):** backtest honesty checks (`src/honesty.py`) — the
  strict teacher for Day 8: chronological in/out-of-sample split (never
  shuffled), walk-forward folds with the same stated config, trade-count
  and single-trade-concentration warnings, Wilson interval for win rate
  and an expectancy interval that must exclude zero before "profitable"
  is believed, and parameter sensitivity reported whole (every nearby
  EMA pair, no winner picked — a narrow profitable peak is an
  overfitting red flag). Verdict capped at `moderate` evidence; on the
  invented DEMO sample it correctly returns `insufficient`. Details:
  [docs/honesty-checks.md](docs/honesty-checks.md).

```bash
python -m src.journal data/sample_paper_trades.csv   # validate + summarise
python -m src.prices ingest data/sample_bhavcopy_udiff.csv --sample  # sample only
python -m src.market_context data/sample_market_context.csv --journal data/sample_paper_trades.csv
python -m src.indicators data/sample_prices_tidy.csv --symbol DEMO  # sample only
python -m src.classifier data/sample_paper_trades.csv  # setup labels + risk flags
python -m src.risk data/sample_paper_trades.csv --capital 100000  # INR risk rules
python -m src.risk --size --capital 100000 --entry 500 --stop 480  # position sizing
python -m src.backtest data/sample_prices_tidy.csv --symbol DEMO --fast 5 --slow 20  # sample only
python -m src.honesty data/sample_prices_tidy.csv --symbol DEMO --fast 5 --slow 20  # sample only
python -m unittest discover -s tests                 # run tests
```

## Roadmap

See [docs/roadmap.md](docs/roadmap.md) for the day-by-day build plan and
[docs/blueprint.md](docs/blueprint.md) for the design.

## Honest limitations

- Paper trading only; backtests include brokerage/slippage assumptions and
  still cannot prove future performance.
- Sample data is labelled as sample; no fabricated accuracy numbers.
- Correlation is not causation; context tags describe context, not causes.
