# Data

## `sample_paper_trades.csv` — SAMPLE data, not real trades

These 12 paper trades were invented on Day 2 (22 Dec 2026) purely to test
the journal software. Every row carries `is_sample=true`. Prices, dates and
outcomes are illustrative — they are **not** real market history, **not**
anyone's trading record, and **not** recommendations. The gross paper P&L
they produce proves nothing about any strategy.

Real user journals should live outside this sample file (e.g.
`data/my_journal.csv`, kept out of git if private) with `is_sample=false`.

## `universe.csv` — liquid-stock universe (Day 3)

20 hand-picked liquid large-cap NSE symbols chosen 23 Dec 2026. Not an
official index list; survivorship bias applies. See
[../docs/price-data.md](../docs/price-data.md).

## `sample_bhavcopy_udiff.csv` — SAMPLE data, not real prices

Invented rows in the shape of an NSE UDiFF bhavcopy, purely to test the
pipeline (`python -m src.prices ingest data/sample_bhavcopy_udiff.csv
--sample`). Prices are round made-up numbers, **not** market history.

## `sample_market_context.csv` — SAMPLE data, not real index history

75 invented weekday rows (6 Aug – 18 Nov 2026) of made-up Nifty 50 / India
VIX closes, every row `is_sample=true`, purely to test the Day 4 context
tagger against the sample journal. Not market history. Real manually
downloaded index files belong in `data/raw/` like bhavcopies. See
[../docs/market-context.md](../docs/market-context.md).

## `sample_prices_tidy.csv` — SAMPLE data, not real prices

60 invented weekday bars (3 Aug – 23 Oct 2026) for a fictional symbol
`DEMO`, every row `is_sample=true`, generated from a simple formula so
the Day 5 indicators can leave warm-up in tests/demos
(`python -m src.indicators data/sample_prices_tidy.csv --symbol DEMO`).
Not any real stock's history. See [../docs/indicators.md](../docs/indicators.md).

## Real price data lives outside git

Manually downloaded NSE bhavcopy files go in `data/raw/` and pipeline
output in `data/processed/` — both gitignored. NSE's terms prohibit
automated collection and redistribution, so this repo ships no real
price history. Every local ingest writes a manifest
(`prices.manifest.json`) tracing output back to source files by SHA-256.
