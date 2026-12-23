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

## Real price data lives outside git

Manually downloaded NSE bhavcopy files go in `data/raw/` and pipeline
output in `data/processed/` — both gitignored. NSE's terms prohibit
automated collection and redistribution, so this repo ships no real
price history. Every local ingest writes a manifest
(`prices.manifest.json`) tracing output back to source files by SHA-256.
