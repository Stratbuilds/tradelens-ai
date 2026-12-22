# Data

## `sample_paper_trades.csv` — SAMPLE data, not real trades

These 12 paper trades were invented on Day 2 (22 Dec 2026) purely to test
the journal software. Every row carries `is_sample=true`. Prices, dates and
outcomes are illustrative — they are **not** real market history, **not**
anyone's trading record, and **not** recommendations. The gross paper P&L
they produce proves nothing about any strategy.

Real user journals should live outside this sample file (e.g.
`data/my_journal.csv`, kept out of git if private) with `is_sample=false`.
