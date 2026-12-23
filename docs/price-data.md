# Price data — source, pipeline, manifest (Day 3)

## Source decision (and why it is manual)

The official source for NSE end-of-day prices is the **bhavcopy**: one file
per trading day with open/high/low/close/volume for every traded security,
published on NSE's All Reports page. Since 8 July 2024 the cash-market file
is the **CM-UDiFF Common Bhavcopy Final** (zip containing a CSV with columns
like `TradDt, TckrSymb, SctySrs, OpnPric, HghPric, LwPric, ClsPric,
TtlTradgVol`); older files use the legacy layout (`SYMBOL, SERIES, OPEN,
... TIMESTAMP`), and the "full bhavcopy" adds delivery quantity/percentage.

This project does **not** automate downloading those files: NSE's Terms of
Use prohibit systematic automated collection from its website, and its Data
Sharing & Usage Policy requires a signed agreement for redistribution of
market data. So:

1. Download bhavcopy files **manually** from nseindia.com → All Reports
   (equities), one per trading day you need.
2. Keep them in `data/raw/` (gitignored — raw exchange data is never
   committed or redistributed here).
3. Run the pipeline locally; only code, docs and labelled sample data live
   in this repo.

For bulk/licensed history, the honest route is NSE Data & Analytics or a
licensed vendor — noted here so nobody mistakes this pipeline for a data
product.

## Universe

`data/universe.csv` — 20 hand-picked liquid large-cap NSE symbols chosen
23 Dec 2026 (RELIANCE, TCS, HDFCBANK, ICICIBANK, INFY, …). It is **not** an
official index constituent list. Using today's liquid names over past
periods carries **survivorship bias**: companies that later shrank or
delisted are absent, which flatters backtests. The manifest records the
universe used in every run so results stay traceable.

## Pipeline (`src/prices.py`, standard library only)

```bash
# try it on the invented sample (labelled sample, not real prices):
python -m src.prices ingest data/sample_bhavcopy_udiff.csv --sample \
    --out data/processed/sample_prices.csv \
    --manifest data/processed/sample_prices.manifest.json

# real use, after manually downloading bhavcopy zips into data/raw/:
python -m src.prices ingest data/raw/BhavCopy_NSE_CM_0_0_0_*.csv.zip

python -m src.prices universe   # print the 20 symbols
```

What it does per file: detects the layout (UDiFF / legacy / full), keeps
only `EQ` series rows for universe symbols, validates every bar
(prices > 0, low ≤ open/close ≤ high, volume ≥ 0), and **reports** invalid
rows instead of silently dropping them. Merging de-duplicates identical
bars and refuses conflicting duplicates (same date+symbol, different
prices) rather than silently picking one. Output is one tidy CSV:
`date,symbol,open,high,low,close,volume`, sorted by date then symbol.

## Source manifest

Every ingest writes `prices.manifest.json` next to the output recording:

- `is_sample` flag and a plain-words `source` statement;
- `price_adjustment: unadjusted …` (see limitations);
- the universe used, with the survivorship-bias note;
- per input file: path, **SHA-256**, size, layout, rows in/kept, rows
  skipped (non-EQ series, outside universe) and every invalid row with its
  reason;
- output path + SHA-256;
- coverage: rows, symbols present/missing entirely, date range, trading
  days, and missing symbols per date (gaps are shown, not hidden).

If a number in a later backtest or coach report cannot be traced back
through a manifest to a source file, it does not belong in the report.

## Honest limitations

- **Unadjusted prices.** Splits, bonuses and dividends are not applied, so
  a 1:2 split looks like a −50% crash. Indicators/backtests built on this
  data must carry that caveat until an adjustment step exists.
- **Survivorship bias** from the hand-picked universe (above).
- **End-of-day only.** No intraday data; entries/exits in backtests can
  only be modelled at daily granularity.
- **Manual coverage.** History is only as complete as the files downloaded;
  the manifest's coverage section is the source of truth, not memory.
- Prices describe the past. Nothing here predicts or recommends anything.
