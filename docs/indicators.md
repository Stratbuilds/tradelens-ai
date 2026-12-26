# Indicators (Day 5): RSI, EMA, ATR, volume

`src/indicators.py` computes four standard end-of-day indicators from one
symbol's daily bars (the tidy OHLCV table from the Day 3 pipeline). Later
modules use them to *tag* journal trades and backtest entries — "what did
RSI look like when I took this trade?" — so the trader can check their own
behaviour against their own numbers.

**Indicators describe the past; they do not predict anything.** RSI above
70 does not mean a fall is coming, price above EMA50 does not mean a rise
is coming, and nothing here is a buy/sell signal or tip.

## The four indicators, in plain words

| Indicator | Plain meaning | Default |
|---|---|---|
| EMA20 / EMA50 | Average closing price where recent days count more than old days. EMA20 reacts faster; EMA50 is the slower trend line. | 20 / 50 days |
| RSI | On a 0–100 scale, how much of the recent movement was up vs down. Near 100 = almost all recent moves were up; near 0 = almost all down; 50 = balanced (or completely flat — see conventions). | 14 days, Wilder |
| ATR | How much the stock typically moves in a day, in rupees, counting overnight gaps. `atr_pct` is the same as % of price, so a ₹20 stock and a ₹2,000 stock can be compared. | 14 days, Wilder |
| Relative volume | Today's traded quantity ÷ average of the prior 20 days. 1.0 = normal day, 3.0 = three times normal interest. Today is excluded from its own baseline. | 20 days |

Worked example (invented numbers): a stock closes at ₹500 with ATR14 =
₹10, so `atr_pct` = 2%. A stop-loss ₹5 below entry is only half a typical
day's movement — normal noise can hit it even if the idea was fine. That
is the kind of honesty check Day 7 (risk rules) will formalise; ATR alone
says nothing about direction.

## Honesty rules built in

- **No lookahead.** The value on day *i* uses only bars up to day *i*
  (relative volume's baseline uses only days before *i*). A test proves
  this: truncating the series never changes earlier values. These are
  end-of-day values — a decision made before today's close may only use
  yesterday's indicator values.
- **Warm-up is blank, not guessed.** EMA50 needs 50 bars, RSI/ATR need
  15, relative volume needs 21. Before that the value is `None`/empty in
  output. Nothing is back-filled or estimated from a shorter window.
- **Standard definitions, fixed in advance.** EMA is SMA-seeded with
  k = 2/(period+1); RSI and ATR use Wilder's smoothing. Periods
  (20/50/14/14/20) are the textbook defaults, not tuned on any outcome.
- **Degenerate cases are documented, not hidden.** RSI: all gains → 100,
  all losses → 0, completely flat → 50. Relative volume with a zero
  baseline → blank, never infinity.
- **Scrambled input is refused.** Mixed symbols, out-of-order or
  duplicate dates, and invalid bars (e.g. high < low) raise an error
  instead of producing plausible-looking numbers.
- **Unadjusted prices** (Day 3 limitation): splits/bonuses/dividends
  create artificial jumps that distort all four indicators around those
  dates until an adjustment step exists.

## Usage

```bash
# Sample data (invented DEMO series, labelled is_sample=true):
python -m src.indicators data/sample_prices_tidy.csv --symbol DEMO

# Real local data: Day 3 pipeline output, one symbol at a time,
# optionally writing the full daily series to CSV:
python -m src.indicators data/processed/prices.csv --symbol RELIANCE \
    --out outputs/reliance_indicators.csv
```

Output columns: `date, symbol, close, ema20, ema50, rsi14, atr14,
atr_pct, volume, volume_sma20, relative_volume20`. Warm-up cells are
empty. The CLI also prints a JSON summary with the latest values and how
many days each indicator actually covers, so thin history is visible.

## Sample data

`data/sample_prices_tidy.csv` is 60 invented weekday bars for a fictional
symbol `DEMO` (every row `is_sample=true`), generated from a simple
formula purely so every indicator can leave warm-up in tests and demos.
It is not any real stock's history and proves nothing about any strategy.
