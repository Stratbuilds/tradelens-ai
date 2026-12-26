"""Technical indicators for TradeLens AI (Day 5): RSI, EMA, ATR, volume.

What this does
--------------
Computes four standard end-of-day indicators from a symbol's daily price
bars (the tidy OHLCV table produced by the Day 3 pipeline):

- EMA (exponential moving average) of close, default 20 and 50 days
- RSI (relative strength index, Wilder's smoothing), default 14 days
- ATR (average true range, Wilder's smoothing), default 14 days, plus
  ATR as a percentage of close so volatility is comparable across stocks
- Volume: 20-day average volume and relative volume (today's volume
  divided by the average of the *prior* 20 days)

The honesty rules (same spirit as Days 3-4)
-------------------------------------------
- No lookahead: the value on day i uses only bars up to and including
  day i (relative volume uses only days before i for its baseline).
  These are end-of-day values: a backtest that trades at day i's close
  using day i's indicator must say so, and entry decisions made before
  the close may only use day i-1's values.
- Warm-up is reported, not hidden: until enough bars exist the value is
  ``None``. Nothing is back-filled, seeded from future data, or guessed
  from a shorter window.
- Indicators describe the past. RSI above 70 does not predict a fall,
  an EMA crossover does not predict a rise, and nothing here is a
  buy/sell signal or tip. Later modules may *tag* trades with these
  values and ask how the trader's own setups behaved; that is
  description, not prediction.
- Prices are unadjusted (Day 3 limitation): a split or bonus issue
  creates an artificial jump that will distort EMA/RSI/ATR around that
  date until an adjustment step exists.

Definitions (standard, fixed in advance, not fitted to any outcome)
--------------------------------------------------------------------
EMA(period): smoothing factor k = 2 / (period + 1). Seeded at index
``period - 1`` with the simple average of the first ``period`` closes,
then EMA_i = close_i * k + EMA_{i-1} * (1 - k).

RSI(period): Wilder's method. First value at index ``period`` from the
simple average gain/loss of the first ``period`` close-to-close changes;
after that, average gain/loss are Wilder-smoothed:
avg = (avg * (period - 1) + today's value) / period.
RSI = 100 - 100 / (1 + avg_gain / avg_loss). Conventions for degenerate
windows: no losses and some gains -> 100; no gains and some losses -> 0;
completely flat -> 50 (no movement either way; documented here so the
choice is auditable, other libraries differ).

ATR(period): true range TR_i = max(high-low, |high-prev_close|,
|low-prev_close|) for i >= 1. First ATR at index ``period`` is the
simple average of TR_1..TR_period; after that Wilder smoothing as above.
ATR is in rupees (price points); ``atr_pct`` = 100 * ATR / close.

Relative volume(period): volume_i / mean(volume_{i-period..i-1}).
The current day is excluded from its own baseline so a volume spike is
measured against normal days, not diluted by itself. First value at
index ``period``. If the baseline average is zero, the value is ``None``
(undefined), never infinity.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Optional, Sequence

from src.prices import PriceBar

EMA_FAST = 20
EMA_SLOW = 50
RSI_PERIOD = 14
ATR_PERIOD = 14
VOLUME_PERIOD = 20


class IndicatorError(ValueError):
    """Raised when indicator input cannot be trusted as-is."""


def _check_period(period: int) -> None:
    if not isinstance(period, int) or period < 1:
        raise IndicatorError(f"period must be a positive integer, got {period!r}")


def _check_finite(values: Sequence[float], name: str) -> None:
    for i, v in enumerate(values):
        if v is None or v != v or v in (float("inf"), float("-inf")):
            raise IndicatorError(f"{name}[{i}] is not a finite number: {v!r}")


def sma(values: Sequence[float], period: int) -> list[Optional[float]]:
    """Simple moving average; ``None`` until ``period`` values exist."""
    _check_period(period)
    _check_finite(values, "values")
    out: list[Optional[float]] = [None] * len(values)
    window_sum = 0.0
    for i, v in enumerate(values):
        window_sum += v
        if i >= period:
            window_sum -= values[i - period]
        if i >= period - 1:
            out[i] = window_sum / period
    return out


def ema(values: Sequence[float], period: int) -> list[Optional[float]]:
    """Exponential moving average, SMA-seeded (see module docstring)."""
    _check_period(period)
    _check_finite(values, "values")
    out: list[Optional[float]] = [None] * len(values)
    if len(values) < period:
        return out
    k = 2.0 / (period + 1)
    current = sum(values[:period]) / period
    out[period - 1] = current
    for i in range(period, len(values)):
        current = values[i] * k + current * (1.0 - k)
        out[i] = current
    return out


def rsi(closes: Sequence[float], period: int = RSI_PERIOD) -> list[Optional[float]]:
    """Wilder's RSI; first value at index ``period``, ``None`` before."""
    _check_period(period)
    _check_finite(closes, "closes")
    out: list[Optional[float]] = [None] * len(closes)
    if len(closes) <= period:
        return out

    def _rsi_from(avg_gain: float, avg_loss: float) -> float:
        if avg_loss == 0.0:
            return 100.0 if avg_gain > 0.0 else 50.0
        if avg_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)

    gains = losses = 0.0
    for i in range(1, period + 1):
        change = closes[i] - closes[i - 1]
        gains += max(change, 0.0)
        losses += max(-change, 0.0)
    avg_gain, avg_loss = gains / period, losses / period
    out[period] = _rsi_from(avg_gain, avg_loss)
    for i in range(period + 1, len(closes)):
        change = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(change, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-change, 0.0)) / period
        out[i] = _rsi_from(avg_gain, avg_loss)
    return out


def true_ranges(bars: Sequence[PriceBar]) -> list[Optional[float]]:
    """True range per bar; index 0 is ``None`` (no previous close)."""
    out: list[Optional[float]] = [None] * len(bars)
    for i in range(1, len(bars)):
        bar, prev_close = bars[i], bars[i - 1].close
        out[i] = max(
            bar.high - bar.low,
            abs(bar.high - prev_close),
            abs(bar.low - prev_close),
        )
    return out


def atr(bars: Sequence[PriceBar], period: int = ATR_PERIOD) -> list[Optional[float]]:
    """Wilder's ATR in price points; first value at index ``period``."""
    _check_period(period)
    out: list[Optional[float]] = [None] * len(bars)
    if len(bars) <= period:
        return out
    trs = true_ranges(bars)
    current = sum(trs[1 : period + 1]) / period  # type: ignore[arg-type]
    out[period] = current
    for i in range(period + 1, len(bars)):
        current = (current * (period - 1) + trs[i]) / period  # type: ignore[operator]
        out[i] = current
    return out


def relative_volume(
    volumes: Sequence[float], period: int = VOLUME_PERIOD
) -> list[Optional[float]]:
    """Volume vs the average of the prior ``period`` days (excl. today)."""
    _check_period(period)
    _check_finite(volumes, "volumes")
    out: list[Optional[float]] = [None] * len(volumes)
    for i in range(period, len(volumes)):
        baseline = sum(volumes[i - period : i]) / period
        out[i] = volumes[i] / baseline if baseline > 0 else None
    return out


@dataclass(frozen=True)
class IndicatorRow:
    date: date
    symbol: str
    close: float
    ema_fast: Optional[float]
    ema_slow: Optional[float]
    rsi: Optional[float]
    atr: Optional[float]
    atr_pct: Optional[float]
    volume: int
    volume_sma: Optional[float]
    relative_volume: Optional[float]

    def as_row(self) -> dict:
        def fmt(v: Optional[float]) -> str:
            return "" if v is None else f"{v:.4f}"

        return {
            "date": self.date.isoformat(),
            "symbol": self.symbol,
            "close": f"{self.close:.2f}",
            "ema20": fmt(self.ema_fast),
            "ema50": fmt(self.ema_slow),
            "rsi14": fmt(self.rsi),
            "atr14": fmt(self.atr),
            "atr_pct": fmt(self.atr_pct),
            "volume": self.volume,
            "volume_sma20": fmt(self.volume_sma),
            "relative_volume20": fmt(self.relative_volume),
        }


def compute_indicators(
    bars: Sequence[PriceBar],
    ema_fast: int = EMA_FAST,
    ema_slow: int = EMA_SLOW,
    rsi_period: int = RSI_PERIOD,
    atr_period: int = ATR_PERIOD,
    volume_period: int = VOLUME_PERIOD,
) -> list[IndicatorRow]:
    """All indicators for one symbol's bars, oldest first.

    Bars must be a single symbol, strictly increasing by date, and valid
    (Day 3 rules). Anything else raises instead of silently producing
    numbers from scrambled input.
    """
    if not bars:
        raise IndicatorError("no bars supplied")
    symbols = {b.symbol for b in bars}
    if len(symbols) != 1:
        raise IndicatorError(f"expected one symbol, got {sorted(symbols)}")
    for prev, cur in zip(bars, bars[1:]):
        if cur.date <= prev.date:
            raise IndicatorError(
                f"bars not strictly increasing by date: {prev.date} then {cur.date} "
                "(sort and de-duplicate before computing indicators)"
            )
    for bar in bars:
        errors = bar.validate()
        if errors:
            raise IndicatorError(f"{bar.symbol} {bar.date}: {'; '.join(errors)}")

    closes = [b.close for b in bars]
    volumes = [float(b.volume) for b in bars]
    ema_f = ema(closes, ema_fast)
    ema_s = ema(closes, ema_slow)
    rsi_v = rsi(closes, rsi_period)
    atr_v = atr(bars, atr_period)
    vol_sma = sma(volumes, volume_period)
    rel_vol = relative_volume(volumes, volume_period)

    rows = []
    for i, bar in enumerate(bars):
        rows.append(
            IndicatorRow(
                date=bar.date,
                symbol=bar.symbol,
                close=bar.close,
                ema_fast=ema_f[i],
                ema_slow=ema_s[i],
                rsi=rsi_v[i],
                atr=atr_v[i],
                atr_pct=(100.0 * atr_v[i] / bar.close) if atr_v[i] is not None else None,
                volume=bar.volume,
                volume_sma=vol_sma[i],
                relative_volume=rel_vol[i],
            )
        )
    return rows


def load_tidy_bars(path: Path, symbol: str) -> list[PriceBar]:
    """Read one symbol from a tidy OHLCV CSV (Day 3 pipeline output)."""
    symbol = symbol.strip().upper()
    bars: list[PriceBar] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        required = {"date", "symbol", "open", "high", "low", "close", "volume"}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise IndicatorError(
                f"{path}: expected tidy columns {sorted(required)}, "
                f"got {reader.fieldnames}"
            )
        for lineno, row in enumerate(reader, start=2):
            if (row["symbol"] or "").strip().upper() != symbol:
                continue
            try:
                bars.append(
                    PriceBar(
                        date=date.fromisoformat(row["date"].strip()),
                        symbol=symbol,
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=int(float(row["volume"])),
                    )
                )
            except (ValueError, AttributeError) as exc:
                raise IndicatorError(f"{path}:{lineno}: bad row: {exc}") from exc
    if not bars:
        raise IndicatorError(f"{path}: no rows for symbol {symbol}")
    bars.sort(key=lambda b: b.date)
    return bars


def summarise(rows: Sequence[IndicatorRow]) -> dict:
    """Latest values + warm-up coverage, for the CLI and later reports."""
    last = rows[-1]
    return {
        "symbol": last.symbol,
        "bars": len(rows),
        "first_date": rows[0].date.isoformat(),
        "last_date": last.date.isoformat(),
        "latest": last.as_row(),
        "coverage": {
            "ema20_days": sum(r.ema_fast is not None for r in rows),
            "ema50_days": sum(r.ema_slow is not None for r in rows),
            "rsi14_days": sum(r.rsi is not None for r in rows),
            "atr14_days": sum(r.atr is not None for r in rows),
            "relative_volume20_days": sum(r.relative_volume is not None for r in rows),
        },
        "note": (
            "End-of-day descriptive values only; warm-up days are blank, "
            "not estimated. Indicators do not predict prices and are not "
            "buy/sell signals. Prices are unadjusted (splits/dividends "
            "distort values around those dates)."
        ),
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute EMA/RSI/ATR/volume indicators from a tidy price CSV."
    )
    parser.add_argument("csv", type=Path, help="tidy OHLCV CSV (Day 3 pipeline output)")
    parser.add_argument("--symbol", required=True, help="symbol to compute, e.g. RELIANCE")
    parser.add_argument("--out", type=Path, help="optional CSV path for the full series")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        bars = load_tidy_bars(args.csv, args.symbol)
        rows = compute_indicators(bars)
    except (IndicatorError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].as_row()))
            writer.writeheader()
            for row in rows:
                writer.writerow(row.as_row())

    print(json.dumps(summarise(rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
