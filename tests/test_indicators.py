"""Day 5 tests: indicators checked against hand-computed values."""

import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from src.indicators import (
    IndicatorError,
    atr,
    compute_indicators,
    ema,
    load_tidy_bars,
    relative_volume,
    rsi,
    sma,
    true_ranges,
)
from src.prices import PriceBar

REPO = Path(__file__).resolve().parent.parent


def bar(day_offset, close, high=None, low=None, volume=1000, symbol="DEMO"):
    return PriceBar(
        date=date(2026, 1, 1) + timedelta(days=day_offset),
        symbol=symbol,
        open=close,
        high=close if high is None else high,
        low=close if low is None else low,
        close=close,
        volume=volume,
    )


class TestSmaEma(unittest.TestCase):
    def test_sma_hand_computed_and_warmup(self):
        self.assertEqual(sma([10.0, 11.0, 12.0, 13.0], 3), [None, None, 11.0, 12.0])

    def test_ema_sma_seed_then_smoothing(self):
        # Seed = mean(10,11,12)=11 at index 2; k=2/(3+1)=0.5;
        # next = 13*0.5 + 11*0.5 = 12.
        self.assertEqual(ema([10.0, 11.0, 12.0, 13.0], 3), [None, None, 11.0, 12.0])

    def test_ema_period_one_tracks_values(self):
        self.assertEqual(ema([5.0, 7.0], 1), [5.0, 7.0])

    def test_shorter_than_period_all_none(self):
        self.assertEqual(ema([1.0, 2.0], 20), [None, None])
        self.assertEqual(sma([1.0], 20), [None])

    def test_bad_period_and_nan_rejected(self):
        with self.assertRaises(IndicatorError):
            ema([1.0], 0)
        with self.assertRaises(IndicatorError):
            sma([1.0, float("nan")], 2)


class TestRsi(unittest.TestCase):
    def test_hand_computed_wilder(self):
        # period 2, closes 10,11,10,11: changes +1,-1 -> avg gain=avg
        # loss=0.5 -> RSI 50. Next change +1: avg gain=(0.5+1)/2=0.75,
        # avg loss=0.25 -> RS=3 -> RSI=75.
        self.assertEqual(rsi([10.0, 11.0, 10.0, 11.0], 2), [None, None, 50.0, 75.0])

    def test_monotonic_up_is_100_down_is_0_flat_is_50(self):
        up = [float(i) for i in range(1, 20)]
        down = [float(i) for i in range(20, 1, -1)]
        flat = [10.0] * 20
        self.assertEqual(rsi(up)[14], 100.0)
        self.assertEqual(rsi(down)[14], 0.0)
        self.assertEqual(rsi(flat)[14], 50.0)

    def test_warmup_is_none_not_guessed(self):
        values = rsi([float(i) for i in range(30)])
        self.assertTrue(all(v is None for v in values[:14]))
        self.assertIsNotNone(values[14])

    def test_rsi_stays_in_0_100(self):
        closes = [100 + ((i * 37) % 11) - 5 for i in range(80)]
        for v in rsi([float(c) for c in closes]):
            if v is not None:
                self.assertTrue(0.0 <= v <= 100.0)


class TestAtr(unittest.TestCase):
    def setUp(self):
        self.bars = [
            bar(0, 10.0, high=10.0, low=10.0),
            bar(1, 11.0, high=12.0, low=10.0),   # TR = max(2, |12-10|, |10-10|) = 2
            bar(2, 11.5, high=12.0, low=11.0),   # TR = max(1, |12-11|, |11-11|) = 1
            bar(3, 12.5, high=13.0, low=12.0),   # TR = max(1, |13-11.5|, |12-11.5|) = 1.5
        ]

    def test_true_ranges_include_gaps(self):
        self.assertEqual(true_ranges(self.bars), [None, 2.0, 1.0, 1.5])
        gap = [bar(0, 10.0), bar(1, 20.0, high=21.0, low=19.0)]
        # Gap up: TR = max(2, |21-10|, |19-10|) = 11, not just high-low.
        self.assertEqual(true_ranges(gap), [None, 11.0])

    def test_atr_hand_computed(self):
        # period 2: first ATR = mean(TR1, TR2) = 1.5 at index 2;
        # next = (1.5*1 + 1.5)/2 = 1.5.
        self.assertEqual(atr(self.bars, 2), [None, None, 1.5, 1.5])

    def test_atr_warmup(self):
        bars = [bar(i, 100.0 + i, high=101.0 + i, low=99.0 + i) for i in range(20)]
        values = atr(bars)
        self.assertTrue(all(v is None for v in values[:14]))
        self.assertIsNotNone(values[14])


class TestVolume(unittest.TestCase):
    def test_relative_volume_excludes_today_from_baseline(self):
        # Baseline for index 3 = mean(100,100,100)=100 -> 300/100 = 3.
        # Index 4 baseline = mean(100,100,300)=166.67 -> 150/166.67 = 0.9.
        values = relative_volume([100.0, 100.0, 100.0, 300.0, 150.0], 3)
        self.assertEqual(values[:3], [None, None, None])
        self.assertAlmostEqual(values[3], 3.0)
        self.assertAlmostEqual(values[4], 0.9)

    def test_zero_baseline_is_none_not_infinity(self):
        self.assertEqual(relative_volume([0.0, 0.0, 500.0], 2), [None, None, None])


class TestComputeIndicators(unittest.TestCase):
    def make_bars(self, n=60):
        bars = []
        price = 100.0
        for i in range(n):
            price += 0.4 if i % 3 else -0.2
            bars.append(
                bar(i, round(price, 2), high=round(price + 1, 2),
                    low=round(price - 1, 2), volume=1000 + 10 * i)
            )
        return bars

    def test_full_series_coverage_and_atr_pct(self):
        rows = compute_indicators(self.make_bars(60))
        self.assertEqual(len(rows), 60)
        self.assertIsNone(rows[18].ema_fast)
        self.assertIsNotNone(rows[19].ema_fast)   # EMA20 from day 20
        self.assertIsNotNone(rows[49].ema_slow)   # EMA50 from day 50
        self.assertIsNotNone(rows[14].rsi)
        self.assertIsNotNone(rows[14].atr)
        self.assertAlmostEqual(rows[14].atr_pct, 100.0 * rows[14].atr / rows[14].close)
        self.assertIsNotNone(rows[20].relative_volume)

    def test_no_lookahead_prefix_invariance(self):
        # Values computed from a truncated series must match the full
        # series day-for-day: future bars never change past values.
        bars = self.make_bars(60)
        full = compute_indicators(bars)
        prefix = compute_indicators(bars[:35])
        for short_row, full_row in zip(prefix, full):
            self.assertEqual(short_row, full_row)

    def test_mixed_symbols_unsorted_and_invalid_rejected(self):
        bars = self.make_bars(5)
        with self.assertRaises(IndicatorError):
            compute_indicators(bars + [bar(9, 10.0, symbol="OTHER")])
        with self.assertRaises(IndicatorError):
            compute_indicators(list(reversed(bars)))
        bad = bar(0, 10.0, high=9.0, low=11.0)
        with self.assertRaises(IndicatorError):
            compute_indicators([bad])
        with self.assertRaises(IndicatorError):
            compute_indicators([])


class TestSampleDataAndCliInput(unittest.TestCase):
    def test_sample_tidy_prices_load_and_compute(self):
        path = REPO / "data" / "sample_prices_tidy.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertTrue(rows)
        self.assertTrue(all(r["is_sample"] == "true" for r in rows))
        self.assertEqual({r["symbol"] for r in rows}, {"DEMO"})
        bars = load_tidy_bars(path, "DEMO")
        computed = compute_indicators(bars)
        # 60 sample bars are enough for every indicator to leave warm-up.
        self.assertIsNotNone(computed[-1].ema_slow)
        self.assertIsNotNone(computed[-1].rsi)
        self.assertIsNotNone(computed[-1].atr)
        self.assertIsNotNone(computed[-1].relative_volume)

    def test_load_tidy_unknown_symbol_fails_loudly(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, newline=""
        ) as fh:
            fh.write("date,symbol,open,high,low,close,volume\n")
            fh.write("2026-01-01,DEMO,10,11,9,10,100\n")
            path = Path(fh.name)
        with self.assertRaises(IndicatorError):
            load_tidy_bars(path, "RELIANCE")


if __name__ == "__main__":
    unittest.main()
