"""Tests for the Day 4 market-context tagger. All fixture numbers invented."""

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from src.journal import Journal
from src.market_context import (
    IndexDay,
    MarketContext,
    MarketContextError,
    load_combined_csv,
    load_index_csvs,
    vix_band,
)

START = date(2026, 1, 1)


def series(closes, vix=14.0):
    return [
        IndexDay(date=START + timedelta(days=i), nifty_close=float(c),
                 india_vix_close=float(vix(i) if callable(vix) else vix))
        for i, c in enumerate(closes)
    ]


def rising(n=60, start=100.0, step=1.0, vix=12.0):
    return series([start + step * i for i in range(n)], vix=vix)


class TestVixBands(unittest.TestCase):
    def test_band_boundaries(self):
        self.assertEqual(vix_band(12.99), "calm")
        self.assertEqual(vix_band(13.0), "normal")
        self.assertEqual(vix_band(17.99), "normal")
        self.assertEqual(vix_band(18.0), "elevated")
        self.assertEqual(vix_band(24.99), "elevated")
        self.assertEqual(vix_band(25.0), "stressed")


class TestTrendTagging(unittest.TestCase):
    def test_uptrend_calm(self):
        ctx = MarketContext(rising())
        tag = ctx.tag(START + timedelta(days=60))
        self.assertEqual(tag.trend, "uptrend")
        self.assertEqual(tag.combined_label, "uptrend_calm")
        self.assertGreater(tag.pct_from_sma_long, 0)
        self.assertFalse(tag.lookahead_risk)

    def test_downtrend_stressed(self):
        ctx = MarketContext(rising(step=-1.0, start=200.0, vix=30.0))
        tag = ctx.tag(START + timedelta(days=60))
        self.assertEqual(tag.trend, "downtrend")
        self.assertEqual(tag.combined_label, "downtrend_stressed")
        self.assertLess(tag.pct_from_sma_long, 0)

    def test_sideways_when_averages_disagree(self):
        # Long rise then a sharp drop below the 50-day average while the
        # 20-day average is still above it: not a clean downtrend.
        closes = [100.0 + i for i in range(55)] + [90.0] * 5
        ctx = MarketContext(series(closes, vix=15.0))
        tag = ctx.tag(START + timedelta(days=60))
        self.assertEqual(tag.trend, "sideways")

    def test_insufficient_history_is_reported_not_guessed(self):
        ctx = MarketContext(rising(n=30))
        tag = ctx.tag(START + timedelta(days=30))
        self.assertEqual(tag.trend, "insufficient_history")
        self.assertEqual(tag.combined_label, "insufficient_history_calm")
        self.assertIsNone(tag.sma_long)
        self.assertTrue(any("insufficient_history" in w for w in tag.warnings))

    def test_no_observation_before_entry_is_unknown(self):
        ctx = MarketContext(rising())
        tag = ctx.tag(START)
        self.assertEqual(tag.combined_label, "unknown")
        self.assertIsNone(tag.as_of)
        self.assertEqual(tag.observations_used, 0)


class TestNoLookahead(unittest.TestCase):
    def test_prior_close_ignores_entry_day_crash(self):
        days = rising(n=61)
        days[-1] = IndexDay(date=days[-1].date, nifty_close=10.0,
                            india_vix_close=80.0)
        ctx = MarketContext(days)
        entry = START + timedelta(days=60)
        tag = ctx.tag(entry)  # default prior_close
        self.assertEqual(tag.as_of, START + timedelta(days=59))
        self.assertEqual(tag.trend, "uptrend")
        self.assertEqual(tag.vix_band, "calm")

    def test_same_day_close_is_flagged_lookahead(self):
        days = rising(n=61)
        days[-1] = IndexDay(date=days[-1].date, nifty_close=10.0,
                            india_vix_close=80.0)
        ctx = MarketContext(days)
        tag = ctx.tag(START + timedelta(days=60), mode="same_day_close")
        self.assertTrue(tag.lookahead_risk)
        self.assertEqual(tag.vix_band, "stressed")
        self.assertTrue(any("not known at entry" in w for w in tag.warnings))

    def test_unknown_mode_rejected(self):
        ctx = MarketContext(rising())
        with self.assertRaises(MarketContextError):
            ctx.tag(START + timedelta(days=60), mode="future_close")

    def test_weekend_entry_uses_friday_observation(self):
        ctx = MarketContext(rising())
        friday = START + timedelta(days=59)
        tag = ctx.tag(friday + timedelta(days=2))  # Sunday entry
        self.assertEqual(tag.as_of, friday)
        self.assertFalse(tag.stale)

    def test_stale_observation_flagged(self):
        ctx = MarketContext(rising())
        tag = ctx.tag(START + timedelta(days=90))
        self.assertTrue(tag.stale)
        self.assertTrue(any("days before entry" in w for w in tag.warnings))


class TestLoading(unittest.TestCase):
    def _write(self, tmp, name, text):
        path = Path(tmp) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_combined_csv_sample_flag_and_sorting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "ctx.csv",
                               "date,nifty_close,india_vix_close,is_sample\n"
                               "2026-01-02,101,14,true\n"
                               "2026-01-01,100,13,true\n")
            days, is_sample = load_combined_csv(path)
            self.assertTrue(is_sample)
            self.assertEqual([d.date.day for d in days], [1, 2])

    def test_conflicting_duplicate_refused_identical_collapses(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = self._write(tmp, "bad.csv",
                              "date,nifty_close,india_vix_close\n"
                              "2026-01-01,100,13\n2026-01-01,101,13\n")
            with self.assertRaises(MarketContextError):
                load_combined_csv(bad)
            ok = self._write(tmp, "ok.csv",
                             "date,nifty_close,india_vix_close\n"
                             "2026-01-01,100,13\n2026-01-01,100,13\n")
            days, _ = load_combined_csv(ok)
            self.assertEqual(len(days), 1)

    def test_non_positive_values_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "ctx.csv",
                               "date,nifty_close,india_vix_close\n"
                               "2026-01-01,100,0\n")
            with self.assertRaises(MarketContextError):
                load_combined_csv(path)

    def test_separate_index_files_merge_and_report_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            nifty = self._write(tmp, "nifty.csv",
                                "Date,Close\n01-Jan-2026,\"24,000.50\"\n"
                                "02-Jan-2026,24100\n03-Jan-2026,24200\n")
            vix = self._write(tmp, "vix.csv",
                              "Date,Close\n01-Jan-2026,13.5\n02-Jan-2026,14\n")
            days, warnings = load_index_csvs(nifty, vix)
            self.assertEqual(len(days), 2)
            self.assertEqual(days[0].nifty_close, 24000.50)
            self.assertTrue(any("no India VIX" in w for w in warnings))


class TestSampleDataAndJournal(unittest.TestCase):
    def test_sample_context_tags_sample_journal(self):
        ctx = MarketContext.from_combined_csv("data/sample_market_context.csv")
        self.assertTrue(ctx.is_sample)
        self.assertEqual(ctx.coverage()["observations"], 75)
        rows = ctx.tag_journal(Journal.from_csv("data/sample_paper_trades.csv"))
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertLess(row["as_of"], row["entry_date"])  # no lookahead
            self.assertNotEqual(row["trend"], "insufficient_history")
            self.assertIn("sample index data", row["warnings"])


if __name__ == "__main__":
    unittest.main()
