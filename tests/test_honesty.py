"""Day 9 tests: backtest honesty checks (split, walk-forward, red flags)."""

import unittest
from datetime import date, timedelta

from src.backtest import BacktestConfig, CostModel, run_backtest
from src.honesty import (
    HonestyError,
    audit_backtest,
    audit_result,
    chronological_split,
    expectancy_interval,
    parameter_sensitivity,
    walk_forward,
    wilson_interval,
)
from src.prices import PriceBar

START = date(2026, 1, 5)
ZERO_COSTS = CostModel(brokerage_pct=0.0, brokerage_cap_inr=None,
                       other_charges_pct=0.0, slippage_bps=0.0)


def bars_from_closes(closes, symbol="DEMO"):
    bars = []
    for i, close in enumerate(closes):
        bars.append(PriceBar(
            date=START + timedelta(days=i), symbol=symbol,
            open=float(close), high=float(close) + 0.5,
            low=float(close) - 0.5, close=float(close), volume=100_000))
    return bars


def cfg(**kw):
    kw.setdefault("ema_fast", 3)
    kw.setdefault("ema_slow", 8)
    kw.setdefault("costs", ZERO_COSTS)
    return BacktestConfig(**kw)


# Repeated up/down waves -> several crossover trades.
WAVES = ([100] * 10 + [104, 108, 112, 116, 120] + [114, 108, 102, 96, 92]) * 4
FLAT = [100] * 60


class TestIntervals(unittest.TestCase):
    def test_wilson_wide_for_small_sample(self):
        lo, hi = wilson_interval(1, 1)
        self.assertLess(lo, 0.3)   # 1/1 wins proves almost nothing
        self.assertEqual(hi, 1.0)

    def test_wilson_narrows_with_more_trades(self):
        small = wilson_interval(6, 10)
        large = wilson_interval(60, 100)
        self.assertGreater(small[1] - small[0], large[1] - large[0])

    def test_wilson_none_and_invalid(self):
        self.assertIsNone(wilson_interval(0, 0))
        with self.assertRaises(HonestyError):
            wilson_interval(3, 2)

    def test_expectancy_interval_includes_zero(self):
        out = expectancy_interval([1000.0, -900.0, 800.0, -700.0])
        self.assertTrue(out["includes_zero"])

    def test_expectancy_interval_needs_two_trades(self):
        self.assertIsNone(expectancy_interval([500.0]))


class TestAuditResult(unittest.TestCase):
    def test_no_trades_is_severe(self):
        result = run_backtest(bars_from_closes(FLAT), cfg())
        flags = audit_result(result)
        self.assertEqual([f.code for f in flags], ["no_trades"])
        self.assertEqual(flags[0].severity, "severe")

    def test_few_trades_flagged(self):
        result = run_backtest(bars_from_closes(WAVES), cfg())
        codes = [f.code for f in audit_result(result)]
        self.assertTrue(
            "very_few_trades" in codes or "few_trades" in codes,
            f"expected a trade-count flag, got {codes} "
            f"({len(result.trades)} trades)")


class TestSplitAndWalkForward(unittest.TestCase):
    def test_split_is_chronological(self):
        bars = bars_from_closes(WAVES)
        split = chronological_split(bars, 0.6, cfg())
        self.assertLess(split["in_sample"]["last_date"],
                        split["out_of_sample"]["first_date"])
        self.assertEqual(split["cut_date"],
                         split["out_of_sample"]["first_date"])

    def test_split_rejects_bad_fraction_and_unsorted(self):
        bars = bars_from_closes(WAVES)
        with self.assertRaises(HonestyError):
            chronological_split(bars, 1.0, cfg())
        with self.assertRaises(HonestyError):
            chronological_split(list(reversed(bars)), 0.6, cfg())

    def test_walk_forward_folds_in_order(self):
        bars = bars_from_closes(WAVES * 2)
        wf = walk_forward(bars, 3, cfg())
        self.assertEqual(len(wf["folds"]), 3)
        starts = [f["first_date"] for f in wf["folds"]]
        self.assertEqual(starts, sorted(starts))
        histories = [f["history_bars_before_window"] for f in wf["folds"]]
        self.assertEqual(histories, sorted(histories))

    def test_walk_forward_rejects_too_many_folds(self):
        with self.assertRaises(HonestyError):
            walk_forward(bars_from_closes([100] * 6), 5, cfg())


class TestSensitivity(unittest.TestCase):
    def test_reports_every_combo_and_no_winner(self):
        out = parameter_sensitivity(
            bars_from_closes(WAVES), cfg(),
            fast_values=(3, 5), slow_values=(8, 13))
        self.assertEqual(len(out["combinations"]), 4)
        self.assertNotIn("best", out)
        for row in out["combinations"]:
            self.assertIn("net_pnl_inr", row)

    def test_rejects_search_grid(self):
        with self.assertRaises(HonestyError):
            parameter_sensitivity(
                bars_from_closes(WAVES), cfg(),
                fast_values=range(2, 12), slow_values=range(15, 25))


class TestFullAudit(unittest.TestCase):
    def test_flat_market_verdict_insufficient(self):
        report = audit_backtest(bars_from_closes(FLAT), cfg())
        self.assertEqual(report["evidence_strength"], "insufficient")
        self.assertIn("no_trades", [f["code"] for f in report["flags"]])

    def test_verdict_never_above_moderate(self):
        report = audit_backtest(bars_from_closes(WAVES * 3), cfg())
        self.assertIn(report["evidence_strength"],
                      ("insufficient", "weak", "moderate"))
        self.assertIn("capped at 'moderate'", report["verdict_note"])

    def test_sample_sized_data_is_not_strong_evidence(self):
        # 60 bars like the labelled DEMO sample: whatever happens, the
        # audit must not call it moderate-or-better on so few trades.
        report = audit_backtest(bars_from_closes(WAVES[:60]), cfg())
        self.assertIn(report["evidence_strength"], ("insufficient", "weak"))


if __name__ == "__main__":
    unittest.main()
