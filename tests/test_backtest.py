"""Day 8 tests: backtest engine v1 (costs, no lookahead, honest fills)."""

import unittest
from datetime import date, timedelta

from src.backtest import (
    BacktestConfig,
    BacktestError,
    CostModel,
    crossover_signals,
    run_backtest,
)
from src.prices import PriceBar

START = date(2026, 1, 5)  # a Monday; only ordering matters


def bars_from_closes(closes, opens=None, highs=None, lows=None, symbol="DEMO"):
    bars = []
    for i, close in enumerate(closes):
        open_ = opens[i] if opens else close
        high = highs[i] if highs else max(open_, close) + 0.5
        low = lows[i] if lows else min(open_, close) - 0.5
        bars.append(PriceBar(
            date=START + timedelta(days=i), symbol=symbol,
            open=float(open_), high=float(high), low=float(low),
            close=float(close), volume=100_000,
        ))
    return bars


# Flat, then rising (fast EMA crosses up), then falling (crosses down).
CROSS_CLOSES = [100] * 10 + [102, 104, 106, 108, 110, 112, 114, 116] + \
               [112, 108, 104, 100, 96, 92, 88, 84]
ZERO_COSTS = CostModel(brokerage_pct=0.0, brokerage_cap_inr=None,
                       other_charges_pct=0.0, slippage_bps=0.0)


def cfg(**kw):
    kw.setdefault("ema_fast", 3)
    kw.setdefault("ema_slow", 6)
    kw.setdefault("costs", ZERO_COSTS)
    return BacktestConfig(**kw)


class SignalTests(unittest.TestCase):
    def test_crossover_signals_enter_then_exit(self):
        signals = crossover_signals(bars_from_closes(CROSS_CLOSES), 3, 6)
        self.assertIn("enter", signals)
        self.assertIn("exit", signals)
        self.assertLess(signals.index("enter"), signals.index("exit"))

    def test_signals_are_prefix_invariant_no_lookahead(self):
        bars = bars_from_closes(CROSS_CLOSES)
        full = crossover_signals(bars, 3, 6)
        for cut in (12, 18, 22):
            self.assertEqual(crossover_signals(bars[:cut], 3, 6), full[:cut])

    def test_no_signal_during_warmup(self):
        signals = crossover_signals(bars_from_closes(CROSS_CLOSES), 3, 6)
        self.assertTrue(all(s is None for s in signals[:6]))


class FillTests(unittest.TestCase):
    def test_entry_fills_next_bar_open_not_signal_close(self):
        bars = bars_from_closes(CROSS_CLOSES)
        result = run_backtest(bars, cfg())
        self.assertEqual(len(result.trades), 1)
        trade = result.trades[0]
        signal_idx = crossover_signals(bars, 3, 6).index("enter")
        self.assertEqual(trade.signal_date, bars[signal_idx].date)
        self.assertEqual(trade.entry_date, bars[signal_idx + 1].date)
        self.assertEqual(trade.entry_reference_price, bars[signal_idx + 1].open)
        self.assertEqual(trade.exit_reason, "ema_cross_down")

    def test_costs_and_slippage_reduce_net_below_gross(self):
        bars = bars_from_closes(CROSS_CLOSES)
        free = run_backtest(bars, cfg()).trades[0]
        costly = run_backtest(bars, cfg(costs=CostModel())).trades[0]
        self.assertEqual(free.net_pnl_inr, free.gross_pnl_inr)
        self.assertLess(costly.net_pnl_inr, costly.gross_pnl_inr)
        self.assertGreater(costly.entry_fill_price, costly.entry_reference_price)
        self.assertLess(costly.exit_fill_price, costly.exit_reference_price)
        self.assertGreater(costly.total_costs_inr, 0)
        # Net = gross - all-in costs (charges + slippage drag), to rounding.
        self.assertAlmostEqual(
            costly.gross_pnl_inr - costly.total_costs_inr,
            costly.net_pnl_inr, delta=0.05,
        )

    def test_brokerage_cap_applies(self):
        costs = CostModel(brokerage_pct=0.01, brokerage_cap_inr=20.0,
                          other_charges_pct=0.0)
        self.assertEqual(costs.charges(1_000_000), 20.0)
        self.assertEqual(costs.charges(1_000), 10.0)

    def test_position_sizing_floors_and_respects_fraction(self):
        bars = bars_from_closes(CROSS_CLOSES)
        result = run_backtest(bars, cfg(initial_capital_inr=10_000,
                                        position_fraction=0.25))
        trade = result.trades[0]
        self.assertLessEqual(trade.entry_fill_price * trade.quantity, 2_500)
        self.assertGreater(
            trade.entry_fill_price * (trade.quantity + 1), 2_500 - trade.entry_fill_price
        )

    def test_unaffordable_signal_is_skipped_not_faked(self):
        bars = bars_from_closes([100_000] * 10 + [102_000, 104_000, 106_000])
        result = run_backtest(bars, cfg(initial_capital_inr=1_000))
        self.assertEqual(result.trades, [])
        self.assertGreaterEqual(result.skipped_signals, 1)
        self.assertEqual(result.summary()["final_equity_inr"], 1_000)


class StopTargetTests(unittest.TestCase):
    def _rising_bars_with(self, **overrides):
        closes = [100] * 10 + [102, 104, 106, 108, 110, 112]
        return bars_from_closes(closes, **overrides)

    def test_stop_loss_exit_at_stop_price(self):
        # After entry (~104), a bar dips to 90: 5% stop must trigger.
        closes = [100] * 10 + [102, 104, 106, 100, 100, 100]
        lows = [99.5] * 13 + [90.0, 99.5, 99.5]
        result = run_backtest(bars_from_closes(closes, lows=lows),
                              cfg(stop_loss_pct=0.05))
        self.assertEqual(result.trades[0].exit_reason, "stop_loss")
        entry = result.trades[0].entry_fill_price
        self.assertAlmostEqual(result.trades[0].exit_reference_price,
                               entry * 0.95, places=3)

    def test_gap_through_stop_fills_at_worse_open(self):
        closes = [100] * 10 + [102, 104, 106, 80, 80, 80]
        opens = [100] * 10 + [100, 102, 104, 80, 80, 80]
        result = run_backtest(bars_from_closes(closes, opens=opens),
                              cfg(stop_loss_pct=0.05))
        trade = result.trades[0]
        self.assertEqual(trade.exit_reason, "stop_loss")
        self.assertEqual(trade.exit_reference_price, 80.0)  # not the stop price

    def test_same_bar_stop_and_target_assumes_stop_first(self):
        closes = [100] * 10 + [102, 104, 106, 106, 106]
        highs = [100.5] * 10 + [102.5, 104.5, 106.5, 130.0, 106.5]
        lows = [99.5] * 10 + [101.5, 103.5, 105.5, 80.0, 105.5]
        result = run_backtest(
            bars_from_closes(closes, highs=highs, lows=lows),
            cfg(stop_loss_pct=0.05, target_pct=0.05),
        )
        self.assertEqual(result.trades[0].exit_reason, "stop_loss")

    def test_target_exit(self):
        closes = [100] * 10 + [102, 104, 106, 108, 110, 112, 114]
        result = run_backtest(bars_from_closes(closes), cfg(target_pct=0.03))
        self.assertEqual(result.trades[0].exit_reason, "target")

    def test_time_exit(self):
        result = run_backtest(self._rising_bars_with(), cfg(max_holding_bars=2))
        self.assertEqual(result.trades[0].exit_reason, "time_exit")
        self.assertEqual(result.trades[0].holding_bars, 2)

    def test_open_position_force_closed_at_end_of_data(self):
        result = run_backtest(self._rising_bars_with(), cfg())
        trade = result.trades[-1]
        self.assertEqual(trade.exit_reason, "end_of_data")
        summary = result.summary()
        self.assertEqual(summary["final_equity_inr"],
                         result.equity_curve[-1].equity_inr)
        self.assertEqual(result.equity_curve[-1].position_value_inr, 0.0)


class SummaryTests(unittest.TestCase):
    def test_equity_curve_one_point_per_bar_and_drawdown(self):
        bars = bars_from_closes(CROSS_CLOSES)
        result = run_backtest(bars, cfg())
        self.assertEqual(len(result.equity_curve), len(bars))
        summary = result.summary()
        self.assertGreaterEqual(summary["max_drawdown_pct"], 0)
        self.assertEqual(summary["trade_count"], 1)
        self.assertIsNone(summary["cagr_pct"])  # < 1 year: not annualised

    def test_flat_market_no_trades_equity_unchanged(self):
        result = run_backtest(bars_from_closes([100] * 30), cfg())
        summary = result.summary()
        self.assertEqual(summary["trade_count"], 0)
        self.assertEqual(summary["final_equity_inr"], 100_000)
        self.assertIsNone(summary["win_rate_pct"])
        self.assertIsNone(summary["profit_factor"])

    def test_insufficient_history_no_trades_not_an_error(self):
        result = run_backtest(bars_from_closes([100, 101, 102]),
                              BacktestConfig())  # default EMA 20/50
        self.assertEqual(result.trades, [])
        self.assertEqual(result.summary()["total_return_pct"], 0.0)


class ValidationTests(unittest.TestCase):
    def test_bad_config_rejected(self):
        bars = bars_from_closes(CROSS_CLOSES)
        for bad in (cfg(ema_fast=6, ema_slow=6), cfg(position_fraction=1.5),
                    cfg(initial_capital_inr=0), cfg(stop_loss_pct=1.5),
                    cfg(costs=CostModel(slippage_bps=-1))):
            with self.assertRaises(BacktestError):
                run_backtest(bars, bad)

    def test_mixed_symbols_and_unsorted_bars_rejected(self):
        bars = bars_from_closes(CROSS_CLOSES)
        bars[3] = PriceBar(date=bars[3].date, symbol="OTHER", open=100,
                           high=101, low=99, close=100, volume=1)
        with self.assertRaises(BacktestError):
            run_backtest(bars, cfg())
        shuffled = bars_from_closes(CROSS_CLOSES)
        shuffled[5], shuffled[6] = shuffled[6], shuffled[5]
        with self.assertRaises(BacktestError):
            run_backtest(shuffled, cfg())

    def test_empty_bars_rejected(self):
        with self.assertRaises(BacktestError):
            run_backtest([], cfg())


if __name__ == "__main__":
    unittest.main()
