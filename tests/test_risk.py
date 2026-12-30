"""Day 7 tests: risk-rule checker (INR position sizing + rule audits)."""

import unittest
from datetime import date

from src.journal import Journal, Trade
from src.risk import (
    RiskConfig, RiskError, check_journal, check_trade, position_size,
)

CONFIG = RiskConfig(capital_inr=100_000.0)  # 1% risk = INR 1,000 budget


def make_trade(**overrides):
    base = dict(
        trade_id="T1", symbol="RELIANCE", direction="LONG",
        entry_date=date(2026, 11, 2), entry_price=500.0, quantity=50,
        stop_loss=480.0, target=560.0, setup_type="breakout",
        reason="Price closed above resistance with strong volume today",
        is_sample=True)
    base.update(overrides)
    return Trade(**base)


def codes(check):
    return [v.code for v in check.violations]


class TestPositionSize(unittest.TestCase):
    def test_worked_example_both_constraints_equal(self):
        # INR 1L capital, 1% = 1,000 budget, risk/share 20 -> 50 by risk;
        # 25% cap = 25,000 / 500 -> 50 by cap.
        sizing = position_size(500.0, 480.0, CONFIG)
        self.assertEqual(sizing.suggested_quantity, 50)
        self.assertEqual(sizing.binding_constraint, "both")
        self.assertEqual(sizing.planned_risk_inr, 1000.0)
        self.assertEqual(sizing.position_value_inr, 25_000.0)
        self.assertEqual(sizing.unused_risk_budget_inr, 0.0)

    def test_risk_budget_binds_with_wide_stop(self):
        # Risk/share 50 -> 20 shares by risk; cap allows 50.
        sizing = position_size(500.0, 450.0, CONFIG)
        self.assertEqual(sizing.suggested_quantity, 20)
        self.assertEqual(sizing.binding_constraint, "risk_budget")
        self.assertLessEqual(sizing.planned_risk_inr, sizing.risk_budget_inr)

    def test_position_cap_binds_with_tight_stop(self):
        # Risk/share 2 -> 500 shares by risk, but cap allows only 50:
        # a tight stop must not become an excuse for a huge position.
        sizing = position_size(500.0, 498.0, CONFIG)
        self.assertEqual(sizing.suggested_quantity, 50)
        self.assertEqual(sizing.binding_constraint, "position_cap")
        self.assertEqual(sizing.planned_risk_inr, 100.0)

    def test_rounds_down_never_exceeds_budget(self):
        sizing = position_size(333.0, 300.0, CONFIG)  # 1000/33 = 30.3
        self.assertEqual(sizing.quantity_by_risk, 30)
        self.assertLessEqual(sizing.planned_risk_inr, 1000.0)
        self.assertGreater(sizing.unused_risk_budget_inr, 0)

    def test_lot_size_rounds_down_to_whole_lots(self):
        sizing = position_size(500.0, 480.0, CONFIG, lot_size=25)
        self.assertEqual(sizing.suggested_quantity, 50)
        sizing = position_size(500.0, 470.0, CONFIG, lot_size=25)
        self.assertEqual(sizing.quantity_by_risk, 33)
        self.assertEqual(sizing.suggested_quantity, 25)

    def test_zero_quantity_when_one_share_breaks_budget(self):
        # Risk/share INR 2,000 > INR 1,000 budget.
        sizing = position_size(5000.0, 3000.0, CONFIG)
        self.assertEqual(sizing.suggested_quantity, 0)
        self.assertTrue(sizing.notes)

    def test_short_side_stop_above_entry_sizes_the_same(self):
        sizing = position_size(500.0, 520.0, CONFIG)
        self.assertEqual(sizing.suggested_quantity, 50)
        self.assertEqual(sizing.risk_per_share_inr, 20.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(RiskError):
            position_size(500.0, 500.0, CONFIG)      # zero risk/share
        with self.assertRaises(RiskError):
            position_size(-500.0, 480.0, CONFIG)
        with self.assertRaises(RiskError):
            position_size(500.0, 480.0, CONFIG, lot_size=0)
        with self.assertRaises(RiskError):
            RiskConfig(capital_inr=0)
        with self.assertRaises(RiskError):
            RiskConfig(capital_inr=100_000, max_risk_pct_per_trade=101)


class TestCheckTrade(unittest.TestCase):
    def test_clean_trade_passes(self):
        check = check_trade(make_trade(), CONFIG)
        self.assertEqual(check.status, "pass")
        self.assertEqual(check.violations, ())
        self.assertEqual(check.risk_pct_of_capital, 1.0)
        self.assertEqual(check.suggested_quantity, 50)

    def test_oversized_quantity_fails_risk_rule(self):
        check = check_trade(make_trade(quantity=100), CONFIG)
        self.assertEqual(check.status, "fail")
        self.assertIn("risk_per_trade_exceeded", codes(check))
        self.assertIn("position_too_large", codes(check))
        self.assertIn("quantity_above_suggested_size", codes(check))
        self.assertEqual(check.planned_risk_inr, 2000.0)

    def test_exactly_at_limit_is_not_a_violation(self):
        check = check_trade(make_trade(quantity=50), CONFIG)
        self.assertNotIn("risk_per_trade_exceeded", codes(check))
        self.assertNotIn("position_too_large", codes(check))

    def test_poor_reward_risk_warns_then_fails_below_one(self):
        warn = check_trade(make_trade(target=524.0), CONFIG)   # RR 1.2
        self.assertIn("poor_reward_risk", codes(warn))
        self.assertEqual(warn.status, "warn")
        fail = check_trade(make_trade(target=510.0), CONFIG)   # RR 0.5
        self.assertEqual(fail.status, "fail")

    def test_stop_too_wide_and_too_tight(self):
        wide = check_trade(make_trade(stop_loss=450.0, quantity=20,
                                      target=600.0), CONFIG)
        self.assertIn("stop_too_wide", codes(wide))            # 10% stop
        tight = check_trade(make_trade(stop_loss=499.0, quantity=50),
                            CONFIG)
        self.assertIn("stop_too_tight", codes(tight))          # 0.2% stop

    def test_stop_widened_after_entry_fails(self):
        # Original stop 490 (risk 500), moved to 480 (risk 1,000).
        check = check_trade(make_trade(original_stop_loss=490.0,
                                       stop_moved=True), CONFIG)
        self.assertIn("risk_increased_by_stop_move", codes(check))
        self.assertEqual(check.status, "fail")
        self.assertEqual(check.original_planned_risk_inr, 500.0)

    def test_stop_moved_closer_is_info_not_failure(self):
        check = check_trade(make_trade(stop_loss=490.0, target=560.0,
                                       original_stop_loss=480.0,
                                       stop_moved=True), CONFIG)
        self.assertIn("stop_moved_closer", codes(check))
        self.assertEqual(check.status, "pass")

    def test_zero_suggested_quantity_flagged(self):
        check = check_trade(make_trade(entry_price=5000.0, stop_loss=3000.0,
                                       target=8000.0, quantity=1), CONFIG)
        self.assertIn("suggested_quantity_zero", codes(check))
        self.assertEqual(check.status, "fail")


class TestCheckJournal(unittest.TestCase):
    def test_sample_journal_against_one_lakh_capital(self):
        journal = Journal.from_csv("data/sample_paper_trades.csv")
        report = check_journal(journal.trades, CONFIG)
        self.assertEqual(report.summary["trades_checked"], 12)
        self.assertEqual(report.open_trade_count, 2)  # S011, S012
        # Open risk: S011 45x6=270 + S012 55x5=275.
        self.assertEqual(report.total_open_risk_inr, 545.0)
        # S007 widened its stop (3470 -> 3450): must be caught.
        s007 = next(c for c in report.trade_checks if c.trade_id == "S007")
        self.assertIn("risk_increased_by_stop_move", codes(s007))
        self.assertEqual(s007.status, "fail")

    def test_total_open_risk_limit(self):
        # Seven open trades each risking exactly 1% = 7% > 6% limit,
        # even though every single trade passes on its own.
        trades = [make_trade(trade_id=f"T{i}", symbol=f"SYM{i}")
                  for i in range(7)]
        report = check_journal(trades, CONFIG)
        self.assertTrue(all(c.status == "pass"
                            for c in report.trade_checks))
        self.assertIn("total_open_risk_exceeded",
                      [v.code for v in report.violations])

    def test_symbol_exposure_limit_aggregates_same_symbol(self):
        # Two 25%-of-capital positions in one symbol = 50% > 30% limit.
        trades = [make_trade(trade_id="A"), make_trade(trade_id="B")]
        report = check_journal(trades, CONFIG)
        self.assertEqual(report.symbol_exposure_inr["RELIANCE"], 50_000.0)
        self.assertIn("symbol_exposure_exceeded",
                      [v.code for v in report.violations])

    def test_daily_risk_limit(self):
        # Four trades entered the same day at 1% each = 4% > 3% daily.
        trades = [make_trade(trade_id=f"T{i}", symbol=f"SYM{i}",
                             exit_date=date(2026, 11, 9), exit_price=520.0,
                             exit_reason="manual")
                  for i in range(4)]
        report = check_journal(trades, CONFIG)
        self.assertIn("daily_risk_exceeded",
                      [v.code for v in report.violations])
        # Closed trades carry no open risk.
        self.assertEqual(report.total_open_risk_inr, 0.0)

    def test_report_serialises_to_plain_dict(self):
        report = check_journal([make_trade()], CONFIG)
        data = report.to_dict()
        self.assertEqual(data["schema_version"], "1.0")
        self.assertEqual(data["trade_checks"][0]["status"], "pass")
        self.assertIn("stop-loss does not guarantee",
                      data["summary"]["note"])


if __name__ == "__main__":
    unittest.main()
