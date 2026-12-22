"""Tests for the Day 2 trade journal model. Run: python -m unittest discover -s tests"""

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.journal import Journal, Trade, TradeValidationError

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_paper_trades.csv"


def make_trade(**overrides) -> Trade:
    base = dict(
        trade_id="T1",
        symbol="RELIANCE",
        direction="LONG",
        entry_date=date(2026, 11, 2),
        entry_price=2480.0,
        quantity=10,
        stop_loss=2420.0,
        target=2600.0,
        setup_type="breakout",
        reason="Price closed above recent resistance with strong volume",
    )
    base.update(overrides)
    return Trade(**base)


class TestTradeValidation(unittest.TestCase):
    def test_valid_long_trade(self):
        self.assertEqual(make_trade().validate(), [])

    def test_reason_is_required_in_plain_words(self):
        errors = make_trade(reason="looks good").validate()
        self.assertTrue(any("reason" in e for e in errors))

    def test_long_stop_must_be_below_entry(self):
        errors = make_trade(stop_loss=2500.0).validate()
        self.assertTrue(any("stop_loss must be below" in e for e in errors))

    def test_short_stop_and_target_sides(self):
        trade = make_trade(direction="SHORT", stop_loss=2420.0, target=2600.0)
        errors = trade.validate()
        self.assertTrue(any("stop_loss must be above" in e for e in errors))
        self.assertTrue(any("target must be below" in e for e in errors))

    def test_exit_cannot_predate_entry(self):
        trade = make_trade(exit_date=date(2026, 11, 1), exit_price=2500.0)
        self.assertTrue(any("before entry_date" in e for e in trade.validate()))

    def test_exit_fields_come_as_a_set(self):
        trade = make_trade(exit_price=2500.0)
        self.assertTrue(any("given together" in e for e in trade.validate()))

    def test_unknown_setup_type_rejected(self):
        errors = make_trade(setup_type="gut_feeling").validate()
        self.assertTrue(any("setup_type" in e for e in errors))

    def test_moved_stop_must_record_original(self):
        trade = make_trade(stop_moved=True)  # original defaults to current stop
        self.assertTrue(any("stop_moved" in e for e in trade.validate()))


class TestDerivedValues(unittest.TestCase):
    def test_planned_risk_and_reward_risk(self):
        trade = make_trade()
        self.assertEqual(trade.planned_risk_inr, 600.0)       # (2480-2420) x 10
        self.assertEqual(trade.planned_reward_inr, 1200.0)    # (2600-2480) x 10
        self.assertEqual(trade.reward_risk_ratio, 2.0)

    def test_long_gross_pnl_and_r_multiple(self):
        trade = make_trade(exit_date=date(2026, 11, 9), exit_price=2595.0,
                           exit_reason="target")
        self.assertEqual(trade.gross_pnl_inr, 1150.0)
        self.assertEqual(trade.r_multiple, 1.92)
        self.assertEqual(trade.holding_days, 7)

    def test_short_gross_pnl(self):
        trade = make_trade(direction="SHORT", entry_price=512.0, quantity=40,
                           stop_loss=526.0, target=484.0,
                           exit_date=date(2026, 11, 12), exit_price=490.0,
                           exit_reason="manual")
        self.assertEqual(trade.gross_pnl_inr, 880.0)  # (512-490) x 40

    def test_open_trade_has_no_pnl(self):
        trade = make_trade()
        self.assertEqual(trade.status, "open")
        self.assertIsNone(trade.gross_pnl_inr)
        self.assertIsNone(trade.r_multiple)


class TestJournal(unittest.TestCase):
    def test_duplicate_trade_id_rejected(self):
        journal = Journal([make_trade()])
        with self.assertRaises(TradeValidationError):
            journal.add(make_trade())

    def test_sample_dataset_loads_and_is_labelled(self):
        journal = Journal.from_csv(SAMPLE_CSV)
        summary = journal.summary()
        self.assertEqual(summary["total_trades"], 12)
        self.assertEqual(summary["open_trades"], 2)
        self.assertEqual(summary["closed_trades"], 10)
        # Every sample row must stay labelled sample — never real record.
        self.assertEqual(summary["sample_trades"], 12)
        self.assertEqual(summary["gross_paper_pnl_inr_closed"], 3413.0)

    def test_bad_csv_row_reports_line_number(self):
        bad = (
            "trade_id,symbol,exchange,direction,entry_date,entry_price,quantity,"
            "stop_loss,target,setup_type,reason\n"
            "X1,RELIANCE,NSE,LONG,2026-11-02,2480,10,2500,2600,breakout,"
            "Stop is on the wrong side here\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            fh.write(bad)
            path = fh.name
        with self.assertRaises(TradeValidationError) as ctx:
            Journal.from_csv(path)
        self.assertIn("line 2", str(ctx.exception))

    def test_csv_round_trip(self):
        journal = Journal.from_csv(SAMPLE_CSV)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "roundtrip.csv"
            journal.to_csv(out)
            reloaded = Journal.from_csv(out)
        self.assertEqual(len(reloaded), 12)
        self.assertEqual(reloaded.summary(), journal.summary())


if __name__ == "__main__":
    unittest.main()
