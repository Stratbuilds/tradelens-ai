"""Tests for the Day 3 price pipeline. All fixture prices are invented."""

import json
import tempfile
import unittest
import zipfile
from datetime import date
from pathlib import Path

from src.prices import (
    PriceBar,
    PriceDataError,
    coverage,
    detect_layout,
    ingest,
    load_universe,
    merge_bars,
    parse_bhavcopy,
    parse_date,
)

UDIFF = """TradDt,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol
2026-12-21,RELIANCE,EQ,1000,1020,995,1010,1500000
2026-12-21,RELIANCE,BE,1000,1020,995,1010,1000
2026-12-21,OTHERCO,EQ,100,110,95,105,5000
2026-12-21,BROKEN,EQ,100,90,95,105,5000
"""
LEGACY = """SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,TOTTRDQTY,TIMESTAMP
TCS,EQ,4000,4050,3980,4020,800000,21-Dec-2026
"""
FULL = """SYMBOL,SERIES,DATE1,PREV_CLOSE,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,LAST_PRICE,CLOSE_PRICE,AVG_PRICE,TTL_TRD_QNTY,TURNOVER_LACS,NO_OF_TRADES,DELIV_QTY,DELIV_PER
INFY,EQ,21-Dec-2026,1495,1500,1520,1490,1510,1510,1505,2000000,30000,50000,900000,45
"""


def _write(tmp: str, name: str, text: str) -> Path:
    path = Path(tmp) / name
    path.write_text(text, encoding="utf-8")
    return path


class TestLayouts(unittest.TestCase):
    def test_detect_three_layouts(self):
        self.assertEqual(detect_layout(["TradDt", "TckrSymb"]), "udiff")
        self.assertEqual(detect_layout(["SYMBOL", "OPEN"]), "legacy")
        self.assertEqual(detect_layout(["SYMBOL", "OPEN_PRICE"]), "full")

    def test_unknown_layout_rejected(self):
        with self.assertRaises(PriceDataError):
            detect_layout(["foo", "bar"])

    def test_parse_dates(self):
        self.assertEqual(parse_date("2026-12-21"), date(2026, 12, 21))
        self.assertEqual(parse_date("21-Dec-2026"), date(2026, 12, 21))
        with self.assertRaises(PriceDataError):
            parse_date("not-a-date")


class TestParseBhavcopy(unittest.TestCase):
    def test_udiff_filters_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "bhav.csv", UDIFF)
            bars, report = parse_bhavcopy(path, universe=["RELIANCE", "BROKEN"])
            self.assertEqual([b.symbol for b in bars], ["RELIANCE"])
            self.assertEqual(report.layout, "udiff")
            self.assertEqual(report.rows_in, 4)
            self.assertEqual(report.skipped_non_equity, 1)      # BE series
            self.assertEqual(report.skipped_outside_universe, 1)  # OTHERCO
            self.assertEqual(len(report.invalid_rows), 1)       # BROKEN: high<low etc.
            self.assertIn("BROKEN", report.invalid_rows[0])
            self.assertEqual(len(report.sha256), 64)

    def test_legacy_and_full_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            bars, report = parse_bhavcopy(_write(tmp, "legacy.csv", LEGACY))
            self.assertEqual((report.layout, bars[0].symbol, bars[0].close),
                             ("legacy", "TCS", 4020.0))
            bars, report = parse_bhavcopy(_write(tmp, "full.csv", FULL))
            self.assertEqual((report.layout, bars[0].symbol, bars[0].volume),
                             ("full", "INFY", 2000000))

    def test_zip_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "BhavCopy_NSE_CM_0_0_0_20261221_F_0000.csv.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("inner.csv", UDIFF)
            bars, report = parse_bhavcopy(zpath, universe=["RELIANCE"])
            self.assertEqual(len(bars), 1)
            self.assertEqual(report.layout, "udiff")


class TestBarValidation(unittest.TestCase):
    def test_valid_bar(self):
        bar = PriceBar(date(2026, 12, 21), "X", 100, 110, 95, 105, 1000)
        self.assertEqual(bar.validate(), [])

    def test_close_outside_range_and_negative_volume(self):
        bar = PriceBar(date(2026, 12, 21), "X", 100, 110, 95, 115, -1)
        problems = " ".join(bar.validate())
        self.assertIn("close", problems)
        self.assertIn("volume", problems)


class TestMergeAndCoverage(unittest.TestCase):
    def _bar(self, close=1010.0):
        return PriceBar(date(2026, 12, 21), "RELIANCE", 1000, 1020, 995, close, 10)

    def test_identical_duplicates_deduped(self):
        self.assertEqual(len(merge_bars([[self._bar()], [self._bar()]])), 1)

    def test_conflicting_duplicates_rejected(self):
        with self.assertRaises(PriceDataError):
            merge_bars([[self._bar(1010.0)], [self._bar(1011.0)]])

    def test_coverage_reports_gaps(self):
        cov = coverage([self._bar()], ["RELIANCE", "TCS"])
        self.assertEqual(cov["symbols_missing_entirely"], ["TCS"])
        self.assertEqual(cov["missing_symbols_by_date"], {"2026-12-21": ["TCS"]})
        self.assertEqual(cov["trading_days"], 1)


class TestUniverseAndIngest(unittest.TestCase):
    def test_repo_universe_loads(self):
        universe = load_universe(Path("data/universe.csv"))
        self.assertEqual(len(universe), 20)
        self.assertIn("RELIANCE", universe)

    def test_ingest_writes_output_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = _write(tmp, "sample.csv", UDIFF)
            out = Path(tmp) / "processed" / "prices.csv"
            manifest_path = Path(tmp) / "processed" / "prices.manifest.json"
            manifest = ingest([src], out, manifest_path,
                              ["RELIANCE", "TCS"], is_sample=True)
            self.assertTrue(out.exists())
            self.assertEqual(json.loads(manifest_path.read_text()), manifest)
            self.assertTrue(manifest["is_sample"])
            self.assertIn("unadjusted", manifest["price_adjustment"])
            self.assertIn("SAMPLE", manifest["source"])
            self.assertEqual(manifest["coverage"]["rows"], 1)
            self.assertEqual(manifest["coverage"]["symbols_missing_entirely"], ["TCS"])
            lines = out.read_text().strip().splitlines()
            self.assertEqual(lines[0], "date,symbol,open,high,low,close,volume")
            self.assertIn("2026-12-21,RELIANCE,1000.00,1020.00,995.00,1010.00,1500000",
                          lines[1])

    def test_ingest_with_nothing_kept_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = _write(tmp, "sample.csv", UDIFF)
            with self.assertRaises(PriceDataError):
                ingest([src], Path(tmp) / "o.csv", Path(tmp) / "m.json", ["ZZZZZ"])


if __name__ == "__main__":
    unittest.main()
