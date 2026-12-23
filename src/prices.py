"""NSE end-of-day price pipeline for TradeLens AI (Day 3).

What this does
--------------
Ingests NSE bhavcopy files that the user has downloaded *manually* from
NSE's All Reports page, filters them to a small liquid-stock universe,
normalises three bhavcopy layouts (UDiFF, legacy, full) into one tidy
OHLCV table, validates every bar, and writes a source manifest recording
exactly which files the numbers came from (SHA-256, row counts, dates).

What this deliberately does NOT do
----------------------------------
- No automated downloading/scraping of nseindia.com. NSE's Terms of Use
  prohibit systematic automated collection, and its Data Sharing &
  Usage Policy requires a signed agreement for redistribution. So the
  download step is manual, raw files stay local (`data/raw/`, gitignored),
  and this repo ships no real price history.
- No price adjustment. Bhavcopy prices are unadjusted: splits, bonuses
  and dividends create artificial jumps. Every output and manifest says
  so, and later backtests must carry that limitation until an adjustment
  step exists.
- No prediction. Prices describe the past; nothing here forecasts.

Universe note: `data/universe.csv` is a hand-picked list of liquid
large-cap NSE symbols chosen on 23 Dec 2026. It is NOT an official index
constituent list, and using today's liquid names for past periods carries
survivorship bias. The manifest records the universe used for each run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_UNIVERSE_PATH = Path("data/universe.csv")
EQUITY_SERIES = ("EQ",)

# Column aliases across the three bhavcopy layouts.
# UDiFF (from 8 Jul 2024): TradDt, TckrSymb, SctySrs, OpnPric, ...
# Legacy (pre-Jul 2024):   TIMESTAMP, SYMBOL, SERIES, OPEN, ...
# Full bhavcopy:           DATE1, SYMBOL, SERIES, OPEN_PRICE, ...
_ALIASES = {
    "date": ("TradDt", "TIMESTAMP", "DATE1", "date"),
    "symbol": ("TckrSymb", "SYMBOL", "symbol"),
    "series": ("SctySrs", "SERIES", "series"),
    "open": ("OpnPric", "OPEN", "OPEN_PRICE", "open"),
    "high": ("HghPric", "HIGH", "HIGH_PRICE", "high"),
    "low": ("LwPric", "LOW", "LOW_PRICE", "low"),
    "close": ("ClsPric", "CLOSE", "CLOSE_PRICE", "close"),
    "volume": ("TtlTradgVol", "TOTTRDQTY", "TTL_TRD_QNTY", "volume"),
}
_DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y", "%d/%m/%Y", "%d-%m-%Y")


class PriceDataError(ValueError):
    """Raised when price input cannot be trusted as-is."""


@dataclass(frozen=True)
class PriceBar:
    date: date
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: int

    def validate(self) -> list[str]:
        errors: list[str] = []
        for name in ("open", "high", "low", "close"):
            if getattr(self, name) <= 0:
                errors.append(f"{name} must be > 0, got {getattr(self, name)}")
        if self.volume < 0:
            errors.append(f"volume must be >= 0, got {self.volume}")
        if self.high < self.low:
            errors.append(f"high {self.high} < low {self.low}")
        if not (self.low <= self.open <= self.high):
            errors.append(f"open {self.open} outside [low {self.low}, high {self.high}]")
        if not (self.low <= self.close <= self.high):
            errors.append(f"close {self.close} outside [low {self.low}, high {self.high}]")
        return errors

    def as_row(self) -> dict:
        return {
            "date": self.date.isoformat(),
            "symbol": self.symbol,
            "open": f"{self.open:.2f}",
            "high": f"{self.high:.2f}",
            "low": f"{self.low:.2f}",
            "close": f"{self.close:.2f}",
            "volume": self.volume,
        }


@dataclass
class FileReport:
    path: str
    sha256: str
    bytes: int
    layout: str
    rows_in: int = 0
    rows_kept: int = 0
    skipped_non_equity: int = 0
    skipped_outside_universe: int = 0
    invalid_rows: list[str] = None

    def __post_init__(self):
        if self.invalid_rows is None:
            self.invalid_rows = []


def load_universe(path: Path = DEFAULT_UNIVERSE_PATH) -> list[str]:
    """Read the liquid-stock universe (symbol column) from CSV."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "symbol" not in reader.fieldnames:
            raise PriceDataError(f"{path}: expected a 'symbol' column")
        symbols = [r["symbol"].strip().upper() for r in reader if r["symbol"].strip()]
    if not symbols:
        raise PriceDataError(f"{path}: universe is empty")
    if len(set(symbols)) != len(symbols):
        raise PriceDataError(f"{path}: duplicate symbols in universe")
    return symbols


def detect_layout(fieldnames: list[str]) -> str:
    fields = set(fieldnames)
    if "TckrSymb" in fields:
        return "udiff"
    if "OPEN_PRICE" in fields:
        return "full"
    if "SYMBOL" in fields and "OPEN" in fields:
        return "legacy"
    if {"date", "symbol", "open", "high", "low", "close", "volume"} <= fields:
        return "tidy"
    raise PriceDataError(f"unrecognised bhavcopy layout, columns: {sorted(fields)}")


def _pick(row: dict, key: str) -> Optional[str]:
    for alias in _ALIASES[key]:
        if alias in row and row[alias] not in (None, ""):
            return str(row[alias]).strip()
    return None


def parse_date(text: str) -> date:
    text = text.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise PriceDataError(f"unparseable date: {text!r}")


def _read_text(path: Path) -> tuple[str, str]:
    """Return (csv_text, inner_name). Supports .csv and .zip containing one CSV."""
    raw = path.read_bytes()
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise PriceDataError(f"{path}: expected exactly one CSV in zip, found {names}")
            return zf.read(names[0]).decode("utf-8-sig"), names[0]
    return raw.decode("utf-8-sig"), path.name


def parse_bhavcopy(
    path: Path, universe: Optional[Iterable[str]] = None
) -> tuple[list[PriceBar], FileReport]:
    """Parse one bhavcopy file. Invalid rows are reported, never silently dropped."""
    raw = path.read_bytes()
    text, _inner = _read_text(path)
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise PriceDataError(f"{path}: empty file / no header")
    layout = detect_layout([f.strip() for f in reader.fieldnames])
    allowed = {s.upper() for s in universe} if universe is not None else None
    report = FileReport(
        path=str(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        layout=layout,
    )
    bars: list[PriceBar] = []
    for lineno, row in enumerate(reader, start=2):
        report.rows_in += 1
        symbol = (_pick(row, "symbol") or "").upper()
        series = (_pick(row, "series") or "EQ").upper()
        if layout != "tidy" and series not in EQUITY_SERIES:
            report.skipped_non_equity += 1
            continue
        if allowed is not None and symbol not in allowed:
            report.skipped_outside_universe += 1
            continue
        try:
            bar = PriceBar(
                date=parse_date(_pick(row, "date") or ""),
                symbol=symbol,
                open=float(_pick(row, "open")),
                high=float(_pick(row, "high")),
                low=float(_pick(row, "low")),
                close=float(_pick(row, "close")),
                volume=int(float(_pick(row, "volume"))),
            )
        except (TypeError, ValueError) as exc:
            report.invalid_rows.append(f"line {lineno} ({symbol or '?'}): {exc}")
            continue
        problems = bar.validate()
        if problems:
            report.invalid_rows.append(f"line {lineno} ({symbol}): " + "; ".join(problems))
            continue
        bars.append(bar)
    report.rows_kept = len(bars)
    return bars, report


def merge_bars(batches: Iterable[list[PriceBar]]) -> list[PriceBar]:
    """Merge bars sorted by (date, symbol).

    Identical duplicates (same file ingested twice) are de-duplicated;
    conflicting duplicates (same date+symbol, different prices) are an
    error — that usually means a revised file or a mixed source, and
    silently picking one would hide it.
    """
    by_key: dict[tuple[date, str], PriceBar] = {}
    for batch in batches:
        for bar in batch:
            key = (bar.date, bar.symbol)
            existing = by_key.get(key)
            if existing is None:
                by_key[key] = bar
            elif existing != bar:
                raise PriceDataError(
                    f"conflicting bars for {bar.symbol} on {bar.date}: "
                    f"{existing} vs {bar}"
                )
    return [by_key[k] for k in sorted(by_key)]


def coverage(bars: list[PriceBar], universe: list[str]) -> dict:
    """Summarise what the merged table actually covers — gaps included."""
    dates = sorted({b.date for b in bars})
    symbols = sorted({b.symbol for b in bars})
    per_date: dict[date, set[str]] = {}
    for b in bars:
        per_date.setdefault(b.date, set()).add(b.symbol)
    missing = {
        d.isoformat(): sorted(set(universe) - per_date[d])
        for d in dates
        if set(universe) - per_date[d]
    }
    return {
        "rows": len(bars),
        "symbols_present": symbols,
        "symbols_missing_entirely": sorted(set(universe) - set(symbols)),
        "date_from": dates[0].isoformat() if dates else None,
        "date_to": dates[-1].isoformat() if dates else None,
        "trading_days": len(dates),
        "missing_symbols_by_date": missing,
    }


def write_prices_csv(bars: list[PriceBar], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=["date", "symbol", "open", "high", "low", "close", "volume"]
    )
    writer.writeheader()
    for bar in bars:
        writer.writerow(bar.as_row())
    text = buf.getvalue()
    out_path.write_text(text, encoding="utf-8", newline="")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest(
    reports: list[FileReport],
    bars: list[PriceBar],
    universe: list[str],
    out_path: Path,
    out_sha256: str,
    is_sample: bool,
) -> dict:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "is_sample": is_sample,
        "price_adjustment": "unadjusted (splits/bonuses/dividends NOT applied)",
        "source": (
            "SAMPLE invented data for testing — not real market history"
            if is_sample
            else "NSE bhavcopy files downloaded manually by the user from "
            "nseindia.com All Reports; raw files kept locally, not redistributed"
        ),
        "universe": universe,
        "universe_note": (
            "Hand-picked liquid large-cap symbols (23 Dec 2026), not an "
            "official index list; survivorship bias applies to past periods."
        ),
        "input_files": [
            {
                "path": r.path,
                "sha256": r.sha256,
                "bytes": r.bytes,
                "layout": r.layout,
                "rows_in": r.rows_in,
                "rows_kept": r.rows_kept,
                "skipped_non_equity_series": r.skipped_non_equity,
                "skipped_outside_universe": r.skipped_outside_universe,
                "invalid_rows": r.invalid_rows,
            }
            for r in reports
        ],
        "output": {"path": str(out_path), "sha256": out_sha256},
        "coverage": coverage(bars, universe),
    }


def ingest(
    paths: list[Path],
    out_path: Path,
    manifest_path: Path,
    universe: list[str],
    is_sample: bool = False,
) -> dict:
    batches, reports = [], []
    for path in paths:
        bars, report = parse_bhavcopy(path, universe=universe)
        batches.append(bars)
        reports.append(report)
    merged = merge_bars(batches)
    if not merged:
        raise PriceDataError("no valid bars kept — check universe/series filters")
    out_sha = write_prices_csv(merged, out_path)
    manifest = build_manifest(reports, merged, universe, out_path, out_sha, is_sample)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="ingest manually downloaded bhavcopy files")
    p_ingest.add_argument("files", nargs="+", type=Path)
    p_ingest.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE_PATH)
    p_ingest.add_argument("--out", type=Path, default=Path("data/processed/prices.csv"))
    p_ingest.add_argument(
        "--manifest", type=Path, default=Path("data/processed/prices.manifest.json")
    )
    p_ingest.add_argument(
        "--sample", action="store_true", help="mark output as invented sample data"
    )

    p_uni = sub.add_parser("universe", help="print the liquid-stock universe")
    p_uni.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE_PATH)

    args = parser.parse_args(argv)
    try:
        universe = load_universe(args.universe)
        if args.command == "universe":
            print(f"{len(universe)} symbols: {', '.join(universe)}")
            return 0
        manifest = ingest(args.files, args.out, args.manifest, universe, args.sample)
    except (PriceDataError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    cov = manifest["coverage"]
    label = "SAMPLE " if manifest["is_sample"] else ""
    print(
        f"{label}ingested {cov['rows']} bars, {len(cov['symbols_present'])} symbols, "
        f"{cov['date_from']} to {cov['date_to']} ({cov['trading_days']} trading days)"
    )
    print(f"wrote {args.out} and manifest {args.manifest}")
    invalid = sum(len(f["invalid_rows"]) for f in manifest["input_files"])
    if invalid:
        print(f"WARNING: {invalid} invalid row(s) recorded in the manifest")
    if cov["symbols_missing_entirely"]:
        print(f"WARNING: no data for {', '.join(cov['symbols_missing_entirely'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
