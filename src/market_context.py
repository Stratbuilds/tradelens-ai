"""Market-context tagger for TradeLens AI (Day 4): Nifty trend + India VIX.

What this does
--------------
Stamps each paper trade with the market conditions that were *already known
before entry*: the Nifty 50 trend (20-day vs 50-day moving average of daily
closes) and the India VIX volatility band. Later analytics (Day 10) can then
ask "did my breakouts only work in calm uptrends?" using the trader's own
journal — context describes conditions, it does not explain or predict them.

The no-lookahead rule (the honesty point of this module)
--------------------------------------------------------
By default a trade entered on date D is tagged from the most recent
observation *strictly before* D. Using D's own closing values would leak
information that was not known at entry into any later backtest or
performance-by-context claim. A ``same_day_close`` mode exists for
end-of-day journal review only, and every tag it produces is labelled
``lookahead_risk=True`` so it can never be quietly reused as entry context.

Data source
-----------
Manually downloaded daily index closes, same policy as Day 3: no automated
scraping of nseindia.com (NSE's terms prohibit systematic automated
collection and redistribution without an agreement), raw files stay local
and gitignored, and this repo ships no real index history. Two input shapes
are accepted:

1. One combined CSV: ``date,nifty_close,india_vix_close``
   (an optional ``is_sample`` column is honoured and reported).
2. Two separate index-history CSVs (one per index), each with a date column
   and a close column — the shape of NSE's index historical-data download.
   Rows are merged on date; dates present in only one file are reported,
   not silently filled.

Rules (fixed in advance, deliberately simple, not fitted to any outcome)
--------------------------------------------------------------------------
Trend, from Nifty closes up to the tag date (needs >= 50 observations,
otherwise ``insufficient_history`` — never guessed from a shorter window):

- ``uptrend``:   close > 50-day average AND 20-day average > 50-day average
- ``downtrend``: close < 50-day average AND 20-day average < 50-day average
- ``sideways``:  anything else (averages disagree or price is crossing them)

India VIX band, from the level on the tag date. These are descriptive
bands chosen a priori, not signals and not fitted thresholds:

- ``calm`` < 13, ``normal`` 13-18, ``elevated`` 18-25, ``stressed`` >= 25

Combined label is ``"<trend>_<vix_band>"``, e.g. ``uptrend_calm``. If there
is no observation before entry, or the latest one is stale (> 7 calendar
days before entry), the tag says so instead of pretending to be current.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Optional

SHORT_WINDOW = 20
LONG_WINDOW = 50
STALE_AFTER_DAYS = 7
VIX_BANDS = ((13.0, "calm"), (18.0, "normal"), (25.0, "elevated"))
VIX_TOP_BAND = "stressed"
TRENDS = ("uptrend", "downtrend", "sideways", "insufficient_history", "unknown")

_DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y", "%d/%m/%Y", "%d-%m-%Y")
_DATE_ALIASES = ("date", "Date", "DATE", "TradDt", "TIMESTAMP")
_NIFTY_ALIASES = ("nifty_close", "nifty", "Nifty 50", "NIFTY")
_VIX_ALIASES = ("india_vix_close", "india_vix", "India VIX", "INDIA VIX", "vix")
_CLOSE_ALIASES = ("close", "Close", "CLOSE", "ClsPric", "Closing Index Value")


class MarketContextError(ValueError):
    """Raised when index input cannot be trusted as-is."""


@dataclass(frozen=True)
class IndexDay:
    date: date
    nifty_close: float
    india_vix_close: float

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.nifty_close <= 0:
            errors.append(f"nifty_close must be > 0, got {self.nifty_close}")
        if self.india_vix_close <= 0:
            errors.append(f"india_vix_close must be > 0, got {self.india_vix_close}")
        return errors


@dataclass(frozen=True)
class ContextTag:
    """Market context for one entry date. ``as_of`` is the observation date
    actually used; it is always before ``entry_date`` in the default mode."""

    entry_date: date
    as_of: Optional[date]
    trend: str
    vix_band: str
    combined_label: str
    nifty_close: Optional[float]
    india_vix_close: Optional[float]
    sma_short: Optional[float]
    sma_long: Optional[float]
    pct_from_sma_long: Optional[float]
    vix_change_5obs: Optional[float]
    observations_used: int
    stale: bool
    lookahead_risk: bool
    warnings: tuple[str, ...] = ()

    def as_row(self) -> dict:
        row = asdict(self)
        row["entry_date"] = self.entry_date.isoformat()
        row["as_of"] = self.as_of.isoformat() if self.as_of else ""
        row["warnings"] = "; ".join(self.warnings)
        for key in ("nifty_close", "india_vix_close", "sma_short", "sma_long",
                    "pct_from_sma_long", "vix_change_5obs"):
            row[key] = "" if row[key] is None else f"{row[key]:.2f}"
        return row


def parse_date(text: str) -> date:
    text = text.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise MarketContextError(f"unrecognised date {text!r}")


def _pick(row: dict, aliases: Iterable[str]) -> Optional[str]:
    for alias in aliases:
        value = row.get(alias)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return None


def _parse_number(text: str, what: str, context: str) -> float:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        raise MarketContextError(f"{context}: {what} is not a number: {text!r}")


def _read_rows(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise MarketContextError(f"cannot read {path}: {exc}")
    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        raise MarketContextError(f"{path}: no data rows")
    return rows


def _dedupe(days: list[IndexDay], source: str) -> list[IndexDay]:
    """Sort by date; identical duplicates collapse, conflicting ones refuse."""
    by_date: dict[date, IndexDay] = {}
    for day in days:
        existing = by_date.get(day.date)
        if existing is None:
            by_date[day.date] = day
        elif existing != day:
            raise MarketContextError(
                f"{source}: conflicting rows for {day.date.isoformat()}: "
                f"({existing.nifty_close}, {existing.india_vix_close}) vs "
                f"({day.nifty_close}, {day.india_vix_close})"
            )
    return [by_date[d] for d in sorted(by_date)]


def load_combined_csv(path: str | Path) -> tuple[list[IndexDay], bool]:
    """Load ``date,nifty_close,india_vix_close``. Returns (days, is_sample)."""
    path = Path(path)
    days: list[IndexDay] = []
    sample_flags: list[bool] = []
    for i, row in enumerate(_read_rows(path), start=2):
        context = f"{path.name} line {i}"
        raw_date = _pick(row, _DATE_ALIASES)
        raw_nifty = _pick(row, _NIFTY_ALIASES)
        raw_vix = _pick(row, _VIX_ALIASES)
        if raw_date is None or raw_nifty is None or raw_vix is None:
            raise MarketContextError(
                f"{context}: need date, nifty_close and india_vix_close columns"
            )
        day = IndexDay(
            date=parse_date(raw_date),
            nifty_close=_parse_number(raw_nifty, "nifty_close", context),
            india_vix_close=_parse_number(raw_vix, "india_vix_close", context),
        )
        errors = day.validate()
        if errors:
            raise MarketContextError(f"{context}: " + "; ".join(errors))
        days.append(day)
        flag = _pick(row, ("is_sample",))
        if flag is not None:
            sample_flags.append(flag.lower() in ("true", "1", "yes"))
    is_sample = bool(sample_flags) and all(sample_flags)
    return _dedupe(days, str(path)), is_sample


def _load_single_index_csv(path: Path) -> dict[date, float]:
    values: dict[date, float] = {}
    for i, row in enumerate(_read_rows(path), start=2):
        context = f"{path.name} line {i}"
        raw_date = _pick(row, _DATE_ALIASES)
        raw_close = _pick(row, _CLOSE_ALIASES)
        if raw_date is None or raw_close is None:
            raise MarketContextError(f"{context}: need a date and a close column")
        day = parse_date(raw_date)
        close = _parse_number(raw_close, "close", context)
        if close <= 0:
            raise MarketContextError(f"{context}: close must be > 0, got {close}")
        if day in values and values[day] != close:
            raise MarketContextError(
                f"{context}: conflicting closes for {day.isoformat()}"
            )
        values[day] = close
    return values


def load_index_csvs(
    nifty_path: str | Path, vix_path: str | Path
) -> tuple[list[IndexDay], list[str]]:
    """Merge separate Nifty / India VIX history CSVs on date.

    Dates present in only one file are dropped from the merged series and
    named in the returned warnings — never forward-filled, because a filled
    VIX would invent a volatility reading that never happened.
    """
    nifty = _load_single_index_csv(Path(nifty_path))
    vix = _load_single_index_csv(Path(vix_path))
    warnings: list[str] = []
    only_nifty = sorted(set(nifty) - set(vix))
    only_vix = sorted(set(vix) - set(nifty))
    if only_nifty:
        warnings.append(
            f"{len(only_nifty)} date(s) have Nifty but no India VIX and were "
            f"excluded (first: {only_nifty[0].isoformat()})"
        )
    if only_vix:
        warnings.append(
            f"{len(only_vix)} date(s) have India VIX but no Nifty and were "
            f"excluded (first: {only_vix[0].isoformat()})"
        )
    days = [
        IndexDay(date=d, nifty_close=nifty[d], india_vix_close=vix[d])
        for d in sorted(set(nifty) & set(vix))
    ]
    if not days:
        raise MarketContextError("Nifty and India VIX files share no dates")
    return days, warnings


def vix_band(level: float) -> str:
    for ceiling, name in VIX_BANDS:
        if level < ceiling:
            return name
    return VIX_TOP_BAND


def _sma(values: list[float], window: int) -> Optional[float]:
    if len(values) < window:
        return None
    return sum(values[-window:]) / window


class MarketContext:
    """Tags entry dates from a sorted daily Nifty + India VIX series."""

    def __init__(self, days: Iterable[IndexDay], is_sample: bool = False):
        self.days = _dedupe(list(days), "series")
        if not self.days:
            raise MarketContextError("empty market-context series")
        for day in self.days:
            errors = day.validate()
            if errors:
                raise MarketContextError(f"{day.date}: " + "; ".join(errors))
        self.is_sample = is_sample
        self._dates = [d.date for d in self.days]

    @classmethod
    def from_combined_csv(cls, path: str | Path) -> "MarketContext":
        days, is_sample = load_combined_csv(path)
        return cls(days, is_sample=is_sample)

    def coverage(self) -> dict:
        return {
            "observations": len(self.days),
            "first_date": self.days[0].date.isoformat(),
            "last_date": self.days[-1].date.isoformat(),
            "is_sample": self.is_sample,
            "trend_ready_from_observation": LONG_WINDOW,
        }

    def tag(self, entry_date: date, mode: str = "prior_close") -> ContextTag:
        """Context known at entry. ``prior_close`` (default) uses only
        observations strictly before ``entry_date``; ``same_day_close`` is
        for end-of-day review and is flagged as lookahead risk."""
        if mode not in ("prior_close", "same_day_close"):
            raise MarketContextError(f"unknown mode {mode!r}")
        lookahead = mode == "same_day_close"
        if lookahead:
            count = bisect_right(self._dates, entry_date)
        else:
            count = bisect_left(self._dates, entry_date)
        history = self.days[:count]
        if not history:
            return ContextTag(
                entry_date=entry_date, as_of=None, trend="unknown",
                vix_band="unknown", combined_label="unknown",
                nifty_close=None, india_vix_close=None, sma_short=None,
                sma_long=None, pct_from_sma_long=None, vix_change_5obs=None,
                observations_used=0, stale=False, lookahead_risk=lookahead,
                warnings=("no index observation before entry date; "
                          "context unknown, not guessed",),
            )
        latest = history[-1]
        closes = [d.nifty_close for d in history]
        sma_short = _sma(closes, SHORT_WINDOW)
        sma_long = _sma(closes, LONG_WINDOW)
        warnings: list[str] = []
        if sma_long is None or sma_short is None:
            trend = "insufficient_history"
            warnings.append(
                f"only {len(history)} observation(s) before entry; trend "
                f"needs {LONG_WINDOW}, so it is reported as "
                "insufficient_history rather than guessed"
            )
            pct_from_long = None
        else:
            if latest.nifty_close > sma_long and sma_short > sma_long:
                trend = "uptrend"
            elif latest.nifty_close < sma_long and sma_short < sma_long:
                trend = "downtrend"
            else:
                trend = "sideways"
            pct_from_long = (latest.nifty_close / sma_long - 1.0) * 100.0
        band = vix_band(latest.india_vix_close)
        vix_change = (
            latest.india_vix_close - history[-6].india_vix_close
            if len(history) >= 6 else None
        )
        stale = (entry_date - latest.date).days > STALE_AFTER_DAYS
        if stale:
            warnings.append(
                f"latest observation {latest.date.isoformat()} is "
                f"{(entry_date - latest.date).days} days before entry; "
                "tag may not describe entry-day conditions"
            )
        if lookahead:
            warnings.append(
                "same_day_close uses the entry day's own close, which was "
                "not known at entry; review only, never for backtests"
            )
        if self.is_sample:
            warnings.append("sample index data: invented, not market history")
        return ContextTag(
            entry_date=entry_date, as_of=latest.date, trend=trend,
            vix_band=band, combined_label=f"{trend}_{band}",
            nifty_close=latest.nifty_close,
            india_vix_close=latest.india_vix_close,
            sma_short=sma_short, sma_long=sma_long,
            pct_from_sma_long=pct_from_long, vix_change_5obs=vix_change,
            observations_used=len(history), stale=stale,
            lookahead_risk=lookahead, warnings=tuple(warnings),
        )

    def tag_journal(self, journal, mode: str = "prior_close") -> list[dict]:
        """One row per journal trade: trade_id, symbol, entry_date + tag."""
        rows: list[dict] = []
        for trade in journal.trades:
            tag = self.tag(trade.entry_date, mode=mode)
            row = {"trade_id": trade.trade_id, "symbol": trade.symbol,
                   "setup_type": trade.setup_type}
            row.update(tag.as_row())
            rows.append(row)
        return rows


def _main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="market_context",
        description="Tag paper trades with prior-close Nifty trend + "
                    "India VIX band. Paper trading only; no predictions.",
    )
    parser.add_argument("context_csv", nargs="?",
                        help="combined date,nifty_close,india_vix_close CSV")
    parser.add_argument("--nifty", help="separate Nifty history CSV (date, close)")
    parser.add_argument("--vix", help="separate India VIX history CSV (date, close)")
    parser.add_argument("--journal", help="journal CSV to tag, one row per trade")
    parser.add_argument("--entry-date", help="tag a single entry date (YYYY-MM-DD)")
    parser.add_argument("--mode", default="prior_close",
                        choices=("prior_close", "same_day_close"))
    parser.add_argument("--out", help="write tagged journal CSV here (default: stdout)")
    args = parser.parse_args(argv)

    try:
        if args.context_csv and (args.nifty or args.vix):
            parser.error("give either a combined CSV or --nifty/--vix, not both")
        if args.context_csv:
            context = MarketContext.from_combined_csv(args.context_csv)
            load_warnings: list[str] = []
        elif args.nifty and args.vix:
            days, load_warnings = load_index_csvs(args.nifty, args.vix)
            context = MarketContext(days)
        else:
            parser.error("give a combined CSV or both --nifty and --vix")
        for warning in load_warnings:
            print(f"warning: {warning}", file=sys.stderr)
        print(json.dumps(context.coverage(), indent=2), file=sys.stderr)
        if context.is_sample:
            print("SAMPLE index data: invented numbers, not market history.",
                  file=sys.stderr)

        if args.journal:
            from src.journal import Journal

            rows = context.tag_journal(Journal.from_csv(args.journal),
                                       mode=args.mode)
            fieldnames = list(rows[0].keys()) if rows else []
            out = open(args.out, "w", newline="", encoding="utf-8") \
                if args.out else sys.stdout
            try:
                writer = csv.DictWriter(out, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            finally:
                if args.out:
                    out.close()
            labels: dict[str, int] = {}
            for row in rows:
                labels[row["combined_label"]] = labels.get(row["combined_label"], 0) + 1
            print(f"tagged {len(rows)} trade(s): {labels}", file=sys.stderr)
        elif args.entry_date:
            tag = context.tag(parse_date(args.entry_date), mode=args.mode)
            print(json.dumps(tag.as_row(), indent=2))
        else:
            parser.error("give --journal or --entry-date")
    except MarketContextError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
