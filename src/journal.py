"""Trade journal data model and validation for TradeLens AI.

Paper trading only. This module records what a trader *planned and did* in a
paper journal; it does not place orders, recommend trades, or predict prices.

Design choices (Day 2):
- A trade must state its reason in plain words and its stop-loss/target
  *before* it counts as a valid journal entry. No reason, no trade: that is
  the honesty rule the rest of the project builds on.
- Validation returns every problem found, not just the first, so a user
  fixing a CSV row sees the full list in one pass.
- Money maths is in INR and gross of costs here. Brokerage/slippage belong
  to the backtest engine (Day 8); journal P&L is labelled gross so it is
  never mistaken for a net, real-money result.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable, Optional

DIRECTIONS = ("LONG", "SHORT")
EXCHANGES = ("NSE", "BSE")
SETUP_TYPES = (
    "breakout",
    "pullback",
    "momentum",
    "mean_reversion",
    "news_based",
    "other",
    "unknown",
)
EXIT_REASONS = ("target", "stop_loss", "manual", "time_exit", "other")

_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9&.\-]{0,19}$")
_MIN_REASON_WORDS = 4


class TradeValidationError(ValueError):
    """Raised when a trade (or journal row) fails validation."""

    def __init__(self, errors: list[str], context: str = ""):
        self.errors = errors
        prefix = f"{context}: " if context else ""
        super().__init__(prefix + "; ".join(errors))


@dataclass
class Trade:
    """One paper trade in the journal.

    ``is_sample`` must be True for invented/demo rows so sample data can
    never be silently mixed into a user's real paper-trading record.
    """

    trade_id: str
    symbol: str
    direction: str  # LONG or SHORT
    entry_date: date
    entry_price: float
    quantity: int
    stop_loss: float
    target: float
    setup_type: str
    reason: str
    exchange: str = "NSE"
    exit_date: Optional[date] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    # Behaviour fields used later by journal analytics (Day 11).
    original_stop_loss: Optional[float] = None
    stop_moved: bool = False
    notes: str = ""
    tags: list[str] = field(default_factory=list)
    is_sample: bool = False

    def __post_init__(self) -> None:
        # Normalise harmless formatting; validate() judges the rest.
        self.trade_id = str(self.trade_id).strip()
        self.symbol = str(self.symbol).strip().upper()
        self.direction = str(self.direction).strip().upper()
        self.exchange = str(self.exchange).strip().upper()
        self.setup_type = str(self.setup_type).strip().lower()
        self.reason = str(self.reason).strip()
        if self.exit_reason is not None:
            self.exit_reason = str(self.exit_reason).strip().lower() or None
        if self.original_stop_loss is None:
            self.original_stop_loss = self.stop_loss

    # --- derived values -------------------------------------------------
    @property
    def status(self) -> str:
        return "closed" if self.exit_price is not None else "open"

    @property
    def risk_per_share(self) -> float:
        """INR risked per share if the (current) stop-loss is hit."""
        return abs(self.entry_price - self.stop_loss)

    @property
    def planned_risk_inr(self) -> float:
        """Total INR at risk on this trade at the current stop-loss."""
        return round(self.risk_per_share * self.quantity, 2)

    @property
    def planned_reward_inr(self) -> float:
        return round(abs(self.target - self.entry_price) * self.quantity, 2)

    @property
    def reward_risk_ratio(self) -> Optional[float]:
        if self.risk_per_share == 0:
            return None
        return round(abs(self.target - self.entry_price) / self.risk_per_share, 2)

    @property
    def gross_pnl_inr(self) -> Optional[float]:
        """Gross paper P&L in INR (before any costs); None while open."""
        if self.exit_price is None:
            return None
        move = self.exit_price - self.entry_price
        if self.direction == "SHORT":
            move = -move
        return round(move * self.quantity, 2)

    @property
    def r_multiple(self) -> Optional[float]:
        """Gross P&L in units of planned risk (1R = planned risk)."""
        pnl = self.gross_pnl_inr
        if pnl is None or self.planned_risk_inr == 0:
            return None
        return round(pnl / self.planned_risk_inr, 2)

    @property
    def holding_days(self) -> Optional[int]:
        if self.exit_date is None:
            return None
        return (self.exit_date - self.entry_date).days

    # --- validation -----------------------------------------------------
    def validate(self) -> list[str]:
        """Return a list of validation errors (empty list = valid)."""
        errors: list[str] = []

        if not self.trade_id:
            errors.append("trade_id is required")
        if not _SYMBOL_RE.match(self.symbol or ""):
            errors.append(f"symbol {self.symbol!r} is not a valid ticker symbol")
        if self.exchange not in EXCHANGES:
            errors.append(f"exchange must be one of {EXCHANGES}, got {self.exchange!r}")
        if self.direction not in DIRECTIONS:
            errors.append(f"direction must be one of {DIRECTIONS}, got {self.direction!r}")
        if self.setup_type not in SETUP_TYPES:
            errors.append(f"setup_type must be one of {SETUP_TYPES}, got {self.setup_type!r}")
        if len(self.reason.split()) < _MIN_REASON_WORDS:
            errors.append(
                f"reason must explain the trade in at least {_MIN_REASON_WORDS} words "
                "(no reason, no trade)"
            )
        if not isinstance(self.entry_date, date):
            errors.append("entry_date must be a date")
        if not isinstance(self.quantity, int) or isinstance(self.quantity, bool) \
                or self.quantity <= 0:
            errors.append("quantity must be a positive whole number")

        for name in ("entry_price", "stop_loss", "target"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                errors.append(f"{name} must be a positive number, got {value!r}")

        # Stop/target must sit on the correct side of entry. A long trade
        # with a stop above entry is not a stop at all.
        if self.direction == "LONG" and all(
            isinstance(v, (int, float)) for v in (self.entry_price, self.stop_loss, self.target)
        ):
            if not self.stop_loss < self.entry_price:
                errors.append("LONG trade: stop_loss must be below entry_price")
            if not self.target > self.entry_price:
                errors.append("LONG trade: target must be above entry_price")
        if self.direction == "SHORT" and all(
            isinstance(v, (int, float)) for v in (self.entry_price, self.stop_loss, self.target)
        ):
            if not self.stop_loss > self.entry_price:
                errors.append("SHORT trade: stop_loss must be above entry_price")
            if not self.target < self.entry_price:
                errors.append("SHORT trade: target must be below entry_price")

        # Exit fields come as a set, and cannot predate entry.
        if (self.exit_date is None) != (self.exit_price is None):
            errors.append("exit_date and exit_price must be given together")
        if self.exit_price is not None and (
            not isinstance(self.exit_price, (int, float)) or self.exit_price <= 0
        ):
            errors.append(f"exit_price must be a positive number, got {self.exit_price!r}")
        if self.exit_date is not None and isinstance(self.entry_date, date):
            if not isinstance(self.exit_date, date):
                errors.append("exit_date must be a date")
            elif self.exit_date < self.entry_date:
                errors.append("exit_date cannot be before entry_date")
        if self.exit_reason is not None:
            if self.exit_reason not in EXIT_REASONS:
                errors.append(
                    f"exit_reason must be one of {EXIT_REASONS}, got {self.exit_reason!r}"
                )
            if self.exit_price is None:
                errors.append("exit_reason given but the trade has no exit yet")

        if self.stop_moved and self.original_stop_loss == self.stop_loss:
            errors.append(
                "stop_moved is True but original_stop_loss equals stop_loss; "
                "record the original stop so the move is visible"
            )
        return errors

    def raise_if_invalid(self, context: str = "") -> "Trade":
        errors = self.validate()
        if errors:
            raise TradeValidationError(errors, context or f"trade {self.trade_id!r}")
        return self

    # --- serialisation --------------------------------------------------
    def to_dict(self) -> dict:
        data = asdict(self)
        data["entry_date"] = self.entry_date.isoformat()
        data["exit_date"] = self.exit_date.isoformat() if self.exit_date else None
        return data

    @classmethod
    def from_dict(cls, data: dict, context: str = "") -> "Trade":
        """Build a Trade from a dict/CSV row, converting types strictly."""
        def parse_date(value, name):
            if value in (None, ""):
                return None
            if isinstance(value, date):
                return value
            try:
                return date.fromisoformat(str(value).strip())
            except ValueError:
                raise TradeValidationError(
                    [f"{name} must be an ISO date (YYYY-MM-DD), got {value!r}"], context
                )

        def parse_float(value, name, required=True):
            if value in (None, ""):
                if required:
                    raise TradeValidationError([f"{name} is required"], context)
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                raise TradeValidationError(
                    [f"{name} must be a number, got {value!r}"], context
                )

        def parse_bool(value, name):
            if isinstance(value, bool):
                return value
            text = str(value).strip().lower()
            if text in ("true", "yes", "1"):
                return True
            if text in ("false", "no", "0", ""):
                return False
            raise TradeValidationError(
                [f"{name} must be true/false, got {value!r}"], context
            )

        try:
            quantity = int(str(data.get("quantity", "")).strip())
        except ValueError:
            raise TradeValidationError(
                [f"quantity must be a whole number, got {data.get('quantity')!r}"], context
            )

        tags = data.get("tags") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(";") if t.strip()]

        trade = cls(
            trade_id=data.get("trade_id", ""),
            symbol=data.get("symbol", ""),
            direction=data.get("direction", ""),
            entry_date=parse_date(data.get("entry_date"), "entry_date"),
            entry_price=parse_float(data.get("entry_price"), "entry_price"),
            quantity=quantity,
            stop_loss=parse_float(data.get("stop_loss"), "stop_loss"),
            target=parse_float(data.get("target"), "target"),
            setup_type=data.get("setup_type", ""),
            reason=data.get("reason", ""),
            exchange=data.get("exchange") or "NSE",
            exit_date=parse_date(data.get("exit_date"), "exit_date"),
            exit_price=parse_float(data.get("exit_price"), "exit_price", required=False),
            exit_reason=data.get("exit_reason") or None,
            original_stop_loss=parse_float(
                data.get("original_stop_loss"), "original_stop_loss", required=False
            ),
            stop_moved=parse_bool(data.get("stop_moved", False), "stop_moved"),
            notes=str(data.get("notes") or ""),
            tags=list(tags),
            is_sample=parse_bool(data.get("is_sample", False), "is_sample"),
        )
        return trade.raise_if_invalid(context)


CSV_FIELDS = [
    "trade_id", "symbol", "exchange", "direction", "entry_date", "entry_price",
    "quantity", "stop_loss", "target", "setup_type", "reason", "exit_date",
    "exit_price", "exit_reason", "original_stop_loss", "stop_moved", "notes",
    "tags", "is_sample",
]


class Journal:
    """An ordered collection of validated paper trades."""

    def __init__(self, trades: Iterable[Trade] = ()):
        self._trades: list[Trade] = []
        for trade in trades:
            self.add(trade)

    def add(self, trade: Trade) -> Trade:
        trade.raise_if_invalid()
        if any(t.trade_id == trade.trade_id for t in self._trades):
            raise TradeValidationError(
                [f"duplicate trade_id {trade.trade_id!r} already in journal"]
            )
        self._trades.append(trade)
        return trade

    def __len__(self) -> int:
        return len(self._trades)

    def __iter__(self):
        return iter(self._trades)

    @property
    def trades(self) -> list[Trade]:
        return list(self._trades)

    @property
    def open_trades(self) -> list[Trade]:
        return [t for t in self._trades if t.status == "open"]

    @property
    def closed_trades(self) -> list[Trade]:
        return [t for t in self._trades if t.status == "closed"]

    @property
    def sample_trades(self) -> list[Trade]:
        return [t for t in self._trades if t.is_sample]

    def summary(self) -> dict:
        """Counts and gross paper P&L. Descriptive only — with few trades
        these numbers prove nothing about a strategy (see Day 9 honesty
        checks before drawing conclusions)."""
        closed = self.closed_trades
        gross = round(sum(t.gross_pnl_inr or 0.0 for t in closed), 2)
        return {
            "total_trades": len(self._trades),
            "open_trades": len(self.open_trades),
            "closed_trades": len(closed),
            "sample_trades": len(self.sample_trades),
            "gross_paper_pnl_inr_closed": gross,
            "note": "Gross of costs, paper only; small samples prove nothing.",
        }

    # --- file I/O -------------------------------------------------------
    @classmethod
    def from_csv(cls, path: str | Path) -> "Journal":
        """Load a journal CSV, reporting every bad row with its line number."""
        journal = cls()
        problems: list[str] = []
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            missing = [f for f in CSV_FIELDS[:11] if f not in (reader.fieldnames or [])]
            if missing:
                raise TradeValidationError(
                    [f"CSV is missing required column(s): {', '.join(missing)}"],
                    context=str(path),
                )
            for line_no, row in enumerate(reader, start=2):  # line 1 = header
                if not any((v or "").strip() for v in row.values()):
                    continue  # skip blank lines
                try:
                    journal.add(Trade.from_dict(row, context=f"line {line_no}"))
                except TradeValidationError as exc:
                    problems.append(str(exc))
        if problems:
            raise TradeValidationError(problems, context=str(path))
        return journal

    def to_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for trade in self._trades:
                row = trade.to_dict()
                row["tags"] = ";".join(trade.tags)
                writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})

    @classmethod
    def from_json(cls, path: str | Path) -> "Journal":
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(Trade.from_dict(r, context=f"record {i + 1}")
                   for i, r in enumerate(rows))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps([t.to_dict() for t in self._trades], indent=2) + "\n",
            encoding="utf-8",
        )


def _main(argv: list[str]) -> int:
    """Validate a journal CSV and print a short summary.

    Usage: python -m src.journal data/sample_paper_trades.csv
    """
    if len(argv) != 2:
        print(__doc__.splitlines()[0])
        print("Usage: python -m src.journal <journal.csv>")
        return 2
    try:
        journal = Journal.from_csv(argv[1])
    except TradeValidationError as exc:
        print(f"INVALID journal: {exc}")
        return 1
    s = journal.summary()
    print(f"Valid journal: {s['total_trades']} trades "
          f"({s['open_trades']} open, {s['closed_trades']} closed, "
          f"{s['sample_trades']} labelled sample)")
    print(f"Gross paper P&L on closed trades: INR {s['gross_paper_pnl_inr_closed']:,.2f} "
          "(before costs; paper only)")
    print(s["note"])
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
