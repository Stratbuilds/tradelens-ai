"""Risk-rule checker for TradeLens AI (Day 7): INR position sizing.

What this does
--------------
Answers, in rupees, the question the journal (Day 2) and classifier
(Day 6) deliberately left open: *given a stated paper capital, is this
trade sized sanely?*

1. ``position_size()`` — how many shares may a plan buy if it is allowed
   to lose at most X% of capital when the stop-loss is hit, and the
   position itself may not exceed Y% of capital? Quantity is always
   rounded **down** (to whole shares / lots), so the recommended size
   never exceeds either limit.
2. ``check_trade()`` — audits one journal trade against fixed rules:
   risk per trade, position size vs capital, reward:risk, stop distance
   (too wide / too tight), quantity vs the suggested size, and whether
   a moved stop quietly increased the risk beyond the original plan.
3. ``check_journal()`` — portfolio view over the open trades: total
   open risk, per-symbol exposure, and risk taken on a single entry
   date, so five "small" trades cannot add up to one big bet unnoticed.

What this is NOT
----------------
- Paper trading only. It places no orders and recommends no trades; a
  "pass" means the plan obeyed the stated risk rules, nothing about
  whether the trade will work.
- A stop-loss is a plan, not a guarantee. Prices can gap through a
  stop, and illiquid stocks may not fill at the stop price, so real
  losses can exceed ``planned_risk_inr``. Brokerage/slippage costs are
  also excluded here (Day 8's backtest engine owns costs); risk here
  is gross, like the journal's P&L.
- The default limits (1% risk per trade, 25% max position, ...) are
  widely used rules of thumb chosen a priori, not fitted to any
  backtest and not personalised advice. They are configurable because
  the honest number is the one the trader states *before* the trade.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional, Sequence

from src.journal import Journal, Trade

SCHEMA_VERSION = "1.0"

SEVERITIES = ("info", "warn", "fail")

# Every rule code the checker can emit, so dashboard/coach consumers can
# rely on a fixed vocabulary (same discipline as Day 6 risk flags).
RULE_CODES = (
    "risk_per_trade_exceeded",
    "position_too_large",
    "quantity_above_suggested_size",
    "poor_reward_risk",
    "stop_too_wide",
    "stop_too_tight",
    "risk_increased_by_stop_move",
    "stop_moved_closer",
    "suggested_quantity_zero",
    "total_open_risk_exceeded",
    "symbol_exposure_exceeded",
    "daily_risk_exceeded",
)

_EPS = 1e-9


class RiskError(ValueError):
    """Raised for invalid risk inputs (bad capital, prices, config)."""


@dataclass(frozen=True)
class RiskConfig:
    """Stated risk rules. Capital is hypothetical paper capital in INR."""

    capital_inr: float
    max_risk_pct_per_trade: float = 1.0     # lose at most 1% if stop hit
    max_position_pct: float = 25.0          # one position <= 25% of capital
    max_open_risk_pct: float = 6.0          # all open stops together <= 6%
    max_symbol_exposure_pct: float = 30.0   # one symbol <= 30% of capital
    max_daily_risk_pct: float = 3.0         # risk entered on one date <= 3%
    min_reward_risk: float = 1.5            # matches Day 6 threshold
    max_stop_distance_pct: float = 6.0      # matches Day 6 wide-stop rule
    min_stop_distance_pct: float = 0.5      # matches Day 6 tight-stop rule

    def __post_init__(self) -> None:
        problems = []
        if not _is_positive_number(self.capital_inr):
            problems.append(f"capital_inr must be positive, got {self.capital_inr!r}")
        for name in ("max_risk_pct_per_trade", "max_position_pct",
                     "max_open_risk_pct", "max_symbol_exposure_pct",
                     "max_daily_risk_pct", "max_stop_distance_pct"):
            value = getattr(self, name)
            if not _is_positive_number(value) or value > 100:
                problems.append(f"{name} must be in (0, 100], got {value!r}")
        if not _is_positive_number(self.min_reward_risk):
            problems.append(
                f"min_reward_risk must be positive, got {self.min_reward_risk!r}")
        if not _is_positive_number(self.min_stop_distance_pct) \
                or self.min_stop_distance_pct >= self.max_stop_distance_pct:
            problems.append(
                "min_stop_distance_pct must be positive and below "
                f"max_stop_distance_pct, got {self.min_stop_distance_pct!r}")
        if problems:
            raise RiskError("; ".join(problems))


def _is_positive_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class PositionSize:
    """Suggested quantity for one plan, with the binding constraint named."""

    capital_inr: float
    risk_budget_inr: float          # capital * max_risk_pct_per_trade
    risk_per_share_inr: float       # |entry - stop|
    quantity_by_risk: int           # floor(risk_budget / risk_per_share)
    quantity_by_position_cap: int   # floor(position_cap / entry_price)
    suggested_quantity: int         # min of the two, lot-rounded down
    position_value_inr: float       # suggested_quantity * entry_price
    planned_risk_inr: float         # suggested_quantity * risk_per_share
    unused_risk_budget_inr: float   # budget left over after rounding down
    binding_constraint: str         # risk_budget | position_cap | both
    lot_size: int = 1
    notes: tuple = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data


def position_size(entry_price: float, stop_loss: float, config: RiskConfig,
                  lot_size: int = 1) -> PositionSize:
    """Shares allowed by the risk budget and the position cap.

    Worked example (the plain-English version): capital INR 1,00,000,
    1% risk budget = INR 1,000. Entry 500, stop 480, so each share risks
    INR 20. 1,000 / 20 = 50 shares by risk. Position cap 25% = INR
    25,000, and 25,000 / 500 = 50 shares by cap. Suggested: 50 shares,
    position INR 25,000, planned risk exactly INR 1,000 if the stop is
    hit at 480 (gaps/costs aside — see module docstring).
    """
    if not _is_positive_number(entry_price):
        raise RiskError(f"entry_price must be positive, got {entry_price!r}")
    if not _is_positive_number(stop_loss):
        raise RiskError(f"stop_loss must be positive, got {stop_loss!r}")
    if stop_loss == entry_price:
        raise RiskError("stop_loss equals entry_price: risk per share is zero, "
                        "so position size is undefined")
    if not isinstance(lot_size, int) or isinstance(lot_size, bool) or lot_size <= 0:
        raise RiskError(f"lot_size must be a positive whole number, got {lot_size!r}")

    risk_per_share = abs(entry_price - stop_loss)
    risk_budget = config.capital_inr * config.max_risk_pct_per_trade / 100.0
    position_cap = config.capital_inr * config.max_position_pct / 100.0

    qty_by_risk = math.floor(risk_budget / risk_per_share + _EPS)
    qty_by_cap = math.floor(position_cap / entry_price + _EPS)
    raw = min(qty_by_risk, qty_by_cap)
    suggested = (raw // lot_size) * lot_size  # round down to whole lots

    if qty_by_risk < qty_by_cap:
        binding = "risk_budget"
    elif qty_by_cap < qty_by_risk:
        binding = "position_cap"
    else:
        binding = "both"

    notes = []
    if suggested == 0:
        notes.append(
            "suggested quantity is zero: even one "
            f"{'lot' if lot_size > 1 else 'share'} would break the stated "
            "risk budget or position cap at this entry/stop")
    if lot_size > 1 and suggested < raw:
        notes.append(f"rounded down from {raw} to whole lots of {lot_size}")

    planned_risk = round(suggested * risk_per_share, 2)
    return PositionSize(
        capital_inr=round(config.capital_inr, 2),
        risk_budget_inr=round(risk_budget, 2),
        risk_per_share_inr=round(risk_per_share, 2),
        quantity_by_risk=qty_by_risk,
        quantity_by_position_cap=qty_by_cap,
        suggested_quantity=suggested,
        position_value_inr=round(suggested * entry_price, 2),
        planned_risk_inr=planned_risk,
        unused_risk_budget_inr=round(risk_budget - planned_risk, 2),
        binding_constraint=binding,
        lot_size=lot_size,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class RuleViolation:
    code: str        # one of RULE_CODES
    severity: str    # info | warn | fail
    message: str     # plain English, with the actual numbers
    actual: Optional[float] = None
    limit: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TradeRiskCheck:
    trade_id: str
    symbol: str
    status: str  # pass | warn | fail (worst violation severity)
    position_value_inr: float
    position_pct_of_capital: float
    planned_risk_inr: float            # at the current stop
    original_planned_risk_inr: float   # at the original stop
    risk_pct_of_capital: float
    stop_distance_pct: float
    reward_risk_ratio: Optional[float]
    suggested_quantity: int
    actual_quantity: int
    violations: tuple = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["violations"] = [v.to_dict() for v in self.violations]
        return data


def _status(violations: Sequence[RuleViolation]) -> str:
    severities = {v.severity for v in violations}
    if "fail" in severities:
        return "fail"
    if "warn" in severities:
        return "warn"
    return "pass"


def check_trade(trade: Trade, config: RiskConfig) -> TradeRiskCheck:
    """Audit one journal trade against the stated risk rules."""
    trade.raise_if_invalid()
    capital = config.capital_inr
    position_value = round(trade.entry_price * trade.quantity, 2)
    position_pct = position_value / capital * 100.0
    planned_risk = trade.planned_risk_inr
    original_risk = round(
        abs(trade.entry_price - (trade.original_stop_loss or trade.stop_loss))
        * trade.quantity, 2)
    risk_pct = planned_risk / capital * 100.0
    stop_pct = trade.risk_per_share / trade.entry_price * 100.0
    sizing = position_size(trade.entry_price, trade.stop_loss, config)
    violations: list[RuleViolation] = []

    if risk_pct > config.max_risk_pct_per_trade + _EPS:
        violations.append(RuleViolation(
            "risk_per_trade_exceeded", "fail",
            f"planned risk INR {planned_risk:,.2f} is {risk_pct:.2f}% of "
            f"capital, above the {config.max_risk_pct_per_trade:g}% limit "
            f"(INR {capital * config.max_risk_pct_per_trade / 100:,.2f})",
            actual=round(risk_pct, 4), limit=config.max_risk_pct_per_trade))
    if position_pct > config.max_position_pct + _EPS:
        violations.append(RuleViolation(
            "position_too_large", "fail",
            f"position value INR {position_value:,.2f} is "
            f"{position_pct:.2f}% of capital, above the "
            f"{config.max_position_pct:g}% position cap",
            actual=round(position_pct, 4), limit=config.max_position_pct))
    if sizing.suggested_quantity == 0:
        violations.append(RuleViolation(
            "suggested_quantity_zero", "fail",
            "the stated rules allow zero shares at this entry/stop, but the "
            f"journal holds {trade.quantity}",
            actual=trade.quantity, limit=0))
    elif trade.quantity > sizing.suggested_quantity:
        violations.append(RuleViolation(
            "quantity_above_suggested_size", "warn",
            f"quantity {trade.quantity} is above the suggested "
            f"{sizing.suggested_quantity} shares "
            f"({sizing.binding_constraint.replace('_', ' ')} binds)",
            actual=trade.quantity, limit=sizing.suggested_quantity))

    rr = trade.reward_risk_ratio
    if rr is not None and rr < config.min_reward_risk:
        violations.append(RuleViolation(
            "poor_reward_risk", "fail" if rr < 1.0 else "warn",
            f"reward:risk is {rr:.2f}, below the {config.min_reward_risk:g} "
            "minimum; one stop-out wipes out more than one target hit",
            actual=rr, limit=config.min_reward_risk))
    if stop_pct > config.max_stop_distance_pct + _EPS:
        violations.append(RuleViolation(
            "stop_too_wide", "warn",
            f"stop is {stop_pct:.2f}% from entry, wider than the "
            f"{config.max_stop_distance_pct:g}% maximum; position size must "
            "shrink to keep rupee risk inside the budget",
            actual=round(stop_pct, 4), limit=config.max_stop_distance_pct))
    if stop_pct < config.min_stop_distance_pct - _EPS:
        violations.append(RuleViolation(
            "stop_too_tight", "warn",
            f"stop is only {stop_pct:.2f}% from entry, inside the "
            f"{config.min_stop_distance_pct:g}% minimum; ordinary daily "
            "noise can trigger it without the idea being wrong",
            actual=round(stop_pct, 4), limit=config.min_stop_distance_pct))

    # A moved stop is judged by what it did to rupee risk, not by the
    # mere fact of moving: widening after entry breaks the original
    # plan; tightening (e.g. trailing) reduces risk and is only noted.
    if trade.stop_moved and planned_risk > original_risk + _EPS:
        violations.append(RuleViolation(
            "risk_increased_by_stop_move", "fail",
            f"stop was moved and planned risk rose from INR "
            f"{original_risk:,.2f} to INR {planned_risk:,.2f}; the "
            "original risk plan was not honoured",
            actual=planned_risk, limit=original_risk))
    elif trade.stop_moved and planned_risk < original_risk - _EPS:
        violations.append(RuleViolation(
            "stop_moved_closer", "info",
            f"stop was moved closer; planned risk fell from INR "
            f"{original_risk:,.2f} to INR {planned_risk:,.2f}",
            actual=planned_risk, limit=original_risk))

    return TradeRiskCheck(
        trade_id=trade.trade_id,
        symbol=trade.symbol,
        status=_status(violations),
        position_value_inr=position_value,
        position_pct_of_capital=round(position_pct, 4),
        planned_risk_inr=planned_risk,
        original_planned_risk_inr=original_risk,
        risk_pct_of_capital=round(risk_pct, 4),
        stop_distance_pct=round(stop_pct, 4),
        reward_risk_ratio=rr,
        suggested_quantity=sizing.suggested_quantity,
        actual_quantity=trade.quantity,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class PortfolioRiskReport:
    schema_version: str
    capital_inr: float
    trade_checks: tuple                 # TradeRiskCheck per journal trade
    open_trade_count: int
    total_open_position_inr: float
    total_open_risk_inr: float         # sum of open planned risks
    total_open_risk_pct: float
    symbol_exposure_inr: dict = field(default_factory=dict)  # open only
    daily_risk_inr: dict = field(default_factory=dict)       # by entry date
    violations: tuple = ()              # portfolio-level RuleViolation
    summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "capital_inr": self.capital_inr,
            "trade_checks": [c.to_dict() for c in self.trade_checks],
            "open_trade_count": self.open_trade_count,
            "total_open_position_inr": self.total_open_position_inr,
            "total_open_risk_inr": self.total_open_risk_inr,
            "total_open_risk_pct": self.total_open_risk_pct,
            "symbol_exposure_inr": dict(self.symbol_exposure_inr),
            "daily_risk_inr": dict(self.daily_risk_inr),
            "violations": [v.to_dict() for v in self.violations],
            "summary": dict(self.summary),
        }


def check_journal(trades: Iterable[Trade],
                  config: RiskConfig) -> PortfolioRiskReport:
    """Per-trade checks plus portfolio-level open-risk/concentration rules.

    Open-risk and symbol-exposure use open trades only (closed trades no
    longer risk capital). Daily risk uses every trade's entry date,
    because it audits how much risk was *taken on* that day.
    """
    trade_list = list(trades)
    checks = tuple(check_trade(t, config) for t in trade_list)
    open_trades = [t for t in trade_list if t.status == "open"]
    capital = config.capital_inr

    total_open_position = round(
        sum(t.entry_price * t.quantity for t in open_trades), 2)
    total_open_risk = round(sum(t.planned_risk_inr for t in open_trades), 2)
    total_open_risk_pct = total_open_risk / capital * 100.0

    symbol_exposure: dict[str, float] = {}
    for t in open_trades:
        symbol_exposure[t.symbol] = round(
            symbol_exposure.get(t.symbol, 0.0) + t.entry_price * t.quantity, 2)
    daily_risk: dict[str, float] = {}
    for t in trade_list:
        key = t.entry_date.isoformat()
        daily_risk[key] = round(daily_risk.get(key, 0.0) + t.planned_risk_inr, 2)

    violations: list[RuleViolation] = []
    if total_open_risk_pct > config.max_open_risk_pct + _EPS:
        violations.append(RuleViolation(
            "total_open_risk_exceeded", "fail",
            f"total open risk INR {total_open_risk:,.2f} is "
            f"{total_open_risk_pct:.2f}% of capital, above the "
            f"{config.max_open_risk_pct:g}% limit; if every open stop is "
            "hit, that is the planned loss (gaps/costs aside)",
            actual=round(total_open_risk_pct, 4),
            limit=config.max_open_risk_pct))
    for symbol, exposure in sorted(symbol_exposure.items()):
        pct = exposure / capital * 100.0
        if pct > config.max_symbol_exposure_pct + _EPS:
            violations.append(RuleViolation(
                "symbol_exposure_exceeded", "fail",
                f"open exposure to {symbol} is INR {exposure:,.2f} "
                f"({pct:.2f}% of capital), above the "
                f"{config.max_symbol_exposure_pct:g}% single-symbol limit",
                actual=round(pct, 4), limit=config.max_symbol_exposure_pct))
    for day, risk in sorted(daily_risk.items()):
        pct = risk / capital * 100.0
        if pct > config.max_daily_risk_pct + _EPS:
            violations.append(RuleViolation(
                "daily_risk_exceeded", "warn",
                f"risk entered on {day} totals INR {risk:,.2f} "
                f"({pct:.2f}% of capital), above the "
                f"{config.max_daily_risk_pct:g}% daily limit",
                actual=round(pct, 4), limit=config.max_daily_risk_pct))

    summary = {
        "trades_checked": len(checks),
        "pass": sum(1 for c in checks if c.status == "pass"),
        "warn": sum(1 for c in checks if c.status == "warn"),
        "fail": sum(1 for c in checks if c.status == "fail"),
        "portfolio_violations": len(violations),
        "note": ("Paper only, gross of costs; a stop-loss does not "
                 "guarantee the exit price (gaps/liquidity). Passing "
                 "means the plan obeyed the stated rules, not that the "
                 "trade will work."),
    }
    return PortfolioRiskReport(
        schema_version=SCHEMA_VERSION,
        capital_inr=round(capital, 2),
        trade_checks=checks,
        open_trade_count=len(open_trades),
        total_open_position_inr=total_open_position,
        total_open_risk_inr=total_open_risk,
        total_open_risk_pct=round(total_open_risk_pct, 4),
        symbol_exposure_inr=symbol_exposure,
        daily_risk_inr=daily_risk,
        violations=tuple(violations),
        summary=summary,
    )


def _config_from_args(args) -> RiskConfig:
    return RiskConfig(
        capital_inr=args.capital,
        max_risk_pct_per_trade=args.risk_pct,
        max_position_pct=args.max_position_pct,
        max_open_risk_pct=args.max_open_risk_pct,
        max_symbol_exposure_pct=args.max_symbol_pct,
        max_daily_risk_pct=args.max_daily_risk_pct,
    )


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Check journal trades against INR risk rules, or size "
                    "one position. Paper trading only.")
    parser.add_argument("journal", nargs="?",
                        help="journal CSV (omit when using --size)")
    parser.add_argument("--capital", type=float, required=True,
                        help="hypothetical paper capital in INR")
    parser.add_argument("--risk-pct", type=float, default=1.0,
                        help="max risk per trade, %% of capital (default 1)")
    parser.add_argument("--max-position-pct", type=float, default=25.0)
    parser.add_argument("--max-open-risk-pct", type=float, default=6.0)
    parser.add_argument("--max-symbol-pct", type=float, default=30.0)
    parser.add_argument("--max-daily-risk-pct", type=float, default=3.0)
    parser.add_argument("--size", action="store_true",
                        help="size one position instead of checking a journal")
    parser.add_argument("--entry", type=float, help="entry price for --size")
    parser.add_argument("--stop", type=float, help="stop-loss for --size")
    parser.add_argument("--lot-size", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv[1:])

    try:
        config = _config_from_args(args)
        if args.size:
            if args.entry is None or args.stop is None:
                parser.error("--size needs --entry and --stop")
            sizing = position_size(args.entry, args.stop, config,
                                   lot_size=args.lot_size)
            if args.json:
                print(json.dumps(sizing.to_dict(), indent=2))
            else:
                print(f"Capital INR {sizing.capital_inr:,.2f}; risk budget "
                      f"INR {sizing.risk_budget_inr:,.2f} "
                      f"({args.risk_pct:g}%); risk/share INR "
                      f"{sizing.risk_per_share_inr:,.2f}")
                print(f"Quantity by risk: {sizing.quantity_by_risk}; by "
                      f"position cap: {sizing.quantity_by_position_cap}; "
                      f"suggested: {sizing.suggested_quantity} shares "
                      f"(binding constraint: "
                      f"{sizing.binding_constraint.replace('_', ' ')})")
                print(f"Position INR {sizing.position_value_inr:,.2f}; "
                      f"planned risk INR {sizing.planned_risk_inr:,.2f}; "
                      f"unused budget INR "
                      f"{sizing.unused_risk_budget_inr:,.2f}")
                for note in sizing.notes:
                    print(f"Note: {note}")
                print("Paper only; a stop-loss does not guarantee the "
                      "exit price.")
            return 0

        if not args.journal:
            parser.error("give a journal CSV, or use --size")
        journal = Journal.from_csv(args.journal)
        report = check_journal(journal.trades, config)
    except (RiskError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    print(f"Risk check vs paper capital INR {report.capital_inr:,.2f} "
          f"(risk/trade <= {args.risk_pct:g}%, position <= "
          f"{args.max_position_pct:g}%)")
    for check in report.trade_checks:
        codes = ", ".join(v.code for v in check.violations) or "none"
        print(f"{check.trade_id} {check.symbol}: {check.status.upper()} "
              f"risk INR {check.planned_risk_inr:,.2f} "
              f"({check.risk_pct_of_capital:.2f}% of capital), position "
              f"{check.position_pct_of_capital:.1f}%, suggested qty "
              f"{check.suggested_quantity} vs actual "
              f"{check.actual_quantity}; violations: {codes}")
    print(f"Open trades: {report.open_trade_count}; total open risk INR "
          f"{report.total_open_risk_inr:,.2f} "
          f"({report.total_open_risk_pct:.2f}% of capital)")
    for violation in report.violations:
        print(f"PORTFOLIO {violation.severity.upper()} "
              f"{violation.code}: {violation.message}")
    s = report.summary
    print(f"Checked {s['trades_checked']}: {s['pass']} pass, "
          f"{s['warn']} warn, {s['fail']} fail")
    print(s["note"])
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
