"""Backtest engine v1 for TradeLens AI (Day 8): cost-aware, no lookahead.

What this does
--------------
Replays one simple, fully stated rule over end-of-day bars for ONE symbol,
long only, one position at a time:

- Entry signal: fast EMA crosses above slow EMA at a day's close.
- Exit signal: fast EMA crosses below slow EMA at a day's close.
- Optional fixed stop-loss / target (percent from the entry fill) and an
  optional maximum holding period in bars.

Honesty mechanics (the point of this module)
--------------------------------------------
- **No lookahead.** A signal computed from day T's close can only fill at
  day T+1's open. Same-bar fills on a close-based signal would quietly
  use information that did not exist when the order would have been
  placed, and flatter every result.
- **Costs on every fill.** Brokerage (percent, with an optional INR cap),
  a bundled "other charges" percent (exchange/STT/GST/stamp-style
  charges), an optional flat fee per order, and adverse slippage in
  basis points applied against the trader on both entry and exit.
  Defaults are *illustrative assumptions*, not a quote from any broker
  and not current statutory rates; set them to your own broker's actual
  charges before reading anything into a result.
- **Pessimistic intrabar rule.** Daily bars do not say whether the high
  or the low came first. If one bar touches both stop and target, the
  stop is assumed to fill first. If a bar opens beyond the stop (a gap),
  the fill is the open, not the stop price: a stop-loss does not
  guarantee its price.
- **Position sizing** is a fixed fraction of current equity, rounded
  down to whole shares, and never more than available cash after costs.
  No leverage, no shorting (delivery-equity style), no pyramiding.
- **End of data** force-closes any open position at the last close
  (minus slippage and costs, exit reason ``end_of_data``) so trade
  statistics are never silently missing the open trade.
- **No optimisation.** There is deliberately no parameter search here.
  Trying many EMA pairs and reporting the best is how backtests lie;
  Day 9 adds walk-forward and overfitting checks. Parameters must be
  stated before looking at results.

What a result here does NOT mean
--------------------------------
A backtest is a replay of one rule on one past price series with assumed
costs and fills. It cannot prove the rule will work in future, prices
from the Day 3 pipeline are unadjusted (splits/dividends distort them),
today's liquid universe carries survivorship bias, and daily bars hide
intraday paths. Paper trading only; no buy/sell tips, no predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

from src.indicators import ema, load_tidy_bars
from src.prices import PriceBar

SCHEMA_VERSION = "1.0"

EXIT_REASONS = ("ema_cross_down", "stop_loss", "target", "time_exit", "end_of_data")


class BacktestError(ValueError):
    """Raised for invalid backtest inputs (bars, parameters, costs)."""


@dataclass(frozen=True)
class CostModel:
    """Assumed trading costs. Illustrative defaults, NOT broker quotes.

    Rates are fractions (0.0003 = 0.03%). ``slippage_bps`` is applied
    adversely: buys fill higher, sells fill lower, by that many basis
    points (5 bps = 0.05%).
    """

    brokerage_pct: float = 0.0003
    brokerage_cap_inr: Optional[float] = 20.0
    other_charges_pct: float = 0.001
    flat_fee_per_order_inr: float = 0.0
    slippage_bps: float = 5.0

    def validate(self) -> None:
        for name in ("brokerage_pct", "other_charges_pct"):
            v = getattr(self, name)
            if not math.isfinite(v) or not (0.0 <= v < 0.1):
                raise BacktestError(f"{name} must be in [0, 0.1), got {v}")
        if self.brokerage_cap_inr is not None and (
            not math.isfinite(self.brokerage_cap_inr) or self.brokerage_cap_inr < 0
        ):
            raise BacktestError("brokerage_cap_inr must be >= 0 or None")
        if not math.isfinite(self.flat_fee_per_order_inr) or self.flat_fee_per_order_inr < 0:
            raise BacktestError("flat_fee_per_order_inr must be >= 0")
        if not math.isfinite(self.slippage_bps) or not (0.0 <= self.slippage_bps < 1000.0):
            raise BacktestError(f"slippage_bps must be in [0, 1000), got {self.slippage_bps}")

    def fill_price(self, reference_price: float, side: str) -> float:
        """Reference price worsened by slippage (buy up, sell down)."""
        slip = self.slippage_bps / 10_000.0
        if side == "buy":
            return reference_price * (1.0 + slip)
        if side == "sell":
            return reference_price * (1.0 - slip)
        raise BacktestError(f"side must be 'buy' or 'sell', got {side!r}")

    def charges(self, turnover_inr: float) -> float:
        """Brokerage + other charges + flat fee for one order, in INR."""
        brokerage = turnover_inr * self.brokerage_pct
        if self.brokerage_cap_inr is not None:
            brokerage = min(brokerage, self.brokerage_cap_inr)
        return brokerage + turnover_inr * self.other_charges_pct + self.flat_fee_per_order_inr


@dataclass(frozen=True)
class BacktestConfig:
    """Every choice of the replay, stated up front (no hidden tuning)."""

    initial_capital_inr: float = 100_000.0
    ema_fast: int = 20
    ema_slow: int = 50
    position_fraction: float = 0.25  # of current equity, per trade
    stop_loss_pct: Optional[float] = None   # e.g. 0.05 = 5% below entry fill
    target_pct: Optional[float] = None      # e.g. 0.10 = 10% above entry fill
    max_holding_bars: Optional[int] = None
    costs: CostModel = field(default_factory=CostModel)

    def validate(self) -> None:
        if not math.isfinite(self.initial_capital_inr) or self.initial_capital_inr <= 0:
            raise BacktestError("initial_capital_inr must be > 0")
        if self.ema_fast < 1 or self.ema_slow < 2 or self.ema_fast >= self.ema_slow:
            raise BacktestError(
                f"need 1 <= ema_fast < ema_slow, got {self.ema_fast}/{self.ema_slow}"
            )
        if not (0.0 < self.position_fraction <= 1.0):
            raise BacktestError("position_fraction must be in (0, 1]")
        for name in ("stop_loss_pct", "target_pct"):
            v = getattr(self, name)
            if v is not None and (not math.isfinite(v) or not (0.0 < v < 1.0)):
                raise BacktestError(f"{name} must be in (0, 1) or None, got {v}")
        if self.max_holding_bars is not None and self.max_holding_bars < 1:
            raise BacktestError("max_holding_bars must be >= 1 or None")
        self.costs.validate()


@dataclass
class BacktestTrade:
    symbol: str
    signal_date: date          # close that produced the entry signal
    entry_date: date           # next bar's open (never the signal bar)
    entry_reference_price: float   # that open, before slippage
    entry_fill_price: float        # after adverse slippage
    quantity: int
    exit_signal_date: Optional[date]  # None for stop/target/time/end exits
    exit_date: date
    exit_reference_price: float
    exit_fill_price: float
    exit_reason: str
    entry_costs_inr: float
    exit_costs_inr: float
    gross_pnl_inr: float       # reference prices, before slippage and charges
    net_pnl_inr: float         # fill prices minus all charges: the honest number
    holding_bars: int

    @property
    def total_costs_inr(self) -> float:
        # Charges plus the slippage drag embedded in fill vs reference.
        slippage = (
            (self.entry_fill_price - self.entry_reference_price)
            + (self.exit_reference_price - self.exit_fill_price)
        ) * self.quantity
        return round(self.entry_costs_inr + self.exit_costs_inr + slippage, 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("signal_date", "entry_date", "exit_signal_date", "exit_date"):
            d[k] = d[k].isoformat() if d[k] is not None else None
        d["total_costs_inr"] = self.total_costs_inr
        return d


@dataclass
class EquityPoint:
    date: date
    cash_inr: float
    position_value_inr: float  # marked at close; entry charges already in cash
    equity_inr: float
    in_position: bool


@dataclass
class BacktestResult:
    symbol: str
    config: BacktestConfig
    bars: int
    first_date: date
    last_date: date
    trades: list[BacktestTrade]
    equity_curve: list[EquityPoint]
    skipped_signals: int  # entry signals that could not be sized/filled

    def summary(self) -> dict:
        cfg = self.config
        final_equity = self.equity_curve[-1].equity_inr if self.equity_curve else cfg.initial_capital_inr
        net = [t.net_pnl_inr for t in self.trades]
        wins = [p for p in net if p > 0]
        losses = [p for p in net if p < 0]
        days = (self.last_date - self.first_date).days
        # CAGR over a few weeks annualises noise; only report it for >= 1 year.
        cagr = None
        if days >= 365 and final_equity > 0:
            cagr = round(((final_equity / cfg.initial_capital_inr) ** (365.0 / days) - 1.0) * 100.0, 2)
        peak, max_dd_pct, max_dd_inr = -math.inf, 0.0, 0.0
        for pt in self.equity_curve:
            peak = max(peak, pt.equity_inr)
            if peak > 0:
                dd = peak - pt.equity_inr
                max_dd_inr = max(max_dd_inr, dd)
                max_dd_pct = max(max_dd_pct, 100.0 * dd / peak)
        gross_profit, gross_loss = sum(wins), -sum(losses)
        return {
            "schema_version": SCHEMA_VERSION,
            "symbol": self.symbol,
            "bars": self.bars,
            "first_date": self.first_date.isoformat(),
            "last_date": self.last_date.isoformat(),
            "config": {
                "initial_capital_inr": cfg.initial_capital_inr,
                "ema_fast": cfg.ema_fast,
                "ema_slow": cfg.ema_slow,
                "position_fraction": cfg.position_fraction,
                "stop_loss_pct": cfg.stop_loss_pct,
                "target_pct": cfg.target_pct,
                "max_holding_bars": cfg.max_holding_bars,
                "costs": asdict(cfg.costs),
            },
            "final_equity_inr": round(final_equity, 2),
            "net_pnl_inr": round(final_equity - cfg.initial_capital_inr, 2),
            "total_return_pct": round(
                100.0 * (final_equity / cfg.initial_capital_inr - 1.0), 2
            ),
            "cagr_pct": cagr,
            "max_drawdown_pct": round(max_dd_pct, 2),
            "max_drawdown_inr": round(max_dd_inr, 2),
            "trade_count": len(self.trades),
            "skipped_signals": self.skipped_signals,
            "win_rate_pct": round(100.0 * len(wins) / len(net), 2) if net else None,
            "expectancy_inr_per_trade": round(sum(net) / len(net), 2) if net else None,
            # None (not infinity) when there are no losing trades to divide by.
            "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss > 0 else None,
            "gross_pnl_inr": round(sum(t.gross_pnl_inr for t in self.trades), 2),
            "total_costs_inr": round(sum(t.total_costs_inr for t in self.trades), 2),
            "exposure_pct_of_bars": round(
                100.0 * sum(p.in_position for p in self.equity_curve) / len(self.equity_curve), 2
            ) if self.equity_curve else None,
            "note": (
                "Past replay with assumed costs/fills on unadjusted prices; "
                "not a prediction and not proof the rule works. Few trades "
                "means weak evidence (Day 9 honesty checks). Cost defaults "
                "are illustrative assumptions, not broker/statutory quotes."
            ),
        }


def crossover_signals(bars: Sequence[PriceBar], ema_fast: int, ema_slow: int) -> list[Optional[str]]:
    """Per-bar signal from that bar's close: 'enter', 'exit', or None.

    Pure function of bars up to each index (prefix-invariant): appending
    future bars never changes an earlier signal.
    """
    closes = [b.close for b in bars]
    fast, slow = ema(closes, ema_fast), ema(closes, ema_slow)
    signals: list[Optional[str]] = [None] * len(bars)
    for i in range(1, len(bars)):
        if None in (fast[i - 1], slow[i - 1], fast[i], slow[i]):
            continue
        if fast[i - 1] <= slow[i - 1] and fast[i] > slow[i]:
            signals[i] = "enter"
        elif fast[i - 1] >= slow[i - 1] and fast[i] < slow[i]:
            signals[i] = "exit"
    return signals


def _check_bars(bars: Sequence[PriceBar]) -> str:
    if not bars:
        raise BacktestError("no bars supplied")
    symbols = {b.symbol for b in bars}
    if len(symbols) != 1:
        raise BacktestError(f"expected one symbol, got {sorted(symbols)}")
    for prev, cur in zip(bars, bars[1:]):
        if cur.date <= prev.date:
            raise BacktestError(
                f"bars not strictly increasing by date: {prev.date} then {cur.date}"
            )
    for bar in bars:
        errors = bar.validate()
        if errors:
            raise BacktestError(f"{bar.symbol} {bar.date}: {'; '.join(errors)}")
    return bars[0].symbol


def run_backtest(bars: Sequence[PriceBar], config: Optional[BacktestConfig] = None) -> BacktestResult:
    cfg = config or BacktestConfig()
    cfg.validate()
    symbol = _check_bars(bars)
    signals = crossover_signals(bars, cfg.ema_fast, cfg.ema_slow)

    cash = cfg.initial_capital_inr
    trades: list[BacktestTrade] = []
    curve: list[EquityPoint] = []
    skipped = 0
    pos: Optional[dict] = None        # open position state
    pending_entry: Optional[date] = None   # signal date awaiting next open
    pending_exit: Optional[date] = None

    def close_position(i: int, reference: float, reason: str,
                       exit_signal_date: Optional[date]) -> None:
        nonlocal cash, pos
        fill = cfg.costs.fill_price(reference, "sell")
        turnover = fill * pos["quantity"]
        charges = cfg.costs.charges(turnover)
        cash += turnover - charges
        trades.append(BacktestTrade(
            symbol=symbol,
            signal_date=pos["signal_date"],
            entry_date=pos["entry_date"],
            entry_reference_price=round(pos["entry_reference"], 4),
            entry_fill_price=round(pos["entry_fill"], 4),
            quantity=pos["quantity"],
            exit_signal_date=exit_signal_date,
            exit_date=bars[i].date,
            exit_reference_price=round(reference, 4),
            exit_fill_price=round(fill, 4),
            exit_reason=reason,
            entry_costs_inr=round(pos["entry_charges"], 2),
            exit_costs_inr=round(charges, 2),
            gross_pnl_inr=round((reference - pos["entry_reference"]) * pos["quantity"], 2),
            net_pnl_inr=round(
                (fill - pos["entry_fill"]) * pos["quantity"] - pos["entry_charges"] - charges, 2
            ),
            holding_bars=i - pos["entry_index"] + 1,
        ))
        pos = None

    for i, bar in enumerate(bars):
        # 1) Fill yesterday's close-based signals at today's open.
        if pending_exit is not None and pos is not None:
            close_position(i, bar.open, "ema_cross_down", pending_exit)
            pending_exit = None
        if pending_entry is not None and pos is None:
            fill = cfg.costs.fill_price(bar.open, "buy")
            equity_now = cash  # flat, so cash is equity
            budget = equity_now * cfg.position_fraction
            qty = int(budget // fill) if fill > 0 else 0
            # Shrink until fill + charges fit in cash (charges grow with qty).
            while qty > 0 and fill * qty + cfg.costs.charges(fill * qty) > cash:
                qty -= 1
            if qty <= 0:
                skipped += 1
            else:
                charges = cfg.costs.charges(fill * qty)
                cash -= fill * qty + charges
                pos = {
                    "signal_date": pending_entry,
                    "entry_date": bar.date,
                    "entry_index": i,
                    "entry_reference": bar.open,
                    "entry_fill": fill,
                    "entry_charges": charges,
                    "quantity": qty,
                    "stop": fill * (1.0 - cfg.stop_loss_pct) if cfg.stop_loss_pct else None,
                    "target": fill * (1.0 + cfg.target_pct) if cfg.target_pct else None,
                }
            pending_entry = None

        # 2) Intrabar stop/target on the open position (incl. entry bar:
        #    entered at the open, so the rest of that bar is live).
        if pos is not None and (pos["stop"] is not None or pos["target"] is not None):
            stop_hit = pos["stop"] is not None and bar.low <= pos["stop"]
            target_hit = pos["target"] is not None and bar.high >= pos["target"]
            if stop_hit:
                # Gap through the stop fills at the (worse) open.
                close_position(i, min(bar.open, pos["stop"]), "stop_loss", None)
            elif target_hit:
                close_position(i, max(bar.open, pos["target"]), "target", None)

        # 3) Time exit at the close once the holding limit is reached.
        if (
            pos is not None
            and cfg.max_holding_bars is not None
            and i - pos["entry_index"] + 1 >= cfg.max_holding_bars
        ):
            close_position(i, bar.close, "time_exit", None)

        # 4) Mark to market at the close.
        position_value = pos["quantity"] * bar.close if pos else 0.0
        curve.append(EquityPoint(
            date=bar.date,
            cash_inr=round(cash, 2),
            position_value_inr=round(position_value, 2),
            equity_inr=round(cash + position_value, 2),
            in_position=pos is not None,
        ))

        # 5) Today's close signal becomes tomorrow's pending order. An
        #    entry signal on the last bar can never fill; count it skipped.
        if signals[i] == "enter" and pos is None and pending_entry is None:
            if i == len(bars) - 1:
                skipped += 1
            else:
                pending_entry = bar.date
        elif signals[i] == "exit" and pos is not None:
            if i == len(bars) - 1:
                pass  # handled by end-of-data close below
            else:
                pending_exit = bar.date

    # Force-close anything still open at the last close, with costs, and
    # restate the final equity point so the curve ends at realised cash.
    if pos is not None:
        close_position(len(bars) - 1, bars[-1].close, "end_of_data", None)
        curve[-1] = EquityPoint(
            date=bars[-1].date, cash_inr=round(cash, 2),
            position_value_inr=0.0, equity_inr=round(cash, 2), in_position=True,
        )

    return BacktestResult(
        symbol=symbol, config=cfg, bars=len(bars),
        first_date=bars[0].date, last_date=bars[-1].date,
        trades=trades, equity_curve=curve, skipped_signals=skipped,
    )


def write_trades_csv(result: BacktestResult, path: Path) -> None:
    rows = [t.to_dict() for t in result.trades]
    fields = list(rows[0].keys()) if rows else [
        "symbol", "signal_date", "entry_date", "entry_fill_price", "quantity",
        "exit_date", "exit_fill_price", "exit_reason", "net_pnl_inr",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_equity_csv(result: BacktestResult, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "cash_inr", "position_value_inr", "equity_inr", "in_position"])
        for p in result.equity_curve:
            writer.writerow([p.date.isoformat(), p.cash_inr, p.position_value_inr,
                             p.equity_inr, str(p.in_position).lower()])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cost-aware EMA-crossover backtest (paper only, no lookahead)."
    )
    parser.add_argument("prices_csv", help="tidy OHLCV CSV (Day 3 pipeline output)")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--fast", type=int, default=20)
    parser.add_argument("--slow", type=int, default=50)
    parser.add_argument("--position-fraction", type=float, default=0.25)
    parser.add_argument("--stop-loss-pct", type=float, default=None,
                        help="e.g. 0.05 for a 5%% stop below entry fill")
    parser.add_argument("--target-pct", type=float, default=None)
    parser.add_argument("--max-holding-bars", type=int, default=None)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--trades-csv", default=None)
    parser.add_argument("--equity-csv", default=None)
    args = parser.parse_args(argv)
    try:
        bars = load_tidy_bars(Path(args.prices_csv), args.symbol)
        result = run_backtest(bars, BacktestConfig(
            initial_capital_inr=args.capital,
            ema_fast=args.fast, ema_slow=args.slow,
            position_fraction=args.position_fraction,
            stop_loss_pct=args.stop_loss_pct,
            target_pct=args.target_pct,
            max_holding_bars=args.max_holding_bars,
            costs=CostModel(slippage_bps=args.slippage_bps),
        ))
    except (BacktestError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.trades_csv:
        write_trades_csv(result, Path(args.trades_csv))
    if args.equity_csv:
        write_equity_csv(result, Path(args.equity_csv))
    out = result.summary()
    out["trades"] = [t.to_dict() for t in result.trades]
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
