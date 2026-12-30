"""Backtest honesty checks for TradeLens AI (Day 9).

Day 8 replays one stated rule with costs and no lookahead. This module
asks the harder question: *should anyone believe the result?* It never
tunes parameters and never upgrades a result to "proven". It checks:

1. **Chronological split** — the same stated config on an earlier
   ("in-sample") segment and a later ("out-of-sample") segment, in time
   order, never shuffled. Shuffling time series leaks the future into
   the past. If performance collapses out of sample, that is reported,
   not hidden.
2. **Walk-forward folds** — expanding history, successive test windows.
   Each fold replays the *same* config (nothing is fitted on the train
   segment — the EMA rule has no fitted parameters, and this module
   refuses to invent a fitting step). Indicator warm-up uses bars
   before the test window (legitimate: they are in the past), but only
   trades *entering* inside the test window are counted.
3. **Trade-count and concentration warnings** — a result built on a
   handful of trades, or on one lucky trade, is weak evidence no
   matter how good the headline number looks.
4. **Uncertainty, shown** — a Wilson interval for the win rate and a
   normal-approximation interval for expectancy per trade. If the
   expectancy interval includes zero, "profitable" is not established.
5. **Parameter sensitivity, reported whole** — nearby EMA pairs are
   replayed and *every* result is reported. The point is the opposite
   of optimisation: if only one narrow parameter peak is profitable
   while its neighbours lose, that peak is an overfitting red flag.
   This module never returns a "best" parameter set.

Verdicts are capped at ``moderate`` evidence. A backtest on one symbol
with assumed costs/fills and unadjusted prices can never be "strong"
evidence, and past replay cannot prove future performance. Paper
trading only; no buy/sell tips, no predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from src.backtest import BacktestConfig, BacktestError, BacktestResult, CostModel, run_backtest
from src.indicators import load_tidy_bars
from src.prices import PriceBar

SCHEMA_VERSION = "1.0"
MAX_SENSITIVITY_COMBOS = 25  # a robustness check, not a search grid


class HonestyError(ValueError):
    """Raised for invalid honesty-check inputs."""


@dataclass(frozen=True)
class HonestyThresholds:
    """A-priori warning thresholds, stated before looking at results.

    These are rules of thumb for *evidence quality*, not fitted values
    and not trading advice.
    """

    min_trades_evidence: int = 30        # below: too few to conclude much
    min_trades_severe: int = 10          # below: anecdote, not evidence
    top_trade_share_warn: float = 0.50   # one trade > 50% of gross profit
    top3_share_warn: float = 0.80        # top 3 trades > 80% of gross profit
    cost_drag_warn: float = 0.30         # costs > 30% of gross profit
    end_of_data_share_warn: float = 0.34  # many trades never really exited
    sensitivity_profitable_share_warn: float = 0.34  # only a narrow peak works

    def validate(self) -> None:
        if not (0 < self.min_trades_severe <= self.min_trades_evidence):
            raise HonestyError("need 0 < min_trades_severe <= min_trades_evidence")
        for name in ("top_trade_share_warn", "top3_share_warn", "cost_drag_warn",
                     "end_of_data_share_warn", "sensitivity_profitable_share_warn"):
            v = getattr(self, name)
            if not (0.0 < v <= 1.0):
                raise HonestyError(f"{name} must be in (0, 1], got {v}")


@dataclass
class Flag:
    code: str
    severity: str  # "info" | "warn" | "severe"
    message: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Uncertainty helpers (deterministic; no random bootstrap)
# --------------------------------------------------------------------------

def wilson_interval(wins: int, total: int, z: float = 1.96) -> Optional[tuple[float, float]]:
    """Wilson score interval for a win rate, as fractions in [0, 1].

    With few trades this interval is honestly wide — that width is the
    point. Returns None when there are no trades.
    """
    if total <= 0:
        return None
    if not (0 <= wins <= total):
        raise HonestyError(f"wins must be in [0, total], got {wins}/{total}")
    p = wins / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def expectancy_interval(net_pnls: Sequence[float], z: float = 1.96) -> Optional[dict]:
    """Mean net P&L per trade with a normal-approximation interval.

    Trade P&Ls are not really normal, so treat this as a rough
    uncertainty scale, not a precise confidence statement. Returns
    None with fewer than 2 trades (no spread can be estimated).
    """
    n = len(net_pnls)
    if n < 2:
        return None
    mean = statistics.fmean(net_pnls)
    sd = statistics.stdev(net_pnls)
    half = z * sd / math.sqrt(n)
    return {
        "trades": n,
        "mean_inr": round(mean, 2),
        "stdev_inr": round(sd, 2),
        "interval_low_inr": round(mean - half, 2),
        "interval_high_inr": round(mean + half, 2),
        "includes_zero": (mean - half) <= 0.0 <= (mean + half),
    }


# --------------------------------------------------------------------------
# Single-result audit
# --------------------------------------------------------------------------

def audit_result(result: BacktestResult,
                 thresholds: Optional[HonestyThresholds] = None) -> list[Flag]:
    """Red-flag checks on one backtest result. Empty list != proven."""
    th = thresholds or HonestyThresholds()
    th.validate()
    flags: list[Flag] = []
    trades = result.trades
    n = len(trades)
    net = [t.net_pnl_inr for t in trades]
    wins = [p for p in net if p > 0]
    gross_profit = sum(wins)

    if n == 0:
        flags.append(Flag(
            "no_trades", "severe",
            "The rule never traded in this window; there is no result to believe.",
            {"bars": result.bars}))
        return flags
    if n < th.min_trades_severe:
        flags.append(Flag(
            "very_few_trades", "severe",
            f"Only {n} trade(s): an anecdote, not evidence. Win rate and "
            "expectancy from this few trades can swing wildly by luck.",
            {"trades": n, "threshold": th.min_trades_severe}))
    elif n < th.min_trades_evidence:
        flags.append(Flag(
            "few_trades", "warn",
            f"Only {n} trades (below the {th.min_trades_evidence}-trade "
            "evidence threshold): treat every statistic as rough.",
            {"trades": n, "threshold": th.min_trades_evidence}))

    if gross_profit > 0:
        ranked = sorted(wins, reverse=True)
        top1 = ranked[0] / gross_profit
        if top1 > th.top_trade_share_warn:
            flags.append(Flag(
                "single_trade_concentration", "warn",
                f"One trade supplied {top1:.0%} of gross profit; remove it "
                "and the story may change. Concentration is not an edge.",
                {"top_trade_share_of_gross_profit": round(top1, 4)}))
        top3 = sum(ranked[:3]) / gross_profit
        if len(ranked) > 3 and top3 > th.top3_share_warn:
            flags.append(Flag(
                "top3_concentration", "warn",
                f"The top 3 trades supplied {top3:.0%} of gross profit; "
                "the rest contributed little.",
                {"top3_share_of_gross_profit": round(top3, 4)}))
        total_costs = sum(t.total_costs_inr for t in trades)
        drag = total_costs / gross_profit
        if drag > th.cost_drag_warn:
            flags.append(Flag(
                "high_cost_drag", "warn",
                f"Costs consumed {drag:.0%} of gross profit; small changes "
                "in assumed brokerage/slippage could flip the result.",
                {"total_costs_inr": round(total_costs, 2),
                 "cost_share_of_gross_profit": round(drag, 4)}))

    if wins and len(wins) == n and n < th.min_trades_evidence:
        flags.append(Flag(
            "no_losing_trades_small_sample", "warn",
            "No losing trades in a small sample usually means the sample "
            "is too small or too kind, not that losses are impossible.",
            {"trades": n}))

    interval = expectancy_interval(net)
    if interval and interval["includes_zero"]:
        flags.append(Flag(
            "expectancy_interval_includes_zero", "warn",
            "The expectancy interval includes zero: these trades do not "
            "establish that the rule makes money after costs.",
            interval))

    forced = sum(1 for t in trades if t.exit_reason == "end_of_data")
    if forced / n > th.end_of_data_share_warn:
        flags.append(Flag(
            "many_forced_exits", "warn",
            f"{forced} of {n} trades were force-closed at end of data; "
            "their exits were chosen by the calendar, not the rule.",
            {"forced_exits": forced, "trades": n}))
    if result.skipped_signals:
        flags.append(Flag(
            "skipped_signals", "info",
            f"{result.skipped_signals} entry signal(s) could not be sized "
            "and were skipped; the replay is not every signal.",
            {"skipped_signals": result.skipped_signals}))
    return flags


def result_evidence(result: BacktestResult) -> dict:
    """Compact, traceable numbers for one segment/fold (no new claims)."""
    net = [t.net_pnl_inr for t in result.trades]
    wins = sum(1 for p in net if p > 0)
    wi = wilson_interval(wins, len(net))
    return {
        "first_date": result.first_date.isoformat(),
        "last_date": result.last_date.isoformat(),
        "bars": result.bars,
        "trade_count": len(net),
        "net_pnl_inr": round(sum(net), 2),
        "win_rate_pct": round(100.0 * wins / len(net), 2) if net else None,
        "win_rate_wilson_95_pct": (
            [round(100.0 * wi[0], 2), round(100.0 * wi[1], 2)] if wi else None),
        "expectancy": expectancy_interval(net),
        "total_costs_inr": round(sum(t.total_costs_inr for t in result.trades), 2),
        "skipped_signals": result.skipped_signals,
    }


# --------------------------------------------------------------------------
# Chronological split + walk-forward
# --------------------------------------------------------------------------

def _check_bars(bars: Sequence[PriceBar]) -> None:
    if len(bars) < 4:
        raise HonestyError(f"need at least 4 bars, got {len(bars)}")
    symbols = {b.symbol for b in bars}
    if len(symbols) != 1:
        raise HonestyError(f"expected one symbol, got {sorted(symbols)}")
    dates = [b.date for b in bars]
    if dates != sorted(dates) or len(set(dates)) != len(dates):
        raise HonestyError("bars must be in strictly increasing date order")


def chronological_split(bars: Sequence[PriceBar], train_fraction: float = 0.6,
                        config: Optional[BacktestConfig] = None) -> dict:
    """Same config, earlier segment vs later segment. Never shuffled.

    The out-of-sample segment is replayed with indicator warm-up from
    the bars just before it (past data, so no lookahead), counting only
    trades that enter inside the segment. Capital resets to the stated
    initial amount for each segment so the two are comparable.
    """
    _check_bars(bars)
    if not (0.0 < train_fraction < 1.0):
        raise HonestyError(f"train_fraction must be in (0, 1), got {train_fraction}")
    cfg = config or BacktestConfig()
    cut = int(len(bars) * train_fraction)
    if cut < 2 or len(bars) - cut < 2:
        raise HonestyError("split leaves a segment with fewer than 2 bars")
    in_sample = run_backtest(list(bars[:cut]), cfg)
    out_sample = _run_test_window(bars, cut, len(bars), cfg)
    flags: list[Flag] = []
    in_net = sum(t.net_pnl_inr for t in in_sample.trades)
    out_net = sum(t.net_pnl_inr for t in out_sample.trades)
    if in_net > 0 and out_net <= 0:
        flags.append(Flag(
            "out_of_sample_collapse", "severe",
            "Profitable in the earlier segment, not profitable in the "
            "later one. That is what overfitting / a changed market "
            "looks like; the in-sample number should not be quoted alone.",
            {"in_sample_net_inr": round(in_net, 2),
             "out_of_sample_net_inr": round(out_net, 2)}))
    elif in_sample.trades and not out_sample.trades:
        flags.append(Flag(
            "no_out_of_sample_trades", "warn",
            "The rule never traded out of sample, so nothing was tested "
            "on unseen data.",
            {"in_sample_trades": len(in_sample.trades)}))
    return {
        "train_fraction": train_fraction,
        "cut_date": bars[cut].date.isoformat(),
        "in_sample": result_evidence(in_sample),
        "out_of_sample": result_evidence(out_sample),
        "flags": [f.to_dict() for f in flags],
        "_results": (in_sample, out_sample),
    }


def _run_test_window(bars: Sequence[PriceBar], start: int, end: int,
                     cfg: BacktestConfig) -> BacktestResult:
    """Replay bars[start:end] with EMA warm-up from preceding bars.

    Only trades entering inside the window are kept. A position opened
    during warm-up and closed inside the window is excluded (its entry
    decision belongs to the earlier segment); the window's own open
    position is force-closed at its end by the engine.
    """
    warmup = max(0, start - cfg.ema_slow)
    result = run_backtest(list(bars[warmup:end]), cfg)
    window_start = bars[start].date
    kept = [t for t in result.trades if t.entry_date >= window_start]
    return BacktestResult(
        symbol=result.symbol, config=result.config,
        bars=end - start, first_date=bars[start].date,
        last_date=bars[end - 1].date, trades=kept,
        equity_curve=[p for p in result.equity_curve if p.date >= window_start],
        skipped_signals=result.skipped_signals,
    )


def walk_forward(bars: Sequence[PriceBar], n_folds: int = 3,
                 config: Optional[BacktestConfig] = None) -> dict:
    """Expanding-history folds: successive test windows, same config.

    Nothing is fitted on the history segment — the rule's parameters
    are stated up front. The folds answer: did the same rule keep
    behaving similarly in later, unseen windows?
    """
    _check_bars(bars)
    if n_folds < 1:
        raise HonestyError(f"n_folds must be >= 1, got {n_folds}")
    cfg = config or BacktestConfig()
    chunk = len(bars) // (n_folds + 1)
    if chunk < 2:
        raise HonestyError(
            f"{len(bars)} bars cannot make {n_folds} folds of >= 2 bars each")
    folds = []
    for i in range(1, n_folds + 1):
        start = chunk * i
        end = len(bars) if i == n_folds else chunk * (i + 1)
        result = _run_test_window(bars, start, end, cfg)
        ev = result_evidence(result)
        ev["fold"] = i
        ev["history_bars_before_window"] = start
        folds.append(ev)
    profitable = sum(1 for f in folds if f["net_pnl_inr"] > 0)
    traded = sum(1 for f in folds if f["trade_count"] > 0)
    flags: list[Flag] = []
    if traded and profitable == 0:
        flags.append(Flag(
            "no_profitable_fold", "severe",
            "No walk-forward test window was profitable after costs.",
            {"folds": n_folds, "folds_with_trades": traded}))
    elif traded >= 2 and profitable < traded:
        flags.append(Flag(
            "inconsistent_folds", "warn",
            f"Only {profitable} of {traded} traded folds were profitable; "
            "performance is window-dependent, not steady.",
            {"profitable_folds": profitable, "folds_with_trades": traded}))
    if traded < n_folds:
        flags.append(Flag(
            "folds_without_trades", "info",
            f"{n_folds - traded} of {n_folds} folds had no trades; those "
            "windows tested nothing.",
            {"folds": n_folds, "folds_with_trades": traded}))
    return {"n_folds": n_folds, "folds": folds,
            "flags": [f.to_dict() for f in flags]}


# --------------------------------------------------------------------------
# Parameter sensitivity (report every combo; never pick a winner)
# --------------------------------------------------------------------------

def parameter_sensitivity(bars: Sequence[PriceBar],
                          base_config: Optional[BacktestConfig] = None,
                          fast_values: Sequence[int] = (5, 10, 20),
                          slow_values: Sequence[int] = (20, 50, 100),
                          thresholds: Optional[HonestyThresholds] = None) -> dict:
    """Replay nearby EMA pairs and report ALL of them.

    A robust rule should not depend on one magic pair. If only a small
    share of neighbours is profitable, the profitable one is likely a
    curve-fit peak. There is deliberately no "best" in the output.
    """
    _check_bars(bars)
    th = thresholds or HonestyThresholds()
    th.validate()
    base = base_config or BacktestConfig()
    combos = [(f, s) for f in fast_values for s in slow_values if f < s]
    if not combos:
        raise HonestyError("no valid fast<slow EMA combinations supplied")
    if len(combos) > MAX_SENSITIVITY_COMBOS:
        raise HonestyError(
            f"{len(combos)} combinations is a search grid, not a robustness "
            f"check (limit {MAX_SENSITIVITY_COMBOS}); narrow the values")
    rows = []
    for fast, slow in combos:
        cfg = BacktestConfig(
            initial_capital_inr=base.initial_capital_inr, ema_fast=fast,
            ema_slow=slow, position_fraction=base.position_fraction,
            stop_loss_pct=base.stop_loss_pct, target_pct=base.target_pct,
            max_holding_bars=base.max_holding_bars, costs=base.costs)
        result = run_backtest(list(bars), cfg)
        rows.append({
            "ema_fast": fast, "ema_slow": slow,
            "trade_count": len(result.trades),
            "net_pnl_inr": round(sum(t.net_pnl_inr for t in result.trades), 2),
        })
    nets = [r["net_pnl_inr"] for r in rows]
    profitable_share = sum(1 for v in nets if v > 0) / len(nets)
    flags: list[Flag] = []
    if profitable_share <= th.sensitivity_profitable_share_warn:
        flags.append(Flag(
            "narrow_parameter_peak", "warn",
            f"Only {profitable_share:.0%} of nearby EMA pairs were "
            "profitable; a single profitable pair among losing neighbours "
            "is an overfitting red flag, not a discovery.",
            {"profitable_share": round(profitable_share, 4),
             "combinations": len(rows)}))
    return {
        "combinations": rows,  # every combo, in stated order; no winner picked
        "median_net_pnl_inr": round(statistics.median(nets), 2),
        "profitable_share": round(profitable_share, 4),
        "flags": [f.to_dict() for f in flags],
        "note": ("Robustness check only. Choosing the best row after seeing "
                 "these results would be optimisation on the same data and "
                 "would invalidate the out-of-sample checks."),
    }


# --------------------------------------------------------------------------
# Full audit + verdict (capped at "moderate")
# --------------------------------------------------------------------------

def audit_backtest(bars: Sequence[PriceBar],
                   config: Optional[BacktestConfig] = None,
                   thresholds: Optional[HonestyThresholds] = None,
                   train_fraction: float = 0.6, n_folds: int = 3,
                   sensitivity: bool = True) -> dict:
    """Full honesty audit: full run + split + walk-forward + sensitivity."""
    _check_bars(bars)
    th = thresholds or HonestyThresholds()
    th.validate()
    cfg = config or BacktestConfig()
    full = run_backtest(list(bars), cfg)
    flags = audit_result(full, th)
    split = chronological_split(bars, train_fraction, cfg)
    wf = walk_forward(bars, n_folds, cfg)
    sens = parameter_sensitivity(bars, cfg, thresholds=th) if sensitivity else None

    all_flags = [f.to_dict() for f in flags] + split["flags"] + wf["flags"]
    if sens:
        all_flags += sens["flags"]
    severe = [f for f in all_flags if f["severity"] == "severe"]
    warns = [f for f in all_flags if f["severity"] == "warn"]
    out_net = split["out_of_sample"]["net_pnl_inr"]
    if severe or len(full.trades) < th.min_trades_severe:
        verdict = "insufficient"
    elif len(full.trades) < th.min_trades_evidence or warns or out_net <= 0:
        verdict = "weak"
    else:
        # Capped: one symbol, assumed fills/costs, unadjusted prices.
        verdict = "moderate"
    split.pop("_results", None)
    return {
        "schema_version": SCHEMA_VERSION,
        "symbol": full.symbol,
        "config": {"ema_fast": cfg.ema_fast, "ema_slow": cfg.ema_slow,
                   "initial_capital_inr": cfg.initial_capital_inr,
                   "position_fraction": cfg.position_fraction},
        "thresholds": asdict(th),
        "full_period": result_evidence(full),
        "chronological_split": split,
        "walk_forward": wf,
        "parameter_sensitivity": sens,
        "flags": all_flags,
        "evidence_strength": verdict,
        "verdict_note": (
            "Evidence strength is capped at 'moderate': one symbol, assumed "
            "costs/fills, unadjusted prices, survivorship bias in any "
            "present-day universe. A backtest cannot prove future "
            "performance; paper trading only, not investment advice."),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backtest honesty checks: split, walk-forward, red flags "
                    "(paper only; never optimises, never proves a rule).")
    parser.add_argument("prices_csv", help="tidy OHLCV CSV (Day 3 pipeline output)")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--fast", type=int, default=20)
    parser.add_argument("--slow", type=int, default=50)
    parser.add_argument("--position-fraction", type=float, default=0.25)
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--no-sensitivity", action="store_true")
    args = parser.parse_args(argv)
    try:
        bars = load_tidy_bars(Path(args.prices_csv), args.symbol)
        report = audit_backtest(
            bars,
            BacktestConfig(initial_capital_inr=args.capital, ema_fast=args.fast,
                           ema_slow=args.slow,
                           position_fraction=args.position_fraction,
                           costs=CostModel(slippage_bps=args.slippage_bps)),
            train_fraction=args.train_fraction, n_folds=args.folds,
            sensitivity=not args.no_sensitivity)
    except (HonestyError, BacktestError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
