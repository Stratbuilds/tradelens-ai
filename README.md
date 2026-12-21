# TradeLens AI

**AI Trading Journal + Strategy Honesty Checker** — paper trading only.

Most traders remember their winning trades and fool themselves. TradeLens AI is
the strict teacher: it records every paper trade with its reason, tags the setup
and the market regime, backtests the rules with real costs, and produces a
plain-English coach report backed by the trader's own numbers.

> Status: building in public, one piece per day, 22 Dec 2026 – 10 Jan 2027.
> Not investment advice. No real-money trading, no buy/sell tips, no
> prediction claims.

## What it will do

1. **Trade journal** — log paper trades (stock, entry, stop-loss, target,
   reason in plain words) with validation.
2. **AI setup tagging** — classify setups (breakout / pullback / momentum /
   news-based) and flag missing risk rules, structured output.
3. **Regime context** — stamp each trade with the FII/DII market regime,
   building on [Who Moves Indian Markets](https://github.com/Stratbuilds/who-moves-indian-markets).
4. **Honesty audit** — cost-aware backtesting, walk-forward checks,
   overfitting red flags.
5. **Coach report** — weekly plain-English report; every claim traceable to
   computed numbers.

## Roadmap

See [docs/roadmap.md](docs/roadmap.md) for the day-by-day build plan and
[docs/blueprint.md](docs/blueprint.md) for the design.

## Honest limitations

- Paper trading only; backtests include brokerage/slippage assumptions and
  still cannot prove future performance.
- Sample data is labelled as sample; no fabricated accuracy numbers.
- Correlation is not causation; regime tags describe context, not causes.
