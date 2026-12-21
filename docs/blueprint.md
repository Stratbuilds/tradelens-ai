# TradeLens AI — blueprint

## Question
Does a trader's strategy actually work — in which market conditions, after real
costs — or is the trader fooling himself with selective memory?

## Architecture
- `src/journal.py` — trade journal data model + validation (Day 2)
- `src/prices.py` — NSE price pipeline with source manifest (Day 3)
- `src/market_context.py` — Nifty trend + India VIX context tagger (Day 4)
- `src/indicators.py` — RSI/EMA/ATR/volume with tests (Day 5)
- `src/classifier.py` — AI setup classifier, structured output (Day 6)
- `src/risk.py` — position sizing / stop-loss / risk-per-trade checks (Day 7)
- `src/backtest.py` — cost-aware backtest engine (Day 8)
- `src/honesty.py` — walk-forward + overfitting checks (Day 9)
- `src/analytics.py` — performance by setup and market context (Day 10)
- `src/coach.py` — plain-English coach report from computed numbers (Day 12)
- `outputs/dashboard.html` — static dashboard (Day 13)

## Integrity rules
Paper trading only. No buy/sell tips. No prediction claims. Sample data
labelled. Backtests include costs and state limitations. Every coach-report
claim traceable to a computed number.
