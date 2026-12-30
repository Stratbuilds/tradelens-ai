# Risk-rule checker (Day 7)

`src/risk.py` answers, in rupees, the question the journal and classifier
left open: given a stated paper capital, is this trade sized sanely?
Paper trading only — it places no orders, recommends no trades, and a
"pass" means the plan obeyed the stated rules, not that the trade will
work.

```bash
# Size one position: capital INR 1,00,000, entry 500, stop 480
python -m src.risk --size --capital 100000 --entry 500 --stop 480

# Audit a whole journal against the rules
python -m src.risk data/sample_paper_trades.csv --capital 100000
python -m src.risk data/sample_paper_trades.csv --capital 100000 --json
```

## Position sizing, in plain English

Two limits decide the quantity, and the smaller one wins:

1. **Risk budget.** If you allow yourself to lose at most 1% of
   INR 1,00,000 capital on one trade, the budget is INR 1,000. Entry
   500 with stop 480 risks INR 20 per share, so 1,000 / 20 = **50
   shares** by risk.
2. **Position cap.** One position may not exceed 25% of capital
   (INR 25,000), so 25,000 / 500 = **50 shares** by cap.

Suggested quantity: 50 shares, position INR 25,000, planned risk
INR 1,000 if the stop is hit at 480. The cap matters when the stop is
very tight: entry 500 / stop 498 risks only INR 2 per share, so the
risk budget alone would allow 500 shares (INR 2,50,000 of stock on
INR 1,00,000 capital). The cap holds it to 50. A tight stop must not
become an excuse for a huge position.

Quantity is always rounded **down** to whole shares (or whole lots with
`lot_size`), so the suggested size never exceeds either limit; the
leftover budget is reported as `unused_risk_budget_inr`. If even one
share breaks the budget, the suggested quantity is honestly zero.

## Rules checked per trade

Defaults are widely used rules of thumb chosen a priori — not fitted to
any backtest, not personalised advice, all configurable in `RiskConfig`:

| Rule | Default | Severity |
|---|---|---|
| Planned risk vs capital | ≤ 1% per trade | fail |
| Position value vs capital | ≤ 25% | fail |
| Quantity vs suggested size | ≤ suggested | warn |
| Reward:risk | ≥ 1.5 (fail below 1.0) | warn/fail |
| Stop distance | 0.5%–6% of entry | warn |
| Stop widened after entry (rupee risk rose) | never | fail |
| Stop moved closer (risk fell) | noted only | info |

A moved stop is judged by what it did to rupee risk, not by the mere
fact of moving: widening after entry breaks the original plan;
tightening (trailing) reduces risk and is only noted.

## Portfolio rules (open trades)

Five "small" trades can add up to one big bet, so `check_journal` also
checks: total open risk ≤ 6% of capital (if every open stop is hit,
that is the planned loss), single-symbol open exposure ≤ 30%, and risk
entered on a single date ≤ 3%. Open-risk/exposure count open trades
only; daily risk counts every trade by entry date, because it audits
how much risk was taken on that day.

## Sample result (invented data, illustrative capital)

The 12 labelled sample trades against a hypothetical INR 1,00,000:
9 pass, 3 fail — S003 (30.4% position) and S004 (25.3%) break the 25%
position cap even though their rupee risk is inside 1%, and S007
widened its stop after entry (planned risk INR 280 → 360). Total open
risk on the 2 open sample trades is INR 545 (0.55% of capital). These
numbers describe invented sample rows; they prove nothing about any
strategy.

## Honest limitations

- **A stop-loss does not guarantee the exit price.** Prices can gap
  through a stop and illiquid stocks may not fill there, so real
  losses can exceed planned risk. This checker measures the plan.
- Risk is **gross of costs**; brokerage/slippage belong to Day 8's
  backtest engine.
- Capital is a number the trader states. The checker cannot know the
  real account size, other holdings outside the journal, or whether
  correlated positions (e.g. five bank stocks) are effectively one
  bet — symbol concentration is checked, sector correlation is not.
- The default percentages are conventions, not evidence. Changing them
  after seeing results to make trades pass would be fooling yourself,
  which is the exact habit this project exists to catch.
