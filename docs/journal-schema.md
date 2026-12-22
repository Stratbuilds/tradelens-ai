# Trade journal schema (Day 2)

One row = one paper trade. The journal is the project's source of truth:
every later module (classifier, risk checker, analytics, coach report)
reads these fields, so they are validated strictly on load.

## Fields

| Field | Required | Meaning |
|---|---|---|
| `trade_id` | yes | Unique ID within the journal (duplicates rejected) |
| `symbol` | yes | Ticker, e.g. `RELIANCE` (stored uppercase) |
| `exchange` | no (default `NSE`) | `NSE` or `BSE` |
| `direction` | yes | `LONG` or `SHORT` |
| `entry_date` | yes | ISO date `YYYY-MM-DD` |
| `entry_price` | yes | Paper entry price in INR, > 0 |
| `quantity` | yes | Positive whole number of shares |
| `stop_loss` | yes | Planned exit if wrong; must be below entry for LONG, above for SHORT |
| `target` | yes | Planned exit if right; opposite side of entry from the stop |
| `setup_type` | yes | `breakout`, `pullback`, `momentum`, `mean_reversion`, `news_based`, `other`, `unknown` |
| `reason` | yes | Why this trade, in plain words (minimum 4 words — no reason, no trade) |
| `exit_date` / `exit_price` | together | Both or neither; exit cannot predate entry |
| `exit_reason` | no | `target`, `stop_loss`, `manual`, `time_exit`, `other` |
| `original_stop_loss` | no | Stop as first planned (defaults to `stop_loss`) |
| `stop_moved` | no | True if the stop was changed after entry; then `original_stop_loss` must differ, so widening a stop stays visible |
| `notes`, `tags` | no | Free text; tags separated by `;` in CSV |
| `is_sample` | no | True for invented/demo rows — sample data must never mix silently into a real record |

## Derived values (computed, never typed in)

- `planned_risk_inr` = |entry − stop| × quantity
- `planned_reward_inr` = |target − entry| × quantity
- `reward_risk_ratio` = planned reward ÷ planned risk
- `gross_pnl_inr` = signed price move × quantity (closed trades only,
  **gross of brokerage/slippage** — costs enter in the Day 8 backtester)
- `r_multiple` = gross P&L ÷ planned risk (1R = the amount risked)
- `holding_days`, `status` (`open` / `closed`)

## Usage

```bash
python -m src.journal data/sample_paper_trades.csv   # validate + summarise
python -m unittest discover -s tests                 # run tests
```

Invalid rows are reported with their CSV line number and every problem
found, so a journal can be fixed in one pass.

## Honest limitations

- Paper trading only; gross P&L here ignores brokerage, taxes and
  slippage, so it overstates what a real account would have kept.
- A journal records what the trader wrote down. If entries are added
  after the fact or losers are omitted, no validation can detect it —
  that discipline problem is exactly what the coach report (Day 12)
  is designed to surface, not solve by magic.
