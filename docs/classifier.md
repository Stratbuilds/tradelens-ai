# Setup classifier (Day 6)

`src/classifier.py` labels each journal trade with the setup its evidence
actually describes, checks that against the setup the trader stated, and
attaches plain-English risk flags. Output is one fixed structured shape
(`Classification`, schema version 1.0) so the dashboard (Day 13) and coach
report (Day 12) can consume it without parsing prose.

```bash
python -m src.classifier data/sample_paper_trades.csv
python -m src.classifier data/sample_paper_trades.csv --json
python -m src.classifier my_journal.csv --features features.json
```

`--features` is optional JSON of pre-entry features by trade_id, e.g.
`{"T1": {"rsi14": 62.0, "relative_volume": 1.8, "nifty_trend":
"uptrend", "vix_band": "normal"}}`. In code, features can also be built
from a Day 5 `IndicatorRow` (`SetupFeatures.from_indicator_row`) or a
Day 4 `ContextTag` (`SetupFeatures.from_context_tag`). Feature values
must be known **before entry** (prior close); the classifier cannot
verify timing, so callers must honour the no-lookahead rule.

## How v0 decides

Deterministic rule-based scoring — same input, same output, every time:

1. **Reason phrases.** Setup-specific phrases in the trader's own reason
   score 2, weaker supporting words score 1. Each phrase counts once;
   repeating "breakout breakout breakout" is not more evidence.
2. **Numeric features** (when supplied): RSI stretched against the trade
   direction points to mean reversion, RSI agreeing with direction
   points to momentum, EMA fast/slow alignment points to momentum, prior
   close within 1% of EMA fast inside an aligned trend points to
   pullback, relative volume ≥ 1.5x points to breakout.
3. **Highest score wins.** No evidence, or a tie for first, gives
   `classified_setup = "unknown"` with
   `agreement = "insufficient_evidence"` — it refuses to guess rather
   than forcing the stated label. `evidence_strength`
   (none/weak/moderate/strong) counts agreeing signal weight; it is
   **not** a probability.

Every label ships its evidence list (the exact phrases/numbers and their
weights), so any disagreement with the stated setup can be audited line
by line.

## Risk flags

Fixed thresholds, chosen a priori (not fitted to outcomes): reward:risk
below 1.5; stop wider than 6% of entry or 2.5x ATR%; stop tighter than
0.5% or 0.5x ATR% (inside daily noise); stop moved after entry; entry
against the Nifty trend; India VIX elevated/stressed; long with RSI ≥ 70
or short with RSI ≤ 30; breakout claimed on relative volume below 1.0x;
reason under 6 words; stated-vs-classified mismatch; tied evidence; no
features supplied. Position sizing against capital is Day 7's job — the
classifier does not know the account size and does not pretend to.

## LLM-ready, not LLM-run

`SetupClassifier` is the interface; `RuleBasedClassifier` is the v0
implementation. `build_llm_prompt()` produces a JSON-only prompt bound
to `OUTPUT_SCHEMA`, and `parse_llm_output()` strictly validates a reply:
malformed JSON, prose around the JSON, invented setup types, invented
risk-flag codes, or a reply for the wrong trade are all rejected. No LLM
is called by this code and no API key is needed. If an LLM classifier is
added later, its output still has to pass the same schema — and its
labels would still need independent ground truth before any accuracy
claim.

## Honest limitations

- **No accuracy figure is claimed.** There is no labelled ground-truth
  dataset here. On the 12 invented sample trades, 11 classified setups
  match the stated setup and 1 (S011, "pullback near prior breakout
  level") honestly ties and stays `unknown`. That agreement proves only
  that the plumbing works: the sample reasons were written alongside the
  stated setups, so matching them is expected, not evidence of skill.
- Keyword scoring can be fooled by wording ("not a breakout" still
  contains "breakout") and cannot read charts or news. It audits the
  journal's own words and numbers; it does not judge the market.
- A setup label says nothing about whether a trade will work. This is
  paper-trading journal software, not investment advice.
