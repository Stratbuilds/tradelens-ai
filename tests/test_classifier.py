"""Day 6 tests: setup classifier (rule-based v0 + LLM-ready interface)."""

import json
import unittest
from datetime import date

from src.classifier import (
    OUTPUT_SCHEMA, ClassifierError, RuleBasedClassifier, SetupFeatures,
    build_llm_prompt, classify_journal, classify_trade, parse_llm_output,
    summarise,
)
from src.journal import Journal, Trade


def make_trade(**overrides):
    base = dict(
        trade_id="T1", symbol="RELIANCE", direction="LONG",
        entry_date=date(2026, 11, 2), entry_price=100.0, quantity=10,
        stop_loss=95.0, target=115.0, setup_type="breakout",
        reason="Price closed above resistance with strong volume today",
        is_sample=True)
    base.update(overrides)
    return Trade(**base)


def flag_codes(result):
    return [f.code for f in result.risk_flags]


class TestPhraseClassification(unittest.TestCase):
    def test_breakout_reason_matches_stated(self):
        result = classify_trade(make_trade())
        self.assertEqual(result.classified_setup, "breakout")
        self.assertEqual(result.agreement, "matches_stated")
        self.assertTrue(result.evidence)
        self.assertTrue(all(e.detail for e in result.evidence))

    def test_mismatch_is_flagged_not_hidden(self):
        # Stated breakout, but the trader's own words say oversold bounce.
        result = classify_trade(make_trade(
            reason="Oversold bounce attempt, extended far below average"))
        self.assertEqual(result.classified_setup, "mean_reversion")
        self.assertEqual(result.agreement, "differs_from_stated")
        self.assertIn("setup_mismatch", flag_codes(result))

    def test_no_evidence_is_unknown_not_a_guess(self):
        result = classify_trade(make_trade(
            setup_type="other", reason="Felt like buying this stock today"))
        self.assertEqual(result.classified_setup, "unknown")
        self.assertEqual(result.agreement, "insufficient_evidence")
        self.assertEqual(result.evidence_strength, "none")

    def test_tied_evidence_is_unknown_with_ambiguous_flag(self):
        result = classify_trade(make_trade(
            setup_type="pullback",
            reason="Orderly pullback near prior breakout level today"))
        self.assertEqual(result.classified_setup, "unknown")
        self.assertIn("ambiguous_evidence", flag_codes(result))

    def test_deterministic_same_input_same_output(self):
        trade = make_trade()
        self.assertEqual(classify_trade(trade).to_dict(),
                         classify_trade(trade).to_dict())

    def test_repeated_phrase_counts_once(self):
        once = classify_trade(make_trade(
            reason="Breakout above resistance with strong volume today"))
        thrice = classify_trade(make_trade(
            reason="Breakout breakout breakout above resistance today"))
        self.assertEqual(once.scores["breakout"],
                         thrice.scores["breakout"])


class TestFeatureEvidenceAndFlags(unittest.TestCase):
    def test_features_missing_flag_without_features(self):
        self.assertIn("features_missing",
                      flag_codes(classify_trade(make_trade())))

    def test_no_features_missing_flag_with_features(self):
        result = classify_trade(make_trade(),
                                SetupFeatures(rsi14=60.0))
        self.assertNotIn("features_missing", flag_codes(result))

    def test_overbought_long_flag_and_mean_reversion_evidence(self):
        result = classify_trade(make_trade(), SetupFeatures(rsi14=78.0))
        self.assertIn("overbought_entry", flag_codes(result))
        self.assertGreater(result.scores["mean_reversion"], 0)

    def test_oversold_short_flag(self):
        result = classify_trade(make_trade(
            direction="SHORT", stop_loss=105.0, target=85.0,
            setup_type="momentum",
            reason="Momentum continuation with weak bounce attempts"),
            SetupFeatures(rsi14=22.0))
        self.assertIn("oversold_entry", flag_codes(result))

    def test_counter_trend_and_vix_flags(self):
        result = classify_trade(make_trade(), SetupFeatures(
            nifty_trend="downtrend", vix_band="stressed"))
        self.assertIn("counter_trend", flag_codes(result))
        self.assertIn("high_volatility_context", flag_codes(result))

    def test_weak_volume_breakout_flag(self):
        result = classify_trade(make_trade(),
                                SetupFeatures(relative_volume=0.6))
        self.assertIn("weak_volume_breakout", flag_codes(result))

    def test_strong_volume_supports_breakout(self):
        result = classify_trade(make_trade(),
                                SetupFeatures(relative_volume=2.1))
        self.assertNotIn("weak_volume_breakout", flag_codes(result))
        self.assertTrue(any(e.signal == "relative_volume"
                            for e in result.evidence))

    def test_invalid_features_rejected(self):
        with self.assertRaises(ClassifierError):
            classify_trade(make_trade(), SetupFeatures(rsi14=140.0))
        with self.assertRaises(ClassifierError):
            classify_trade(make_trade(),
                           SetupFeatures(nifty_trend="moon"))


class TestPlanRiskFlags(unittest.TestCase):
    def test_poor_reward_risk(self):
        # Risk 5/share, reward 5/share -> RR 1.0, below the 1.5 floor.
        result = classify_trade(make_trade(target=105.0))
        self.assertIn("poor_reward_risk", flag_codes(result))

    def test_wide_stop_by_percent_and_atr(self):
        result = classify_trade(make_trade(stop_loss=90.0, target=130.0),
                                SetupFeatures(atr_pct=1.0))
        self.assertIn("wide_stop", flag_codes(result))

    def test_tight_stop_inside_atr_noise(self):
        result = classify_trade(make_trade(stop_loss=99.5, target=115.0),
                                SetupFeatures(atr_pct=2.0))
        self.assertIn("tight_stop", flag_codes(result))

    def test_stop_moved_flag(self):
        result = classify_trade(make_trade(
            stop_loss=92.0, original_stop_loss=95.0, stop_moved=True))
        self.assertIn("stop_moved", flag_codes(result))

    def test_reason_too_vague_flag(self):
        result = classify_trade(make_trade(reason="Breakout looks good now"))
        self.assertIn("reason_too_vague", flag_codes(result))


class TestLlmReadyInterface(unittest.TestCase):
    def test_prompt_contains_schema_and_no_prediction_rule(self):
        prompt = build_llm_prompt(make_trade(), SetupFeatures(rsi14=60.0))
        self.assertIn("output_schema", prompt)
        self.assertIn("do not predict", prompt)
        self.assertIn("unknown", prompt)

    def test_parse_valid_llm_output(self):
        payload = classify_trade(make_trade()).to_dict()
        parsed = parse_llm_output(json.dumps(payload),
                                  expected_trade_id="T1")
        self.assertEqual(parsed.classified_setup, "breakout")
        self.assertEqual(parsed.classifier, "llm_unverified")

    def test_parse_rejects_prose_and_bad_json(self):
        with self.assertRaises(ClassifierError):
            parse_llm_output("Sure! Here is the label: breakout")
        with self.assertRaises(ClassifierError):
            parse_llm_output('{"trade_id": "T1"}')

    def test_parse_rejects_invented_setup_and_flag(self):
        payload = classify_trade(make_trade()).to_dict()
        payload["classified_setup"] = "sure_thing"
        with self.assertRaises(ClassifierError):
            parse_llm_output(json.dumps(payload))
        payload = classify_trade(make_trade()).to_dict()
        payload["risk_flags"] = [{"code": "moon_soon", "severity": "low",
                                  "detail": "trust me"}]
        with self.assertRaises(ClassifierError):
            parse_llm_output(json.dumps(payload))

    def test_parse_rejects_wrong_trade(self):
        payload = classify_trade(make_trade()).to_dict()
        with self.assertRaises(ClassifierError):
            parse_llm_output(json.dumps(payload), expected_trade_id="OTHER")

    def test_schema_enums_match_code(self):
        props = OUTPUT_SCHEMA["properties"]
        self.assertIn("breakout", props["classified_setup"]["enum"])
        self.assertIn("setup_mismatch",
                      props["risk_flags"]["items"]["properties"]
                      ["code"]["enum"])


class TestSampleJournal(unittest.TestCase):
    def test_sample_journal_classifies_without_accuracy_claim(self):
        journal = Journal.from_csv("data/sample_paper_trades.csv")
        results = classify_journal(journal)
        self.assertEqual(len(results), 12)
        summary = summarise(results)
        # Sample reasons were written alongside the stated setup, so
        # agreement here only proves the plumbing works. It is NOT an
        # accuracy measurement and the summary must say so.
        self.assertIn("No accuracy is claimed", summary["note"])
        # S011 ("pullback near prior breakout level") genuinely ties and
        # must stay unknown rather than being forced to the stated label.
        s011 = [r for r in results if r.trade_id == "S011"][0]
        self.assertEqual(s011.classified_setup, "unknown")
        # S007 moved its stop; that flag must survive classification.
        s007 = [r for r in results if r.trade_id == "S007"][0]
        self.assertIn("stop_moved", flag_codes(s007))

    def test_rule_based_classifier_meets_interface(self):
        classifier = RuleBasedClassifier()
        result = classifier.classify(make_trade())
        self.assertEqual(result.classifier, "rule_based_v0")
        self.assertIn("no accuracy claimed", result.disclaimer)


if __name__ == "__main__":
    unittest.main()
