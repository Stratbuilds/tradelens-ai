"""Setup classifier for TradeLens AI (Day 6): structured output, rule-based v0.

What this does
--------------
For each journal trade it answers two questions, in a fixed machine-readable
shape:

1. What setup does the evidence actually describe — breakout, pullback,
   momentum, mean reversion, or news-based — and does that match the setup
   the trader *stated* in the journal?
2. Which plain risk flags does the plan carry (poor reward:risk, stop too
   wide/tight for the stock's volatility, entry against the market trend,
   overbought long, stop moved after entry, ...)?

The point is honesty, not prediction. A trader who writes "breakout" but
whose own reason says "oversold bounce near support" is fooling himself;
this module makes that mismatch visible and traceable to the exact words
and numbers that caused it.

What this is NOT
----------------
- v0 is a deterministic rule-based classifier: keyword/phrase scoring over
  the trader's stated reason plus fixed numeric thresholds over optional
  indicator/context features. Same input, same output, every time. It is
  not a trained model and this project claims **no accuracy figure** for
  it — there is no labelled ground-truth dataset here to measure one
  against, and inventing a number would break the project's integrity
  rules. ``evidence_strength`` counts agreeing signals; it is explicitly
  not a probability.
- It never says buy or sell, and a setup label says nothing about whether
  the trade will work.

LLM-ready interface
-------------------
``SetupClassifier`` is the interface any classifier must implement.
``RuleBasedClassifier`` is the v0 implementation. For a future LLM
implementation this module already provides the two halves that keep an
LLM honest: ``build_llm_prompt()`` (asks for JSON only, against
``OUTPUT_SCHEMA``) and ``parse_llm_output()`` (strictly validates the
reply — unknown setup types, unknown risk-flag codes, or malformed JSON
are rejected, never silently trusted). No LLM is called by this code and
no API key is needed.

Features are optional. With no indicator/context features the classifier
works from the reason text and the trade plan alone and says so via the
``features_missing`` flag, instead of pretending it saw market data.
Feature values must be known *before entry* (prior close), matching the
no-lookahead rule of Days 4-5; this module cannot verify that timing, so
callers must honour it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Protocol, Sequence

from src.journal import SETUP_TYPES, Journal, Trade

SCHEMA_VERSION = "1.0"
CLASSIFIER_NAME = "rule_based_v0"

# Setups the classifier can actually argue for. "other"/"unknown" from the
# journal vocabulary are outcomes (no/ambiguous evidence), not evidence.
CLASSIFIABLE_SETUPS = (
    "breakout",
    "pullback",
    "momentum",
    "mean_reversion",
    "news_based",
)

SEVERITIES = ("low", "medium", "high")

# Every risk-flag code the schema allows. parse_llm_output() rejects any
# code outside this set so a future LLM cannot invent new flag types.
RISK_FLAG_CODES = (
    "poor_reward_risk",
    "wide_stop",
    "tight_stop",
    "stop_moved",
    "counter_trend",
    "high_volatility_context",
    "overbought_entry",
    "oversold_entry",
    "weak_volume_breakout",
    "reason_too_vague",
    "setup_mismatch",
    "ambiguous_evidence",
    "features_missing",
)

# Fixed a-priori thresholds (chosen before seeing outcomes, like Day 4).
# They are judgement calls, documented in docs/classifier.md — not fitted
# to any backtest, and changing them after seeing results would be
# overfitting the honesty checker itself.
MIN_REWARD_RISK = 1.5        # below this, one loss wipes out >1 win
WIDE_STOP_PCT = 6.0          # stop distance >6% of entry price
WIDE_STOP_ATR_MULTIPLE = 2.5  # ...or >2.5x the stock's daily ATR%
TIGHT_STOP_PCT = 0.5         # stop distance <0.5% of entry price
TIGHT_STOP_ATR_MULTIPLE = 0.5  # ...or <0.5x daily ATR% (inside daily noise)
RSI_OVERBOUGHT = 70.0
RSI_OVERSOLD = 30.0
BREAKOUT_MIN_RELATIVE_VOLUME = 1.0  # breakout on below-average volume
MIN_REASON_WORDS_FOR_DETAIL = 6     # journal requires 4; <6 = too thin

# Phrase scoring over the trader's reason. Strong, setup-specific phrases
# score 2; weaker supporting words score 1. Matching is on word boundaries
# so "breakout" does not also fire inside other words, and each phrase
# counts once no matter how often it is repeated (repetition is not
# evidence).
_PHRASES: dict[str, tuple[tuple[str, int], ...]] = {
    "breakout": (
        ("breakout", 2), ("broke out", 2), ("above resistance", 2),
        ("resistance", 1), ("swing high", 2), ("previous high", 1),
        ("new high", 2), ("range expansion", 2), ("base breakout", 2),
    ),
    "pullback": (
        ("pullback", 2), ("pulled back", 2), ("retracement", 2),
        ("dip", 1), ("support", 1), ("near the average", 1),
        ("toward support", 2), ("near support", 2),
    ),
    "momentum": (
        ("momentum", 2), ("higher highs", 2), ("relative strength", 2),
        ("continuation", 2), ("sector strength", 1), ("strong trend", 1),
        ("uptrend", 1), ("downtrend", 1), ("trend", 1),
        ("weak bounce", 1), ("falling average", 1),
    ),
    "mean_reversion": (
        ("mean reversion", 2), ("oversold", 2), ("overbought", 2),
        ("extended", 2), ("far above average", 2),
        ("far below average", 2), ("momentum faded", 2),
        ("reversion", 2), ("stretched", 1),
    ),
    "news_based": (
        ("news", 2), ("earnings", 2), ("results", 1),
        ("announcement", 2), ("guidance", 2), ("order win", 2),
        ("upgrade", 1), ("downgrade", 1), ("event", 1),
    ),
}


class ClassifierError(ValueError):
    """Raised when classifier input/output cannot be trusted as-is."""


@dataclass(frozen=True)
class SetupFeatures:
    """Optional pre-entry market features for one trade.

    All fields optional; ``None`` means "not supplied", never zero.
    Values must be known before entry (prior close) — see module docstring.
    """

    rsi14: Optional[float] = None
    ema_fast: Optional[float] = None
    ema_slow: Optional[float] = None
    close: Optional[float] = None  # prior close, for EMA comparisons
    atr_pct: Optional[float] = None
    relative_volume: Optional[float] = None
    nifty_trend: Optional[str] = None  # uptrend/downtrend/sideways/...
    vix_band: Optional[str] = None     # calm/normal/elevated/stressed

    def validate(self) -> None:
        if self.rsi14 is not None and not 0.0 <= self.rsi14 <= 100.0:
            raise ClassifierError(f"rsi14 must be within 0-100, got {self.rsi14}")
        for name in ("ema_fast", "ema_slow", "close", "atr_pct",
                     "relative_volume"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ClassifierError(f"{name} must not be negative, got {value}")
        if self.nifty_trend is not None and self.nifty_trend not in (
                "uptrend", "downtrend", "sideways",
                "insufficient_history", "unknown"):
            raise ClassifierError(f"unknown nifty_trend {self.nifty_trend!r}")
        if self.vix_band is not None and self.vix_band not in (
                "calm", "normal", "elevated", "stressed"):
            raise ClassifierError(f"unknown vix_band {self.vix_band!r}")

    @property
    def is_empty(self) -> bool:
        return all(getattr(self, name) is None for name in (
            "rsi14", "ema_fast", "ema_slow", "close", "atr_pct",
            "relative_volume", "nifty_trend", "vix_band"))

    @classmethod
    def from_indicator_row(cls, row, **context) -> "SetupFeatures":
        """Build from a Day 5 ``IndicatorRow`` (duck-typed) + context kwargs.

        The row must be the last one *before* the entry date; picking the
        right row is the caller's no-lookahead responsibility.
        """
        return cls(
            rsi14=row.rsi, ema_fast=row.ema_fast, ema_slow=row.ema_slow,
            close=row.close, atr_pct=row.atr_pct,
            relative_volume=row.relative_volume, **context)

    @classmethod
    def from_context_tag(cls, tag, **indicators) -> "SetupFeatures":
        """Build from a Day 4 ``ContextTag`` (duck-typed) + indicator kwargs."""
        return cls(nifty_trend=tag.trend, vix_band=tag.vix_band, **indicators)


@dataclass(frozen=True)
class Evidence:
    """One traceable reason behind a classification."""

    signal: str        # e.g. "reason_phrase", "rsi14", "relative_volume"
    detail: str        # plain-English, shows the actual value/words
    points_to: str     # setup this evidence supports
    weight: int


@dataclass(frozen=True)
class RiskFlag:
    code: str          # one of RISK_FLAG_CODES
    severity: str      # low / medium / high
    detail: str        # plain-English, shows the actual numbers


@dataclass(frozen=True)
class Classification:
    """Structured classifier output — the schema every classifier returns."""

    trade_id: str
    stated_setup: str
    classified_setup: str   # one of SETUP_TYPES
    agreement: str          # matches_stated / differs_from_stated /
                            # insufficient_evidence
    evidence_strength: str  # strong / moderate / weak / none (signal
                            # count, NOT a probability or accuracy)
    scores: dict            # setup -> total evidence weight
    evidence: tuple = ()
    risk_flags: tuple = ()
    classifier: str = CLASSIFIER_NAME
    schema_version: str = SCHEMA_VERSION
    disclaimer: str = (
        "Rule-based label from the stated reason and supplied features; "
        "not a prediction, not investment advice, no accuracy claimed.")

    def to_dict(self) -> dict:
        return asdict(self)


# JSON-schema-style description of Classification, shared by the LLM prompt
# and the output validator so the two can never drift apart.
OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["trade_id", "stated_setup", "classified_setup",
                 "agreement", "evidence_strength", "scores", "evidence",
                 "risk_flags"],
    "properties": {
        "trade_id": {"type": "string"},
        "stated_setup": {"type": "string", "enum": list(SETUP_TYPES)},
        "classified_setup": {"type": "string", "enum": list(SETUP_TYPES)},
        "agreement": {"type": "string", "enum": [
            "matches_stated", "differs_from_stated",
            "insufficient_evidence"]},
        "evidence_strength": {"type": "string", "enum": [
            "strong", "moderate", "weak", "none"]},
        "scores": {"type": "object",
                   "description": "setup type -> evidence weight (number)"},
        "evidence": {"type": "array", "items": {
            "type": "object",
            "required": ["signal", "detail", "points_to", "weight"],
            "properties": {
                "signal": {"type": "string"},
                "detail": {"type": "string"},
                "points_to": {"type": "string",
                              "enum": list(CLASSIFIABLE_SETUPS)},
                "weight": {"type": "number"}}}},
        "risk_flags": {"type": "array", "items": {
            "type": "object",
            "required": ["code", "severity", "detail"],
            "properties": {
                "code": {"type": "string", "enum": list(RISK_FLAG_CODES)},
                "severity": {"type": "string", "enum": list(SEVERITIES)},
                "detail": {"type": "string"}}}},
    },
}


class SetupClassifier(Protocol):
    """Interface every setup classifier (rule-based now, LLM later) meets."""

    def classify(self, trade: Trade,
                  features: Optional[SetupFeatures] = None) -> Classification:
        ...


def _phrase_evidence(reason: str) -> list[Evidence]:
    text = " " + re.sub(r"[^a-z0-9 ]", " ", reason.lower()) + " "
    text = re.sub(r"\s+", " ", text)
    evidence: list[Evidence] = []
    for setup, phrases in _PHRASES.items():
        for phrase, weight in phrases:
            if f" {phrase} " in text or f" {phrase}s " in text:
                evidence.append(Evidence(
                    signal="reason_phrase",
                    detail=f"reason says {phrase!r}",
                    points_to=setup, weight=weight))
    return evidence


def _feature_evidence(trade: Trade, f: SetupFeatures) -> list[Evidence]:
    """Numeric evidence. Direction-aware: the same RSI means opposite
    things for a long and a short."""
    ev: list[Evidence] = []
    long = trade.direction == "LONG"

    if f.rsi14 is not None:
        if long and f.rsi14 >= RSI_OVERBOUGHT or \
                not long and f.rsi14 <= RSI_OVERSOLD:
            ev.append(Evidence(
                "rsi14",
                f"RSI14 {f.rsi14:.1f} is stretched against a "
                f"{trade.direction} entry (mean-reversion territory)",
                "mean_reversion", 1))
        elif 55.0 <= f.rsi14 <= RSI_OVERBOUGHT and long or \
                RSI_OVERSOLD <= f.rsi14 <= 45.0 and not long:
            ev.append(Evidence(
                "rsi14",
                f"RSI14 {f.rsi14:.1f} agrees with {trade.direction} "
                "momentum without being stretched",
                "momentum", 1))

    if f.ema_fast is not None and f.ema_slow is not None:
        aligned = f.ema_fast > f.ema_slow if long else f.ema_fast < f.ema_slow
        if aligned:
            ev.append(Evidence(
                "ema_alignment",
                f"EMA fast {f.ema_fast:.2f} vs slow {f.ema_slow:.2f} "
                f"aligns with {trade.direction}",
                "momentum", 1))
        if f.close is not None:
            near_fast = abs(f.close - f.ema_fast) / f.ema_fast <= 0.01 \
                if f.ema_fast else False
            if aligned and near_fast:
                ev.append(Evidence(
                    "price_near_ema",
                    f"prior close {f.close:.2f} is within 1% of EMA fast "
                    f"{f.ema_fast:.2f} inside an aligned trend "
                    "(pullback zone)",
                    "pullback", 1))

    if f.relative_volume is not None and \
            f.relative_volume >= 1.5:
        ev.append(Evidence(
            "relative_volume",
            f"relative volume {f.relative_volume:.2f}x the prior 20-day "
            "average supports a breakout/expansion reading",
            "breakout", 1))
    return ev


def _risk_flags(trade: Trade, f: SetupFeatures,
                classified: str, agreement: str,
                contenders: Sequence[str]) -> list[RiskFlag]:
    flags: list[RiskFlag] = []
    stop_pct = trade.risk_per_share / trade.entry_price * 100.0
    rr = trade.reward_risk_ratio

    if rr is not None and rr < MIN_REWARD_RISK:
        flags.append(RiskFlag(
            "poor_reward_risk", "high" if rr < 1.0 else "medium",
            f"reward:risk is {rr:.2f} (target INR "
            f"{trade.planned_reward_inr:,.2f} vs risk INR "
            f"{trade.planned_risk_inr:,.2f}); below the {MIN_REWARD_RISK} "
            "floor, so wins must be much more frequent than losses"))
    wide = stop_pct > WIDE_STOP_PCT or (
        f.atr_pct and stop_pct > WIDE_STOP_ATR_MULTIPLE * f.atr_pct)
    if wide:
        flags.append(RiskFlag(
            "wide_stop", "medium",
            f"stop is {stop_pct:.2f}% from entry"
            + (f" ({stop_pct / f.atr_pct:.1f}x ATR% {f.atr_pct:.2f})"
               if f.atr_pct else "")
            + "; a wide stop means a large loss when it is hit"))
    tight = stop_pct < TIGHT_STOP_PCT or (
        f.atr_pct and stop_pct < TIGHT_STOP_ATR_MULTIPLE * f.atr_pct)
    if tight and not wide:
        flags.append(RiskFlag(
            "tight_stop", "medium",
            f"stop is only {stop_pct:.2f}% from entry"
            + (f" ({stop_pct / f.atr_pct:.1f}x ATR% {f.atr_pct:.2f})"
               if f.atr_pct else "")
            + "; inside normal daily noise, likely to be hit by chance"))
    if trade.stop_moved:
        flags.append(RiskFlag(
            "stop_moved", "high",
            f"stop was moved after entry (original "
            f"{trade.original_stop_loss}, now {trade.stop_loss}); "
            "the original risk plan was not honoured"))
    if f.nifty_trend in ("uptrend", "downtrend"):
        against = (trade.direction == "LONG") != (f.nifty_trend == "uptrend")
        if against:
            flags.append(RiskFlag(
                "counter_trend", "medium",
                f"{trade.direction} entry while Nifty trend is "
                f"{f.nifty_trend}; trading against the market trend"))
    if f.vix_band in ("elevated", "stressed"):
        flags.append(RiskFlag(
            "high_volatility_context",
            "high" if f.vix_band == "stressed" else "medium",
            f"India VIX band is {f.vix_band}; wider daily swings make "
            "stops and sizing less reliable"))
    if f.rsi14 is not None:
        if trade.direction == "LONG" and f.rsi14 >= RSI_OVERBOUGHT:
            flags.append(RiskFlag(
                "overbought_entry", "medium",
                f"long entry with RSI14 {f.rsi14:.1f} (>= {RSI_OVERBOUGHT:.0f}); "
                "buying after a stretched move"))
        if trade.direction == "SHORT" and f.rsi14 <= RSI_OVERSOLD:
            flags.append(RiskFlag(
                "oversold_entry", "medium",
                f"short entry with RSI14 {f.rsi14:.1f} (<= {RSI_OVERSOLD:.0f}); "
                "selling after a stretched move"))
    if (classified == "breakout" or trade.setup_type == "breakout") and \
            f.relative_volume is not None and \
            f.relative_volume < BREAKOUT_MIN_RELATIVE_VOLUME:
        flags.append(RiskFlag(
            "weak_volume_breakout", "medium",
            f"breakout claim but relative volume is "
            f"{f.relative_volume:.2f}x (< {BREAKOUT_MIN_RELATIVE_VOLUME}x "
            "the prior 20-day average); breakouts on thin volume fail "
            "more often — stated as a flag, not a prediction"))
    if len(trade.reason.split()) < MIN_REASON_WORDS_FOR_DETAIL:
        flags.append(RiskFlag(
            "reason_too_vague", "low",
            f"reason is {len(trade.reason.split())} words; too thin to "
            "audit later what the plan actually was"))
    if agreement == "differs_from_stated":
        flags.append(RiskFlag(
            "setup_mismatch", "medium",
            f"stated setup {trade.setup_type!r} but the evidence reads "
            f"as {classified!r}; check which one the plan really was"))
    if contenders:
        flags.append(RiskFlag(
            "ambiguous_evidence", "low",
            "evidence ties between " + " and ".join(contenders)
            + "; labelled unknown rather than guessing"))
    if f.is_empty:
        flags.append(RiskFlag(
            "features_missing", "low",
            "no indicator/market-context features supplied; classified "
            "from the stated reason and trade plan only"))
    return flags


class RuleBasedClassifier:
    """Deterministic v0: phrase scoring + fixed numeric thresholds."""

    name = CLASSIFIER_NAME

    def classify(self, trade: Trade,
                  features: Optional[SetupFeatures] = None) -> Classification:
        trade.raise_if_invalid()
        f = features or SetupFeatures()
        f.validate()

        evidence = _phrase_evidence(trade.reason) + \
            _feature_evidence(trade, f)
        scores = {setup: 0 for setup in CLASSIFIABLE_SETUPS}
        for item in evidence:
            scores[item.points_to] += item.weight

        best = max(scores.values())
        leaders = [s for s, v in scores.items() if v == best and best > 0]
        contenders: tuple = ()
        if best == 0:
            classified, agreement = "unknown", "insufficient_evidence"
        elif len(leaders) > 1:
            classified, agreement = "unknown", "insufficient_evidence"
            contenders = tuple(sorted(leaders))
        else:
            classified = leaders[0]
            agreement = ("matches_stated" if classified == trade.setup_type
                         else "differs_from_stated")

        strength = ("none" if best == 0 else
                    "weak" if best <= 2 else
                    "moderate" if best <= 4 else "strong")
        flags = _risk_flags(trade, f, classified, agreement, contenders)
        return Classification(
            trade_id=trade.trade_id, stated_setup=trade.setup_type,
            classified_setup=classified, agreement=agreement,
            evidence_strength=strength, scores=scores,
            evidence=tuple(evidence), risk_flags=tuple(flags))


def classify_trade(trade: Trade,
                   features: Optional[SetupFeatures] = None) -> Classification:
    """Convenience wrapper using the default rule-based v0 classifier."""
    return RuleBasedClassifier().classify(trade, features)


def classify_journal(
        journal: Journal,
        features_by_trade: Optional[dict] = None) -> list[Classification]:
    features_by_trade = features_by_trade or {}
    classifier = RuleBasedClassifier()
    return [classifier.classify(trade, features_by_trade.get(trade.trade_id))
            for trade in journal]


# --- LLM-ready interface (no LLM is called here) --------------------------

def build_llm_prompt(trade: Trade,
                     features: Optional[SetupFeatures] = None) -> str:
    """Prompt for a future LLM classifier. JSON-only, schema-bound, and
    explicitly barred from prediction/advice language. The reply must go
    through parse_llm_output() before anything trusts it."""
    payload = {
        "trade": {k: trade.to_dict()[k] for k in (
            "trade_id", "symbol", "direction", "entry_date", "entry_price",
            "stop_loss", "target", "setup_type", "reason")},
        "features": asdict(features) if features else None,
        "output_schema": OUTPUT_SCHEMA,
    }
    return (
        "You are labelling one paper trade for a trading journal. "
        "Classify the setup from the evidence only; do not predict prices, "
        "do not give buy/sell advice, and do not claim accuracy. "
        "Reply with a single JSON object matching output_schema exactly: "
        f"classified_setup must be one of {list(SETUP_TYPES)}, risk flag "
        f"codes must be from {list(RISK_FLAG_CODES)}, and every evidence "
        "item must quote the words or numbers it rests on. If evidence is "
        "insufficient or tied, use classified_setup \"unknown\" and "
        "agreement \"insufficient_evidence\" instead of guessing.\n\n"
        + json.dumps(payload, indent=2))


def parse_llm_output(text: str, expected_trade_id: Optional[str] = None
                     ) -> Classification:
    """Strictly validate an LLM reply against OUTPUT_SCHEMA.

    Anything malformed, out-of-vocabulary, or for the wrong trade raises
    ClassifierError. Free text around the JSON is rejected: the prompt
    asked for JSON only, and silently extracting JSON from prose would
    hide a model that is not following the contract.
    """
    try:
        data = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ClassifierError(f"LLM output is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ClassifierError("LLM output must be a JSON object")
    missing = [k for k in OUTPUT_SCHEMA["required"] if k not in data]
    if missing:
        raise ClassifierError(f"LLM output missing field(s): {missing}")
    if expected_trade_id is not None and \
            data["trade_id"] != expected_trade_id:
        raise ClassifierError(
            f"LLM output is for trade {data['trade_id']!r}, "
            f"expected {expected_trade_id!r}")
    for name in ("stated_setup", "classified_setup"):
        if data[name] not in SETUP_TYPES:
            raise ClassifierError(f"{name} {data[name]!r} not in {SETUP_TYPES}")
    if data["agreement"] not in ("matches_stated", "differs_from_stated",
                                 "insufficient_evidence"):
        raise ClassifierError(f"bad agreement {data['agreement']!r}")
    if data["evidence_strength"] not in ("strong", "moderate", "weak",
                                         "none"):
        raise ClassifierError(
            f"bad evidence_strength {data['evidence_strength']!r}")
    if not isinstance(data["scores"], dict) or not all(
            k in CLASSIFIABLE_SETUPS and isinstance(v, (int, float))
            and not isinstance(v, bool)
            for k, v in data["scores"].items()):
        raise ClassifierError("scores must map classifiable setups to numbers")
    evidence = []
    for item in data["evidence"] if isinstance(data["evidence"], list) else []:
        if not isinstance(item, dict) or \
                item.get("points_to") not in CLASSIFIABLE_SETUPS or \
                not isinstance(item.get("weight"), (int, float)) or \
                not str(item.get("detail", "")).strip():
            raise ClassifierError(f"bad evidence item: {item!r}")
        evidence.append(Evidence(
            signal=str(item.get("signal", "")), detail=str(item["detail"]),
            points_to=item["points_to"], weight=item["weight"]))
    if not isinstance(data["evidence"], list):
        raise ClassifierError("evidence must be a list")
    flags = []
    for item in data["risk_flags"] if isinstance(
            data["risk_flags"], list) else []:
        if not isinstance(item, dict) or \
                item.get("code") not in RISK_FLAG_CODES or \
                item.get("severity") not in SEVERITIES or \
                not str(item.get("detail", "")).strip():
            raise ClassifierError(f"bad risk flag: {item!r}")
        flags.append(RiskFlag(code=item["code"], severity=item["severity"],
                              detail=str(item["detail"])))
    if not isinstance(data["risk_flags"], list):
        raise ClassifierError("risk_flags must be a list")
    return Classification(
        trade_id=str(data["trade_id"]), stated_setup=data["stated_setup"],
        classified_setup=data["classified_setup"],
        agreement=data["agreement"],
        evidence_strength=data["evidence_strength"],
        scores=dict(data["scores"]), evidence=tuple(evidence),
        risk_flags=tuple(flags), classifier="llm_unverified")


def summarise(results: Sequence[Classification]) -> dict:
    """Counts only — agreement rate on a sample proves nothing about
    classifier quality without independent ground-truth labels."""
    by_agreement: dict[str, int] = {}
    flag_counts: dict[str, int] = {}
    for result in results:
        by_agreement[result.agreement] = \
            by_agreement.get(result.agreement, 0) + 1
        for flag in result.risk_flags:
            flag_counts[flag.code] = flag_counts.get(flag.code, 0) + 1
    return {
        "trades": len(results),
        "by_agreement": by_agreement,
        "risk_flag_counts": flag_counts,
        "note": ("Counts describe this journal only. No accuracy is "
                 "claimed: there are no independent ground-truth labels."),
    }


def _load_features(path: Optional[str]) -> dict:
    """Optional JSON: {trade_id: {rsi14: ..., nifty_trend: ..., ...}}."""
    if not path:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ClassifierError("features file must be a JSON object by trade_id")
    allowed = set(SetupFeatures.__dataclass_fields__)
    out = {}
    for trade_id, values in raw.items():
        if not isinstance(values, dict) or set(values) - allowed:
            raise ClassifierError(
                f"features for {trade_id!r} must use keys from {sorted(allowed)}")
        features = SetupFeatures(**values)
        features.validate()
        out[trade_id] = features
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Classify journal setups (rule-based v0) and flag risk.")
    parser.add_argument("journal", help="journal CSV (Day 2 format)")
    parser.add_argument("--features", help="optional JSON of pre-entry "
                        "features by trade_id")
    parser.add_argument("--json", action="store_true",
                        help="print full structured output as JSON")
    args = parser.parse_args(argv)
    try:
        journal = Journal.from_csv(args.journal)
        results = classify_journal(journal, _load_features(args.features))
    except (ClassifierError, ValueError, OSError) as exc:
        print(f"Cannot classify: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(
            {"results": [r.to_dict() for r in results],
             "summary": summarise(results)}, indent=2))
        return 0
    sample = sum(1 for t in journal if t.is_sample)
    print(f"Classified {len(results)} trades "
          f"({sample} labelled sample) with {CLASSIFIER_NAME}:")
    for result in results:
        flags = ", ".join(f.code for f in result.risk_flags) or "none"
        print(f"  {result.trade_id}: stated={result.stated_setup} "
              f"classified={result.classified_setup} "
              f"({result.agreement}, evidence {result.evidence_strength}) "
              f"flags: {flags}")
    print(summarise(results)["note"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
