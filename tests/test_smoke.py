"""Lightweight smoke tests that run without torch/transformers installed.

These cover the deterministic parts of the framework:
  - SpamAssassin heuristic fallback
  - Confidence-tier escalation logic
  - Template-based PhishGen
  - Binary metrics and round corpus assembly
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dacl.data import Email, make_round_corpus
from dacl.phishgen import TemplateGenerator
from dacl.spam_assassin import score_email
from dacl.tiers import Decision, TierConfig, collapse_to_binary, tiered_decision
from dacl.utils import binary_metrics, set_seed


def test_set_seed_repeatable():
    set_seed(42)
    a = TemplateGenerator(seed=42).generate_batch(5, ["en"])
    set_seed(42)
    b = TemplateGenerator(seed=42).generate_batch(5, ["en"])
    assert [e.text for e in a] == [e.text for e in b]


def test_template_generator_languages():
    gen = TemplateGenerator(seed=0)
    out = gen.generate_batch(40, ["en", "ar", "zh", "ur"])
    langs = {e.language for e in out}
    assert langs.issubset({"en", "ar", "zh", "ur"})
    assert all(e.label == 1 for e in out)
    assert all(e.subject and e.body for e in out)


def test_spam_assassin_heuristic_flags_obvious_phish():
    sa = score_email(
        "URGENT VERIFY YOUR ACCOUNT",
        "Click here https://verify-portal.example/secure?id=42 to verify your account.",
    )
    assert sa.score > 0
    assert "HAS_URL" in sa.flagged_rules


def test_spam_assassin_passes_clean_email():
    sa = score_email(
        "Lunch tomorrow?",
        "Hi, are you free for lunch tomorrow at noon?",
    )
    assert sa.bypassed


def test_tiered_decision_thresholds():
    cfg = TierConfig(threshold_phish=0.8, threshold_benign=0.2)
    assert tiered_decision(0.95, cfg) == Decision.PHISH
    assert tiered_decision(0.50, cfg) == Decision.ESCALATE
    assert tiered_decision(0.05, cfg) == Decision.BENIGN
    assert collapse_to_binary(0.05, cfg) == 0
    assert collapse_to_binary(0.50, cfg) == 1
    assert collapse_to_binary(0.95, cfg) == 1


def test_binary_metrics_basic():
    m = binary_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert m.tp == 2 and m.fn == 1 and m.fp == 1 and m.tn == 1
    assert 0.6 < m.f1 < 0.7


def test_make_round_corpus_weights():
    legit = [Email("a", "b", 0) for _ in range(3)]
    hist = [Email("c", "d", 1) for _ in range(2)]
    adv = [Email("e", "f", 1) for _ in range(2)]
    items, weights = make_round_corpus(legit, hist, adv, adv_weight=2.0, seed=1)
    assert len(items) == 7 == len(weights)
    # Adversarial samples should have weight 2.0; everything else 1.0.
    assert sum(1 for w in weights if w == 2.0) == 2


if __name__ == "__main__":
    # Allow running without pytest.
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            print(f"FAIL  {fn.__name__}: {exc}")
            raise
