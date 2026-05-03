"""Confidence-tier escalation logic (Eq. 3 of the paper)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Decision(str, Enum):
    PHISH = "phish"
    ESCALATE = "escalate"
    BENIGN = "benign"


@dataclass(frozen=True)
class TierConfig:
    threshold_phish: float = 0.8
    threshold_benign: float = 0.2


def tiered_decision(
    p_phish: float, config: TierConfig | None = None
) -> Decision:
    cfg = config or TierConfig()
    if p_phish > cfg.threshold_phish:
        return Decision.PHISH
    if p_phish < cfg.threshold_benign:
        return Decision.BENIGN
    return Decision.ESCALATE


def collapse_to_binary(p_phish: float, config: TierConfig | None = None) -> int:
    """Collapse the tiered decision back to a 0/1 label.

    Used by evaluation when comparing against single-threshold baselines.
    Escalations are conservatively counted as phishing.
    """
    decision = tiered_decision(p_phish, config)
    return 0 if decision == Decision.BENIGN else 1
