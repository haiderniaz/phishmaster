"""DACL: Dual-Agent Competitive Learning for phishing detection."""

from .phishguard import PhishGuard
from .phishgen import TemplateGenerator, build_generator
from .loop import DACLTrainer
from .evaluate import evaluate_protocol, ProtocolResult
from .tiers import tiered_decision, Decision

__all__ = [
    "PhishGuard",
    "TemplateGenerator",
    "build_generator",
    "DACLTrainer",
    "evaluate_protocol",
    "ProtocolResult",
    "tiered_decision",
    "Decision",
]

__version__ = "0.1.0"
