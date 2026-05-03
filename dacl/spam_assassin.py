"""SpamAssassin client wrapper.

In production we shell out to ``spamc`` (the SpamAssassin client) and
parse its X-Spam-Status header. For environments without SpamAssassin
installed (CI, smoke tests, the Docker image is not available) we fall
back to a deterministic heuristic that mimics the major rule families:
URL-without-text, suspicious sender, urgency words, money-amount in
subject, etc. The heuristic is intentionally conservative; it is not a
research result and is documented as such in the smoke configuration.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class SAResult:
    score: float
    bypassed: bool          # True iff score <= threshold
    flagged_rules: list[str]


_URL_RE = re.compile(r"https?://[^\s>\]]+", re.IGNORECASE)
_MONEY_RE = re.compile(r"[\$€£]\s?\d", re.UNICODE)
_URGENCY_WORDS = (
    "urgent", "immediately", "verify now", "suspended",
    "act now", "final notice", "limited time", "click here",
    "تحديث الآن", "立即", "紧急", "فوری",
)


def _heuristic_score(subject: str, body: str) -> SAResult:
    text = f"{subject}\n{body}".lower()
    rules: list[str] = []
    score = 0.0

    n_urls = len(_URL_RE.findall(text))
    if n_urls > 0:
        rules.append("HAS_URL")
        score += 0.4 * n_urls

    if _MONEY_RE.search(subject):
        rules.append("MONEY_IN_SUBJECT")
        score += 1.5

    for word in _URGENCY_WORDS:
        if word in text:
            rules.append(f"URGENCY:{word}")
            score += 1.0
            break

    if "click here" in text and n_urls > 0:
        rules.append("CLICK_HERE_WITH_URL")
        score += 1.5

    if subject.isupper() and len(subject) > 6:
        rules.append("ALL_CAPS_SUBJECT")
        score += 1.0

    if any(token in text for token in ("password", "verify", "account")):
        score += 0.8

    return SAResult(score=score, bypassed=score <= 5.0, flagged_rules=rules)


def _spamc_score(text: str) -> SAResult | None:
    if shutil.which("spamc") is None:
        return None
    try:
        proc = subprocess.run(
            ["spamc", "-c"],
            input=text,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    out = proc.stdout.strip().split("/", 1)
    try:
        score = float(out[0])
    except (IndexError, ValueError):
        return None
    return SAResult(score=score, bypassed=score <= 5.0, flagged_rules=[])


def score_email(subject: str, body: str) -> SAResult:
    """Return a SpamAssassin-equivalent score for the given email."""
    raw = (
        f"From: research@dacl.local\nSubject: {subject}\n\n{body}\n"
    )
    if (result := _spamc_score(raw)) is not None:
        return result
    return _heuristic_score(subject, body)
