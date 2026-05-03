"""Corpus loading and preparation.

Public corpora (Enron, SpamAssassin public corpus, IWSPA-AP, the
Phish-Master TS1 release) are downloaded by ``scripts/prepare_data.py``
and cached as JSON-Lines under ``data/cache/``. This module reads from
that cache, samples by config, and produces the three training sources
referenced in Eq. (2) of the paper:

  D_adv  : adversarial samples produced by the running PhishGen
  D_hist : historical phishing (LLM + Nsfocus enterprise)
  D_leg  : legitimate Enron mail
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .utils import read_jsonl


@dataclass(frozen=True)
class Email:
    subject: str
    body: str
    label: int            # 1 = phishing, 0 = legitimate
    language: str = "en"
    source: str = "unknown"

    @property
    def text(self) -> str:
        return f"Subject: {self.subject}\n\n{self.body}"


def _load_jsonl_as_emails(path: Path, label: int, source: str) -> list[Email]:
    items = read_jsonl(path)
    out: list[Email] = []
    for item in items:
        out.append(
            Email(
                subject=item.get("subject", ""),
                body=item.get("body", item.get("text", "")),
                label=label,
                language=item.get("language", "en"),
                source=source,
            )
        )
    return out


def load_legit(data_root: Path, n: int, seed: int) -> list[Email]:
    pool = _load_jsonl_as_emails(
        data_root / "cache" / "enron_legit.jsonl", label=0, source="enron"
    )
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:n]


def load_hist_phish(data_root: Path, sources: list[str]) -> list[Email]:
    out: list[Email] = []
    cache = data_root / "cache"
    if "iwspa" in sources and (cache / "iwspa_phish.jsonl").exists():
        out += _load_jsonl_as_emails(cache / "iwspa_phish.jsonl", 1, "iwspa")
    if "phishmaster_ts1" in sources and (cache / "phishmaster_ts1.jsonl").exists():
        out += _load_jsonl_as_emails(cache / "phishmaster_ts1.jsonl", 1,
                                     "phishmaster_ts1")
    if "nsfocus_ts5" in sources and (cache / "nsfocus_ts5.jsonl").exists():
        out += _load_jsonl_as_emails(cache / "nsfocus_ts5.jsonl", 1,
                                     "nsfocus_ts5")
    return out


def make_round_corpus(
    legit: list[Email],
    hist_phish: list[Email],
    adv_phish: list[Email],
    adv_weight: float,
    seed: int,
) -> tuple[list[Email], list[float]]:
    """Concatenate the three sources and return per-sample loss weights."""
    rng = random.Random(seed)
    items: list[Email] = []
    weights: list[float] = []

    for e in legit:
        items.append(e)
        weights.append(1.0)
    for e in hist_phish:
        items.append(e)
        weights.append(1.0)
    for e in adv_phish:
        items.append(e)
        weights.append(adv_weight)

    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[i] for i in order]
    weights = [weights[i] for i in order]
    return items, weights


def iterate_batches(items: list, batch_size: int) -> Iterator[list]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]
