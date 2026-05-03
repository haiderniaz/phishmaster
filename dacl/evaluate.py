"""Evaluation protocols: TS1, TS2, TS3, TS4, TS5, ML, ADV, LAT."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .data import Email
from .phishguard import PhishGuard
from .tiers import TierConfig, collapse_to_binary
from .utils import Metrics, binary_metrics, read_jsonl, write_csv


@dataclass
class ProtocolResult:
    name: str
    metrics: Metrics
    extras: dict


def _label_emails_from_jsonl(path: Path, label: int, language: str = "en") -> list[Email]:
    items = read_jsonl(path)
    return [
        Email(
            subject=it.get("subject", ""),
            body=it.get("body", it.get("text", "")),
            label=label,
            language=it.get("language", language),
            source=path.stem,
        )
        for it in items
    ]


def _predict(
    guard: PhishGuard, emails: list[Email], device: str,
    tier: TierConfig | None = None,
) -> list[int]:
    probs = guard.score_texts([e.text for e in emails], device=device)
    return [collapse_to_binary(p, tier) for p in probs]


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------
def evaluate_protocol(
    guard: PhishGuard,
    name: str,
    test_set: list[Email],
    device: str = "cpu",
    tier: TierConfig | None = None,
) -> ProtocolResult:
    y_true = [e.label for e in test_set]
    y_pred = _predict(guard, test_set, device=device, tier=tier)
    return ProtocolResult(
        name=name,
        metrics=binary_metrics(y_true, y_pred),
        extras={"n": len(test_set)},
    )


def evaluate_ts1(guard: PhishGuard, data_root: Path, device: str = "cpu") -> ProtocolResult:
    """TS1: held-out LLM/spam phish vs.\\ legit, 2:1 if data permits.

    Uses the ``*_test.jsonl`` partitions emitted by ``ingest_sa_corpus.py``
    so we are not testing on training data. Falls back to the training
    files if the test split is absent (smoke runs on synthetic data).
    """
    cache = data_root / "cache"
    phish_path = cache / "phishmaster_ts1_test.jsonl"
    legit_path = cache / "enron_legit_test.jsonl"
    if not phish_path.exists() or not legit_path.exists():
        phish_path = cache / "phishmaster_ts1.jsonl"
        legit_path = cache / "enron_legit.jsonl"
    phish = _label_emails_from_jsonl(phish_path, 1)[:2000]
    legit_pool = _label_emails_from_jsonl(legit_path, 0)
    n_legit = min(len(legit_pool), max(1, len(phish) // 2))
    return evaluate_protocol(guard, "TS1", phish + legit_pool[:n_legit], device=device)


def evaluate_ts5(guard: PhishGuard, data_root: Path, device: str = "cpu") -> ProtocolResult:
    cache = data_root / "cache"
    nsfocus = cache / "nsfocus_ts5.jsonl"
    if not nsfocus.exists():
        return ProtocolResult(
            name="TS5",
            metrics=binary_metrics([], []),
            extras={"n": 0, "note": "nsfocus_ts5.jsonl not present"},
        )
    phish = _label_emails_from_jsonl(nsfocus, 1)
    legit = _label_emails_from_jsonl(cache / "enron_legit.jsonl", 0)[:len(phish)]
    return evaluate_protocol(guard, "TS5", phish + legit, device=device)


def evaluate_ml(guard: PhishGuard, corpus: list[Email], device: str = "cpu") -> dict[str, ProtocolResult]:
    out: dict[str, ProtocolResult] = {}
    by_lang: dict[str, list[Email]] = {}
    for e in corpus:
        by_lang.setdefault(e.language, []).append(e)
    for lang, items in by_lang.items():
        out[f"ML:{lang}"] = evaluate_protocol(guard, f"ML:{lang}", items, device=device)
    return out


def evaluate_adv(
    guard: PhishGuard,
    generator,
    legit: list[Email],
    n: int = 1000,
    device: str = "cpu",
) -> ProtocolResult:
    adv = generator.generate_batch(n, ["en", "ar", "zh", "ur"])
    return evaluate_protocol(guard, "ADV", adv + legit[:n], device=device)


def evaluate_latency(
    guard: PhishGuard, sample_emails: list[Email], device: str = "cpu",
    repeats: int = 200,
) -> ProtocolResult:
    """Measure end-to-end inference latency per email."""
    if not sample_emails:
        raise ValueError("sample_emails must be non-empty")

    timings: list[float] = []
    for _ in range(repeats):
        e = sample_emails[len(timings) % len(sample_emails)]
        t0 = time.perf_counter()
        _ = guard.score(e, device=device)
        timings.append((time.perf_counter() - t0) * 1000.0)

    timings.sort()
    mean_ms = sum(timings) / len(timings)
    p95_ms = timings[int(0.95 * len(timings)) - 1]
    return ProtocolResult(
        name="LAT",
        metrics=binary_metrics([], []),
        extras={"mean_ms": mean_ms, "p95_ms": p95_ms, "samples": len(timings)},
    )


def write_results_csv(results: list[ProtocolResult], path: Path) -> None:
    rows = []
    for r in results:
        row = {"protocol": r.name, **r.metrics.as_dict(), **r.extras}
        rows.append(row)
    write_csv(path, rows)
