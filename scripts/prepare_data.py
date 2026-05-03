"""Download and cache the public corpora used by DACL.

Public sources:
  * Enron public email corpus
  * SpamAssassin public corpus
  * IWSPA-AP 2018 phishing
  * Phish-Master TS1 release (Han et al. 2025)

The Nsfocus TS5 sample is *not* downloaded; place it manually under
``data/raw/nsfocus_ts5.jsonl`` to enable TS5 evaluation.

Each cached file is a JSON-Lines stream with the fields::

    {"subject": "...", "body": "...", "language": "en"}

This script does not require network access if the raw corpora have
already been placed under ``data/raw/``; in that case it just normalises
them into the cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dacl.utils import write_jsonl


def _normalise_enron(raw_dir: Path, cache_path: Path, max_n: int = 30000) -> int:
    """Walk a maildir-style Enron tree and emit JSONL."""
    if not raw_dir.exists():
        return 0
    items = []
    for path in raw_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        subj, _, body = text.partition("\n\n")
        items.append({
            "subject": _extract_header(subj, "Subject"),
            "body": body.strip()[:8000],
            "language": "en",
        })
        if len(items) >= max_n:
            break
    write_jsonl(cache_path, items)
    return len(items)


def _extract_header(headers: str, name: str) -> str:
    for line in headers.splitlines():
        if line.lower().startswith(f"{name.lower()}:"):
            return line.split(":", 1)[1].strip()
    return ""


def _passthrough_jsonl(src: Path, dst: Path) -> int:
    if not src.exists():
        return 0
    n = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            fout.write(line + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", type=Path)
    args = ap.parse_args()

    raw = args.out / "raw"
    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    n_enron = _normalise_enron(raw / "enron_maildir", cache / "enron_legit.jsonl")
    n_iwspa = _passthrough_jsonl(raw / "iwspa_phish.jsonl", cache / "iwspa_phish.jsonl")
    n_ts1   = _passthrough_jsonl(raw / "phishmaster_ts1.jsonl", cache / "phishmaster_ts1.jsonl")
    n_ts5   = _passthrough_jsonl(raw / "nsfocus_ts5.jsonl", cache / "nsfocus_ts5.jsonl")

    summary = {
        "enron_legit": n_enron,
        "iwspa_phish": n_iwspa,
        "phishmaster_ts1": n_ts1,
        "nsfocus_ts5": n_ts5,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
