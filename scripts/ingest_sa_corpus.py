"""Convert the SpamAssassin public corpus into DACL JSONL.

Reads:
  data/raw/sa_corpus/{easy_ham,hard_ham}/<msg>   # legitimate
  data/raw/sa_corpus/spam_2/<msg>                # phishing/spam

Writes:
  data/cache/enron_legit.jsonl       (overwrites synthetic)
  data/cache/iwspa_phish.jsonl       (overwrites synthetic)
  data/cache/phishmaster_ts1.jsonl   (overwrites synthetic, smaller slice)
"""

from __future__ import annotations

import argparse
import email
import email.policy
from email.message import Message
from pathlib import Path

from dacl.utils import write_jsonl


def _parse(path: Path) -> dict | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    try:
        msg: Message = email.message_from_bytes(raw, policy=email.policy.default)
    except Exception:
        return None

    subject = msg.get("Subject") or ""
    if not isinstance(subject, str):
        subject = str(subject)
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain":
                try:
                    body = part.get_content()
                except (LookupError, AssertionError, KeyError):
                    body = part.get_payload(decode=True) or b""
                    if isinstance(body, bytes):
                        body = body.decode("utf-8", errors="ignore")
                if body:
                    break
    else:
        try:
            body = msg.get_content()
        except (LookupError, AssertionError, KeyError):
            payload = msg.get_payload(decode=True) or b""
            if isinstance(payload, bytes):
                body = payload.decode("utf-8", errors="ignore")
            else:
                body = str(payload)

    body = (body or "").strip()
    if not body:
        return None
    body = body[:8000]  # cap length to avoid 1MB monsters
    return {
        "subject": subject.strip()[:500],
        "body": body,
        "language": "en",
    }


def _ingest(dir_path: Path, label: str) -> list[dict]:
    out: list[dict] = []
    if not dir_path.exists():
        return out
    for child in sorted(dir_path.iterdir()):
        if child.name == "cmds":  # SA includes a non-email helper file
            continue
        if not child.is_file():
            continue
        item = _parse(child)
        if item is None:
            continue
        out.append(item)
    print(f"  {dir_path.name:>10} -> {len(out):>5} emails ({label})")
    return out


def _split(items: list[dict], test_frac: float = 0.2, seed: int = 42) -> tuple[list[dict], list[dict]]:
    import random
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * (1.0 - test_frac))
    return shuffled[:cut], shuffled[cut:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/sa_corpus", type=Path)
    ap.add_argument("--out",  default="data/cache",         type=Path)
    ap.add_argument("--test-frac", default=0.2, type=float)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("Ingesting SpamAssassin corpus")
    easy = _ingest(args.root / "easy_ham", "legit")
    hard = _ingest(args.root / "hard_ham", "legit")
    spam = _ingest(args.root / "spam_2",   "phish")

    legit = easy + hard

    # Train/test split (seeded, deterministic).
    legit_tr, legit_te = _split(legit, args.test_frac, args.seed)
    spam_tr,  spam_te  = _split(spam,  args.test_frac, args.seed)

    # Training cache: emulate the original two-file structure.
    write_jsonl(args.out / "enron_legit.jsonl", legit_tr)
    cut = max(1, int(0.7 * len(spam_tr)))
    write_jsonl(args.out / "iwspa_phish.jsonl",     spam_tr[:cut])
    write_jsonl(args.out / "phishmaster_ts1.jsonl", spam_tr[cut:])

    # Held-out test cache (NOT seen by the trainer).
    write_jsonl(args.out / "enron_legit_test.jsonl",     legit_te)
    write_jsonl(args.out / "phishmaster_ts1_test.jsonl", spam_te)

    print(f"\nTrain split:")
    print(f"  enron_legit.jsonl       {len(legit_tr):>5}")
    print(f"  iwspa_phish.jsonl       {cut:>5}")
    print(f"  phishmaster_ts1.jsonl   {len(spam_tr) - cut:>5}")
    print(f"\nHeld-out test split:")
    print(f"  enron_legit_test.jsonl       {len(legit_te):>5}")
    print(f"  phishmaster_ts1_test.jsonl   {len(spam_te):>5}")


if __name__ == "__main__":
    main()
