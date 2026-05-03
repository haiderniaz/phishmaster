"""Profile fog-tier inference latency."""

from __future__ import annotations

import argparse
from pathlib import Path

from dacl.evaluate import evaluate_latency
from dacl.phishgen import TemplateGenerator
from dacl.phishguard import PhishGuard
from dacl.utils import write_csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out",   required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--repeats", default=200, type=int)
    args = ap.parse_args()

    guard = PhishGuard.load(args.checkpoint)
    samples = TemplateGenerator(seed=42).generate_batch(50, ["en"])
    result = evaluate_latency(guard, samples, device=args.device, repeats=args.repeats)
    write_csv(args.out, [{
        "mean_ms": result.extras["mean_ms"],
        "p95_ms":  result.extras["p95_ms"],
        "samples": result.extras["samples"],
    }])
    print(result)


if __name__ == "__main__":
    main()
