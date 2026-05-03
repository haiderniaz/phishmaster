"""Run all evaluation protocols against a saved PhishGuard checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from dacl.evaluate import (
    evaluate_adv,
    evaluate_ml,
    evaluate_protocol,
    evaluate_ts1,
    evaluate_ts5,
    write_results_csv,
)
from dacl.phishgen import TemplateGenerator
from dacl.phishguard import PhishGuard
from dacl.data import load_legit


import utils.transport
import utils.session
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--data",  default="data", type=Path)
    ap.add_argument("--out",   required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    guard = PhishGuard.load(args.checkpoint)

    results = []
    print("== TS1 ==")
    r = evaluate_ts1(guard, args.data, device=args.device)
    print(r); results.append(r)

    print("== TS5 ==")
    r = evaluate_ts5(guard, args.data, device=args.device)
    print(r); results.append(r)

    print("== ML ==")
    legit = load_legit(args.data, n=400, seed=42)
    gen = TemplateGenerator(seed=42)
    ml_corpus = gen.generate_batch(2000, ["en", "ar", "zh", "ur"]) + legit
    for name, r in evaluate_ml(guard, ml_corpus, device=args.device).items():
        print(name, r); results.append(r)

    print("== ADV ==")
    r = evaluate_adv(guard, gen, legit, n=400, device=args.device)
    print(r); results.append(r)

    write_results_csv(results, args.out / "csv" / "protocols.csv")
    print(f"Wrote {args.out / 'csv' / 'protocols.csv'}")


if __name__ == "__main__":
    main()
