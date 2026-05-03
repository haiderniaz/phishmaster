"""Run the DACL competitive training loop.

Usage::

    python scripts/train_dacl.py --config configs/smoke.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from dacl.data import load_hist_phish, load_legit
from dacl.loop import DACLTrainer
from dacl.phishgen import build_generator
from dacl.phishguard import PhishGuard, PhishGuardConfig
from dacl.utils import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--data",   default="data", type=Path)
    ap.add_argument("--out",    required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    set_seed(cfg["seed"])
    args.out.mkdir(parents=True, exist_ok=True)

    guard_cfg = PhishGuardConfig(
        backbone        = cfg["phishguard"]["backbone"],
        max_tokens      = cfg["phishguard"]["max_tokens"],
        batch_size      = cfg["phishguard"]["batch_size"],
        learning_rate   = float(cfg["phishguard"]["learning_rate"]),
        weight_decay    = cfg["phishguard"]["weight_decay"],
        epochs_per_round= cfg["phishguard"]["epochs_per_round"],
    )
    guard = PhishGuard(guard_cfg)

    generator = build_generator(cfg, seed=cfg["seed"])

    legit = load_legit(args.data, n=cfg["data"]["enron_legit_size"], seed=cfg["seed"])
    hist  = load_hist_phish(args.data, sources=cfg["data"]["hist_phish_sources"])

    trainer = DACLTrainer(
        guard=guard,
        generator=generator,
        legit=legit,
        hist=hist,
        out_dir=args.out,
        device=args.device,
        rollout_size              = cfg["phishgen"]["rollout_size"],
        languages                 = tuple(cfg["phishgen"]["languages"]),
        reward                    = (cfg["phishgen"]["reward"]["alpha"],
                                     cfg["phishgen"]["reward"]["beta"],
                                     cfg["phishgen"]["reward"]["gamma"]),
        max_rounds                = cfg["loop"]["max_rounds"],
        convergence_threshold     = cfg["loop"]["convergence_threshold"],
        convergence_window        = cfg["loop"]["convergence_window"],
        scenario_rotation_every   = cfg["loop"]["scenario_rotation_every"],
        on_round_end              = lambda s: print(
            f"round {s.round_idx:02d}  adv_rate={s.adv_success_rate:.3f}  "
            f"loss={s.last_loss:.4f}  reward={s.mean_reward:.3f}"
        ),
    )
    trainer.run()
    print(f"Done. Checkpoint at {args.out / 'phishguard.pt'}")


if __name__ == "__main__":
    main()
