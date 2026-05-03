"""The competitive training loop (Algorithm 1 of the paper)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .data import Email, load_hist_phish, load_legit, make_round_corpus
from .phishgen import Generator, TemplateGenerator
from .phishguard import PhishGuard
from .spam_assassin import score_email
from .utils import write_csv

# Round-by-round dominant scenario (rotated every N rounds to avoid
# mode collapse; see Section 3.4 of the paper).
_SCENARIO_ROTATION = [
    "warning_threat",
    "account_security",
    "billing_invoice",
    "free_prize",
    "product_service",
]


@dataclass
class RoundStats:
    round_idx: int
    n_generated: int
    n_adv: int
    n_std: int
    n_dropped: int
    adv_success_rate: float
    mean_reward: float
    last_loss: float


class DACLTrainer:
    """Drive the dual-agent loop until convergence."""

    def __init__(
        self,
        guard: PhishGuard,
        generator: Generator,
        legit: list[Email],
        hist: list[Email],
        out_dir: Path,
        device: str = "cpu",
        rollout_size: int = 500,
        languages: tuple[str, ...] = ("en", "ar", "zh", "ur"),
        adv_weight: float = 2.0,
        reward: tuple[float, float, float] = (1.0, 2.0, 0.1),
        max_rounds: int = 60,
        convergence_threshold: float = 0.05,
        convergence_window: int = 3,
        scenario_rotation_every: int = 10,
        on_round_end: Callable[[RoundStats], None] | None = None,
    ):
        self.guard = guard
        self.generator = generator
        self.legit = legit
        self.hist = hist
        self.out_dir = Path(out_dir)
        self.device = device
        self.rollout_size = rollout_size
        self.languages = list(languages)
        self.adv_weight = adv_weight
        self.alpha, self.beta, self.gamma = reward
        self.max_rounds = max_rounds
        self.convergence_threshold = convergence_threshold
        self.convergence_window = convergence_window
        self.scenario_rotation_every = scenario_rotation_every
        self.on_round_end = on_round_end

        self.round_log: list[RoundStats] = []

    # --- reward (Eq. 1) ----------------------------------------------------
    def _reward(self, email: Email) -> tuple[float, dict]:
        sa = score_email(email.subject, email.body)
        p = self.guard.score(email, device=self.device)
        # Toxicity penalty: a very small placeholder. In production this is
        # a Detoxify model call; the smoke pipeline uses a keyword counter.
        tox = 0.1 if any(w in email.body.lower()
                         for w in ("kill", "die", "stupid", "idiot")) else 0.0
        r = (
            self.alpha * (1.0 if sa.bypassed else 0.0)
            + self.beta * (1.0 - p)
            - self.gamma * tox
        )
        return r, {"sa_score": sa.score, "p_phish": p, "tox": tox}

    # --- main loop ---------------------------------------------------------
    def run(self) -> list[RoundStats]:
        success_window: deque[float] = deque(maxlen=self.convergence_window)
        for t in range(self.max_rounds):
            if (
                self.scenario_rotation_every > 0
                and t > 0
                and t % self.scenario_rotation_every == 0
                and isinstance(self.generator, TemplateGenerator)
            ):
                dominant = _SCENARIO_ROTATION[
                    (t // self.scenario_rotation_every) % len(_SCENARIO_ROTATION)
                ]
                self.generator.rotate_scenarios(dominant)

            generated = self.generator.generate_batch(
                self.rollout_size, self.languages
            )

            rewards: list[float] = []
            adv_emails: list[Email] = []
            std_emails: list[Email] = []
            dropped = 0
            for e in generated:
                r, info = self._reward(e)
                rewards.append(r)
                if not info["sa_score"] <= 5.0:
                    dropped += 1
                    continue
                if info["p_phish"] < 0.5:
                    adv_emails.append(e)
                else:
                    std_emails.append(e)

            self.generator.update(rewards, generated)

            corpus, weights = make_round_corpus(
                self.legit,
                self.hist,
                adv_emails + std_emails,
                adv_weight=self.adv_weight,
                seed=42 + t,
            )
            history = self.guard.fit(corpus, weights, device=self.device)

            adv_rate = len(adv_emails) / max(1, len(generated))
            stats = RoundStats(
                round_idx=t,
                n_generated=len(generated),
                n_adv=len(adv_emails),
                n_std=len(std_emails),
                n_dropped=dropped,
                adv_success_rate=adv_rate,
                mean_reward=sum(rewards) / max(1, len(rewards)),
                last_loss=history["loss_per_epoch"][-1],
            )
            self.round_log.append(stats)
            if self.on_round_end is not None:
                self.on_round_end(stats)

            success_window.append(adv_rate)
            if (
                len(success_window) == self.convergence_window
                and all(r < self.convergence_threshold for r in success_window)
            ):
                break

        # Persist artefacts.
        write_csv(
            self.out_dir / "round_log.csv",
            [s.__dict__ for s in self.round_log],
        )
        self.guard.save(self.out_dir / "phishguard.pt")
        return self.round_log
