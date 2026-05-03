"""PhishGuard: the DistilBERT-based detector.

Implements Eq. (2) of the paper as a weighted cross-entropy loss over a
mix of legitimate, historical phishing, and round-current adversarial
samples. The model exposes a single ``score(email)`` method that returns
a phishing probability in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from .data import Email, iterate_batches


@dataclass
class PhishGuardConfig:
    backbone: str = "distilbert-base-multilingual-cased"
    max_tokens: int = 512
    batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs_per_round: int = 5


class _EmailDataset(Dataset):
    def __init__(self, emails: list[Email], weights: list[float],
                 tokenizer, max_tokens: int):
        self.emails = emails
        self.weights = weights
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.emails)

    def __getitem__(self, idx: int) -> dict:
        email = self.emails[idx]
        enc = self.tokenizer(
            email.text,
            truncation=True,
            padding="max_length",
            max_length=self.max_tokens,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "label": torch.tensor(email.label, dtype=torch.long),
            "weight": torch.tensor(self.weights[idx], dtype=torch.float32),
        }


class PhishGuard(nn.Module):
    """A DistilBERT-based binary phishing classifier."""

    def __init__(self, config: PhishGuardConfig | None = None):
        super().__init__()
        self.config = config or PhishGuardConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.backbone)
        self.encoder = AutoModel.from_pretrained(self.config.backbone)
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 2),
        )

    # ----- forward ---------------------------------------------------------
    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        return self.head(cls)

    # ----- inference -------------------------------------------------------
    @torch.no_grad()
    def score_texts(self, texts: list[str], device: str = "cpu") -> list[float]:
        self.to(device)
        self.eval()
        out: list[float] = []
        for batch in iterate_batches(texts, self.config.batch_size):
            enc = self.tokenizer(
                batch, truncation=True, padding=True,
                max_length=self.config.max_tokens, return_tensors="pt",
            ).to(device)
            logits = self(enc["input_ids"], enc["attention_mask"])
            probs = torch.softmax(logits, dim=-1)[:, 1]
            out.extend(probs.detach().cpu().tolist())
        return out

    @torch.no_grad()
    def score(self, email: Email, device: str = "cpu") -> float:
        return self.score_texts([email.text], device=device)[0]

    # ----- training --------------------------------------------------------
    def fit(self, emails: list[Email], weights: list[float],
            device: str = "cpu") -> dict:
        self.to(device)
        self.train()

        dataset = _EmailDataset(
            emails, weights, self.tokenizer, self.config.max_tokens
        )
        loader = DataLoader(
            dataset, batch_size=self.config.batch_size, shuffle=True
        )
        optim = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_fn = nn.CrossEntropyLoss(reduction="none")

        history: list[float] = []
        for epoch in range(self.config.epochs_per_round):
            running = 0.0
            steps = 0
            for batch in loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                w = batch["weight"].to(device)

                logits = self(ids, mask)
                per_sample = loss_fn(logits, labels)
                loss = (per_sample * w).mean()

                optim.zero_grad()
                loss.backward()
                optim.step()

                running += loss.item()
                steps += 1
            history.append(running / max(1, steps))
        self.eval()
        return {"loss_per_epoch": history}

    # ----- persistence -----------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": self.config.__dict__,
            "state_dict": self.state_dict(),
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "PhishGuard":
        ckpt = torch.load(path, map_location="cpu")
        cfg = PhishGuardConfig(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model
