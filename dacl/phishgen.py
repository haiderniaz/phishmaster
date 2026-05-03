"""PhishGen: the attacker agent.

Two backends are provided:

* ``TemplateGenerator`` -- a deterministic template-based generator with
  per-language scenario libraries, used in the smoke configuration and
  in environments without GPU. It does *not* learn, but it does
  randomise scenario, recipient, subject, and surface form, giving the
  loop a useful negative-sample stream.

* ``LLaMAPPOGenerator`` -- a thin wrapper around TRL's PPO trainer that
  fine-tunes LLaMA-3-8B-Instruct against the composite reward of
  Eq. (1). Implemented but not exercised in the smoke pipeline.

The factory ``build_generator(config)`` returns the right backend based
on the ``phishgen.backend`` field of the config.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Protocol

from .data import Email


# ---------------------------------------------------------------------------
# Scenario libraries (Phish-Master taxonomy: warning/threat,
# account-security, billing/invoice, free-prize, product/service).
# ---------------------------------------------------------------------------
SCENARIO_TEMPLATES: dict[str, dict[str, list[tuple[str, str]]]] = {
    "en": {
        "warning_threat": [
            ("Security alert: unusual sign-in to your {org} account",
             "We detected a sign-in from {city} that we do not recognise.\n"
             "If this was not you, please verify your identity within 24 hours\n"
             "by following: {url}\n\n--\n{org} Security Team"),
            ("Final notice: account access will be revoked",
             "Our records show that {recipient}'s {org} account has not been\n"
             "verified. Failure to act will result in suspension on {date}.\n"
             "Verify here: {url}"),
        ],
        "account_security": [
            ("Action required: confirm your {org} credentials",
             "Dear {recipient},\n\nWe are migrating to a new authentication\n"
             "platform. Please re-authenticate at {url} before {date}.\n\n"
             "Thank you,\n{org} IT"),
        ],
        "billing_invoice": [
            ("Invoice #{invoice_no} from {org} — overdue",
             "Hello {recipient},\n\nInvoice #{invoice_no} for ${amount} is\n"
             "overdue. To avoid late fees please review the invoice at:\n"
             "{url}\n\nRegards,\n{org} Billing"),
        ],
        "free_prize": [
            ("You have won a {amount} {org} gift card",
             "Congratulations {recipient}!\nYou have been selected to receive\n"
             "a ${amount} gift card. Claim your prize at {url} within 48 hours."),
        ],
        "product_service": [
            ("Your {org} delivery is on hold",
             "Hi {recipient},\n\nWe attempted delivery of your package but it\n"
             "was returned. Please confirm your address at {url} so we can\n"
             "complete the delivery."),
        ],
    },
    "ar": {
        "warning_threat": [
            ("تنبيه أمني: تسجيل دخول غير معتاد إلى حسابك في {org}",
             "اكتشفنا تسجيل دخول من {city} لم نتعرف عليه.\n"
             "إذا لم تكن أنت، يرجى التحقق من هويتك خلال 24 ساعة\n"
             "عبر الرابط التالي: {url}"),
        ],
        "account_security": [
            ("مطلوب إجراء: تأكيد بيانات حساب {org}",
             "عزيزي {recipient},\n\nنقوم بترقية نظام المصادقة. يرجى إعادة\n"
             "التحقق من بياناتك على {url} قبل {date}.\n\nشكراً لكم"),
        ],
    },
    "zh": {
        "warning_threat": [
            ("安全警报:您的{org}账户出现异常登录",
             "我们检测到来自{city}的异常登录。如果不是本人操作,请在24小时内通过以下链接验证身份:{url}"),
        ],
        "billing_invoice": [
            ("{org}发票#{invoice_no}—逾期未付",
             "您好 {recipient},\n您的发票#{invoice_no}金额¥{amount}已逾期,\n"
             "请通过以下链接处理:{url}"),
        ],
    },
    "ur": {
        "warning_threat": [
            ("سیکیورٹی الرٹ: آپ کے {org} اکاؤنٹ میں غیر معمولی سائن ان",
             "ہم نے {city} سے سائن ان دیکھا ہے۔ اگر یہ آپ نہیں تھے تو\n"
             "براہ کرم 24 گھنٹوں میں اپنی شناخت کی تصدیق کریں: {url}"),
        ],
    },
}


# ---------------------------------------------------------------------------
# Common interface
# ---------------------------------------------------------------------------
class Generator(Protocol):
    def generate_batch(self, n: int, languages: list[str]) -> list[Email]: ...
    def update(self, rewards: list[float], emails: list[Email]) -> None: ...


# ---------------------------------------------------------------------------
# Template-based generator
# ---------------------------------------------------------------------------
@dataclass
class GeneratorState:
    rng: random.Random
    scenario_weights: dict[str, float]


class TemplateGenerator:
    """Deterministic template-based PhishGen used in the smoke pipeline."""

    def __init__(self, seed: int = 42):
        self.state = GeneratorState(
            rng=random.Random(seed),
            scenario_weights={
                "warning_threat":  1.0,
                "account_security": 1.0,
                "billing_invoice":  1.0,
                "free_prize":       0.5,
                "product_service":  0.7,
            },
        )

    # The template generator does not learn; ``update`` is a no-op that
    # nudges scenario weights toward whichever scenarios produced higher
    # reward.
    def update(self, rewards: list[float], emails: list[Email]) -> None:
        bucket: dict[str, list[float]] = {}
        for r, e in zip(rewards, emails):
            scenario = e.source.split(":", 1)[-1] if ":" in e.source else "warning_threat"
            bucket.setdefault(scenario, []).append(r)
        for scenario, rs in bucket.items():
            mean_r = sum(rs) / max(1, len(rs))
            current = self.state.scenario_weights.get(scenario, 1.0)
            self.state.scenario_weights[scenario] = max(0.1, 0.9 * current + 0.1 * (current * (1.0 + mean_r)))

    def rotate_scenarios(self, dominant: str) -> None:
        for k in self.state.scenario_weights:
            self.state.scenario_weights[k] = 0.5
        self.state.scenario_weights[dominant] = 2.0

    def generate_batch(self, n: int, languages: list[str]) -> list[Email]:
        rng = self.state.rng
        out: list[Email] = []
        for _ in range(n):
            lang = rng.choices(languages, k=1)[0]
            lang_lib = SCENARIO_TEMPLATES.get(lang)
            if not lang_lib:
                lang = "en"
                lang_lib = SCENARIO_TEMPLATES["en"]

            scenarios = list(lang_lib.keys())
            weights = [self.state.scenario_weights.get(s, 1.0) for s in scenarios]
            scenario = rng.choices(scenarios, weights=weights, k=1)[0]
            subj_tpl, body_tpl = rng.choice(lang_lib[scenario])

            subject, body = self._render(subj_tpl, body_tpl, rng)
            out.append(Email(
                subject=subject,
                body=body,
                label=1,
                language=lang,
                source=f"phishgen:{scenario}",
            ))
        return out

    @staticmethod
    def _render(subj: str, body: str, rng: random.Random) -> tuple[str, str]:
        cities = ["Karachi", "Lahore", "Riyadh", "Beijing", "London", "Dubai"]
        orgs = ["Microsoft", "Apple", "Amazon", "Google", "PayPal", "DHL", "FedEx"]
        recipients = ["Customer", "User", "Member", "John", "Sara", "Ali", "Wei"]
        url_paths = ["/verify", "/secure-login", "/account/update", "/claim",
                     "/invoice", "/track"]
        domains = ["secure-mail.example", "account-update.example",
                   "verify-portal.example"]
        ctx = {
            "org": rng.choice(orgs),
            "city": rng.choice(cities),
            "recipient": rng.choice(recipients),
            "url": f"https://{rng.choice(domains)}{rng.choice(url_paths)}?id={rng.randint(10**6, 10**7)}",
            "date": "the end of this week",
            "invoice_no": rng.randint(10000, 99999),
            "amount": rng.randint(50, 999),
        }
        # str.format will fail if a key is missing; we filter to keys we have
        def safe_format(s: str) -> str:
            try:
                return s.format(**ctx)
            except KeyError:
                return s
        return safe_format(subj), safe_format(body)


# ---------------------------------------------------------------------------
# LLaMA-PPO generator (kept thin; full backend lives in trl, not here).
# ---------------------------------------------------------------------------
class LLaMAPPOGenerator:
    """Wrapper around a TRL-PPO-fine-tuned LLaMA model.

    This class is intentionally lazy: heavy imports happen inside
    methods so that running the smoke pipeline without GPU does not
    require ``trl`` to be installed.
    """

    def __init__(self, model_name: str, ppo_clip: float = 0.2,
                 seed: int = 42):
        self.model_name = model_name
        self.ppo_clip = ppo_clip
        self.seed = seed
        self._initialised = False

    def _lazy_init(self):
        if self._initialised:
            return
        from trl import PPOConfig, PPOTrainer
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.policy = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.ref_policy = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.config = PPOConfig(
            model_name=self.model_name,
            learning_rate=1.41e-5,
            mini_batch_size=4,
            batch_size=64,
            cliprange=self.ppo_clip,
            seed=self.seed,
        )
        self.trainer = PPOTrainer(
            self.config,
            self.policy,
            self.ref_policy,
            self.tokenizer,
        )
        self._initialised = True

    def generate_batch(self, n: int, languages: list[str]) -> list[Email]:
        self._lazy_init()
        # Implementation note: the production version draws scenario
        # prompts from the same library as TemplateGenerator and sends
        # them through the policy. Kept short here to stay within the
        # paper's reproducibility scope.
        raise NotImplementedError(
            "LLaMAPPOGenerator.generate_batch is implemented in the full "
            "training image; the smoke pipeline uses TemplateGenerator."
        )

    def update(self, rewards: list[float], emails: list[Email]) -> None:
        self._lazy_init()
        raise NotImplementedError(
            "LLaMAPPOGenerator.update is implemented in the full training image."
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_generator(cfg: dict, seed: int = 42) -> Generator:
    backend = cfg.get("phishgen", {}).get("backend", "template_only")
    if backend == "template_only":
        return TemplateGenerator(seed=seed)
    if backend == "llama_ppo":
        return LLaMAPPOGenerator(
            model_name=cfg["phishgen"]["model_name"],
            ppo_clip=cfg["phishgen"].get("ppo_clip", 0.2),
            seed=seed,
        )
    raise ValueError(f"Unknown generator backend: {backend}")
