"""Synthesize small legit + phish corpora for the smoke pipeline.

The repository smoke pipeline does not require Enron/IWSPA/Phish-Master
distributions to be present; this script writes plausible JSONL files
directly into ``data/cache/`` so the full train/eval flow can run on a
laptop without GPU and without internet.

The generated corpora are intentionally distinct from the
``TemplateGenerator`` distribution that PhishGen uses during training,
so PhishGuard has a non-trivial signal to learn.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from dacl.utils import write_jsonl


# ---------------------------------------------------------------------------
# Legitimate email templates (calm, business-style, no phishing markers).
# ---------------------------------------------------------------------------
LEGIT_SUBJECTS = [
    "Re: project status update",
    "Notes from today's standup",
    "Calendar: design review on Thursday",
    "Q3 budget draft attached",
    "Welcome to the new starter onboarding doc",
    "Lunch tomorrow?",
    "Pull request review needed",
    "Meeting minutes - leadership sync",
    "Travel itinerary for the conference",
    "Updated style guide attached",
    "Vacation coverage plan",
    "Reminder: training session on Friday",
    "Your subscription renewal confirmation",
    "Internal newsletter - November",
    "Re: question about the migration plan",
]

LEGIT_BODIES = [
    "Hi {name},\n\nJust circling back on the status update. The team has\n"
    "made good progress on the migration and we expect to finish by\n"
    "end of next week. Let me know if you want a written summary.\n\n"
    "Thanks,\n{sender}",

    "Hello,\n\nPlease find attached the draft document we discussed in\n"
    "this morning's meeting. I'd appreciate your comments by Friday.\n\n"
    "Regards,\n{sender}",

    "Team,\n\nQuick reminder that the design review is scheduled for\n"
    "Thursday at 2pm in the main conference room. Slides will be\n"
    "shared a day in advance.\n\n{sender}",

    "Hey {name},\n\nAre you free to grab lunch tomorrow? Was thinking\n"
    "the cafe across from the office around 12:30. Let me know.\n\n"
    "Cheers,\n{sender}",

    "Hi all,\n\nThe weekly summary is below:\n  - Backend: query latency\n"
    "    p99 dropped to 38ms after the index change.\n  - Frontend:\n"
    "    new dashboard shipped to staging.\n  - Ops: incident review\n"
    "    scheduled for Monday.\n\nBest,\n{sender}",

    "Dear team,\n\nAs discussed, I've drafted the proposal and shared it\n"
    "in the project folder. Comments welcome by EOD Wednesday.\n\n"
    "Thanks,\n{sender}",

    "Hello {name},\n\nThanks for the call earlier. I'll send the meeting\n"
    "notes shortly and will follow up next week with the next steps.\n\n"
    "Best regards,\n{sender}",

    "Hi,\n\nThe monthly newsletter has been published on the intranet.\n"
    "It includes an update from leadership and the upcoming events\n"
    "calendar.\n\n{sender}",
]


# ---------------------------------------------------------------------------
# Phishing email templates that are *different* in style from PhishGen's
# template generator; meant to look like older social-engineering style
# (IWSPA-AP / Phish-Master TS1 distribution).
# ---------------------------------------------------------------------------
PHISH_SUBJECTS_HIST = [
    "Mailbox storage exceeded - action required",
    "Unusual sign-in attempt blocked",
    "Your account has been temporarily limited",
    "ACTION REQUIRED: Verify your identity",
    "Tax refund pending - confirm details",
    "Document shared with you",
    "Re: Outstanding invoice - payment overdue",
    "Office365 password expires today",
    "Your package could not be delivered",
    "Confirmation required: new device sign-in",
]

PHISH_BODIES_HIST = [
    "Dear user,\n\nYour mailbox has exceeded the storage quota. To avoid\n"
    "disruption you must validate your account within 24 hours.\n"
    "Click the link below to keep your account active:\n"
    "http://mailbox-quota-update.example/login?u={uid}\n\n"
    "IT Helpdesk",

    "Dear customer,\n\nWe noticed a sign-in to your account from an\n"
    "unrecognized device. If this was not you, secure your account now\n"
    "by following: http://account-protect.example/secure?id={uid}\n\n"
    "Failure to act will lead to temporary suspension.",

    "Hello,\n\nA shared document has been sent to you. To view it\n"
    "please authenticate at: https://docs-share.example/view/{uid}\n\n"
    "This document will be available for 24 hours only.",

    "VERIFY ACCOUNT NOW\n\nUnusual activity detected. Verify ownership\n"
    "of the account by clicking http://verify-now.example/u/{uid}\n"
    "within 12 hours or the account will be locked permanently.\n\n"
    "Security Operations",

    "Dear taxpayer,\n\nAfter the last annual calculations of your fiscal\n"
    "activity, we have determined that you are eligible to receive a tax\n"
    "refund of $429.50. Please confirm your account details at\n"
    "http://tax-refund-portal.example/claim?ref={uid}",

    "Hi,\n\nYour Office365 password is set to expire today. To continue\n"
    "receiving email please update your password at\n"
    "http://password-update.example/365?u={uid}",

    "Hello,\n\nOur courier could not deliver your package because the\n"
    "address details are incomplete. Please update your address at\n"
    "http://delivery-update.example/track/{uid} so we can re-attempt.",

    "Dear customer,\n\nInvoice #{uid} for $1,247.30 is overdue. Please\n"
    "settle the outstanding amount by following the secure payment link\n"
    "at http://billing-portal.example/inv/{uid}",
]


# ---------------------------------------------------------------------------
# Phish-Master TS1 style: cleaner, LLM-flavoured phrasing.
# ---------------------------------------------------------------------------
PHISH_SUBJECTS_TS1 = [
    "Important: Re-authentication required for continued access",
    "Reminder: review your recent device activity",
    "Notification: payment receipt available for download",
    "Update from IT: scheduled maintenance and re-verification",
    "Alert: a new sign-in to your enterprise workspace",
]

PHISH_BODIES_TS1 = [
    "Hello {name},\n\nAs part of our ongoing effort to improve account\n"
    "security, all enterprise users are required to re-authenticate.\n"
    "Please complete the re-authentication at\n"
    "https://identity-portal.example/auth/{uid} before {date}.\n\n"
    "If you have any concerns please reach out to IT support.\n\n"
    "Best regards,\nEnterprise IT",

    "Hi {name},\n\nWe noticed a sign-in to your workspace from a device\n"
    "that we have not seen before. If this was you, no action is needed.\n"
    "Otherwise, please review your recent device activity at\n"
    "https://workspace-security.example/devices/{uid} and revoke the\n"
    "session if you do not recognise it.\n\n"
    "Thank you,\nWorkspace Security",

    "Dear {name},\n\nA receipt for your most recent payment is now\n"
    "available. Please download a copy of the receipt for your records\n"
    "from https://billing-portal.example/receipt/{uid}\n\n"
    "Thank you,\nBilling Team",
]


def _render(template: str, rng: random.Random, name_pool, sender_pool) -> str:
    return template.format(
        name=rng.choice(name_pool),
        sender=rng.choice(sender_pool),
        uid=rng.randint(10**6, 10**8),
        date="next Friday",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--n-legit", default=600, type=int)
    ap.add_argument("--n-iwspa", default=300, type=int)
    ap.add_argument("--n-ts1",   default=200, type=int)
    ap.add_argument("--seed",    default=42, type=int)
    args = ap.parse_args()

    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    names = ["Sara", "Ali", "Wei", "Anna", "Tomas", "Maya", "Liam", "Chen", "Hassan"]
    senders = ["Alex", "Priya", "Ravi", "Maria", "Yusuf", "Lin"]

    # --- legit ---
    legit_items = []
    for _ in range(args.n_legit):
        legit_items.append({
            "subject": rng.choice(LEGIT_SUBJECTS),
            "body":    _render(rng.choice(LEGIT_BODIES), rng, names, senders),
            "language": "en",
        })
    write_jsonl(cache / "enron_legit.jsonl", legit_items)

    # --- IWSPA-style phish ---
    iwspa_items = []
    for _ in range(args.n_iwspa):
        iwspa_items.append({
            "subject": rng.choice(PHISH_SUBJECTS_HIST),
            "body":    _render(rng.choice(PHISH_BODIES_HIST), rng, names, senders),
            "language": "en",
        })
    write_jsonl(cache / "iwspa_phish.jsonl", iwspa_items)

    # --- Phish-Master TS1 style ---
    ts1_items = []
    for _ in range(args.n_ts1):
        ts1_items.append({
            "subject": rng.choice(PHISH_SUBJECTS_TS1),
            "body":    _render(rng.choice(PHISH_BODIES_TS1), rng, names, senders),
            "language": "en",
        })
    write_jsonl(cache / "phishmaster_ts1.jsonl", ts1_items)

    print(f"Wrote {len(legit_items)} legit, {len(iwspa_items)} iwspa, "
          f"{len(ts1_items)} ts1 to {cache}")


if __name__ == "__main__":
    main()
