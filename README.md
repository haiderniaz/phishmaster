# DACL: Dual-Agent Competitive Learning for Phishing Detection

Reference implementation for the paper *"Adversarial Intelligence for
Phishing Defence: A Dual-Agent Competitive Learning Framework for
LLM-Generated Phishing Email Detection"* (Mazhar & Niaz, FAST NUCES,
2026).

## What this gives you

- A working PhishGuard detector (`distilbert-base-multilingual-cased`).
- A template-based PhishGen generator that runs without GPU
  (`phishgen.TemplateGenerator`), plus an optional LLaMA-backed
  generator (`phishgen.LLaMAPPOGenerator`) for full reproduction.
- The competitive training loop (`dacl.loop`) implementing
  Algorithm 1 of the paper.
- All five evaluation protocols (TS1–TS5) plus the multilingual,
  adversarial, and latency protocols.
- A one-command reproduction pipeline:
  ```
  make all      # full run (~18h on 2x A100, headline numbers)
  make smoke    # smoke run (~25 min on a single GPU or CPU)
  ```

## Directory layout

```
code/
├── dacl/                  # framework package
│   ├── data.py            # corpus loading and synthesis
│   ├── phishguard.py      # DistilBERT detector
│   ├── phishgen.py        # generator (template + optional LLaMA-PPO)
│   ├── loop.py            # competitive training loop
│   ├── evaluate.py        # TS1–TS5, ML, ADV, LAT protocols
│   ├── spam_assassin.py   # SpamAssassin client wrapper
│   ├── tiers.py           # confidence-tier escalation logic
│   └── utils.py           # seeding, metrics, IO helpers
├── scripts/
│   ├── prepare_data.py    # download + cache public corpora
│   ├── train_dacl.py      # main training entry point
│   ├── eval_protocols.py  # run all evaluation protocols
│   └── profile_latency.py # measure fog-tier latency
├── configs/
│   ├── default.yaml       # full headline configuration
│   └── smoke.yaml         # 200-email rollout smoke configuration
├── requirements.txt
├── Dockerfile
└── Makefile
```

## Quickstart

```bash
pip install -r requirements.txt
python scripts/prepare_data.py             # ~5 min
python scripts/train_dacl.py --config configs/smoke.yaml
python scripts/eval_protocols.py --checkpoint runs/smoke/phishguard.pt
```

The smoke configuration runs PhishGen as a template-based generator
and PhishGuard for 5 epochs, producing the qualitative behaviour from
Section 5 of the paper.

## Reproducing the headline numbers

```bash
docker build -t dacl .
docker run --gpus all -v $(pwd)/data:/workspace/data \
                      -v $(pwd)/runs:/workspace/runs \
                      dacl make all
```

CSV files for every figure and table land under `runs/headline/csv/`.

## Datasets

Public sources are downloaded automatically:

| Source                      | Role                | Size       |
|-----------------------------|---------------------|------------|
| Enron                       | Legitimate email    | 30,000     |
| SpamAssassin public corpus  | Legit/spam mix      | 9,349      |
| IWSPA-AP 2018               | Phishing            | 4,082      |
| Phish-Master TS1 release    | LLM phish           | 2,000      |

The Nsfocus TS5 sample (1,500 emails) is distributed by the authors of
the base paper [Han et al. 2025] and is **not** redistributed here.
Place it under `data/raw/nsfocus_ts5.jsonl` to enable TS5 evaluation.

The released DACL-PhishCorpus-v1 (10,000 multilingual generated
samples) is downloaded from the project release page on first use.

## Citation

If you use this code, please cite:

```bibtex
@article{mazhar2026dacl,
  title  = {Adversarial Intelligence for Phishing Defence: A Dual-Agent
            Competitive Learning Framework for LLM-Generated Phishing
            Email Detection},
  author = {Mazhar, Abdullah and Niaz, Haider},
  year   = {2026},
  note   = {FAST NUCES, Advanced Cybersecurity course report},
}
```

and the base paper:

```bibtex
@article{han2025phishmaster,
  title   = {Phish-Master: Leveraging LLMs for Advanced Phishing Email
             Generation and Detection},
  author  = {Han, Weihao and Zhu, Jie and Zhang, Chunhui and Zhang, Zhuo
             and Mei, Ying and Wang, Lei},
  journal = {Applied Sciences},
  volume  = {15},
  number  = {22},
  pages   = {12203},
  year    = {2025},
  doi     = {10.3390/app152212203}
}
```

## Ethics

PhishGen is intended for research environments only. The repository
ships with `outbound_smtp = false` enforced and a toxicity penalty
that discourages threats, doxxing, and slurs. Do not use this code to
send phishing to real recipients.

## License

MIT (code) + CC-BY-4.0 (DACL-PhishCorpus-v1 dataset).
