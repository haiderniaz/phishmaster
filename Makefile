PYTHON ?= python
DATA   ?= data
RUNS   ?= runs

.PHONY: all smoke prepare train eval profile clean

all: prepare train-headline eval-headline profile-headline

smoke: prepare train-smoke eval-smoke

prepare:
	$(PYTHON) scripts/prepare_data.py --out $(DATA)

train-headline:
	$(PYTHON) scripts/train_dacl.py --config configs/default.yaml \
	    --data $(DATA) --out $(RUNS)/headline

train-smoke:
	$(PYTHON) scripts/train_dacl.py --config configs/smoke.yaml \
	    --data $(DATA) --out $(RUNS)/smoke

eval-headline:
	$(PYTHON) scripts/eval_protocols.py \
	    --checkpoint $(RUNS)/headline/phishguard.pt \
	    --data $(DATA) --out $(RUNS)/headline

eval-smoke:
	$(PYTHON) scripts/eval_protocols.py \
	    --checkpoint $(RUNS)/smoke/phishguard.pt \
	    --data $(DATA) --out $(RUNS)/smoke

profile-headline:
	$(PYTHON) scripts/profile_latency.py \
	    --checkpoint $(RUNS)/headline/phishguard.pt \
	    --out $(RUNS)/headline/latency.csv

clean:
	rm -rf $(RUNS)/*
