PYTHON ?= .venv/bin/python
DATA_DIR ?= data
CONFIG ?= configs/default.yaml
LOCKED_DIR ?= runs/locked

.PHONY: audit pilot test develop freeze evaluate report demo reproduce clean-runs

audit:
	$(PYTHON) 01_audit_pilot/run_audit_pilot.py --data $(DATA_DIR) --mode audit

pilot:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) 01_audit_pilot/run_audit_pilot.py --data $(DATA_DIR) --mode both

test:
	$(PYTHON) -m unittest discover -s starter -v
	$(PYTHON) -m pytest -q tests 2>/dev/null || $(PYTHON) -m unittest discover -s tests -v

develop:
	$(PYTHON) 02_shared_tracker/run_tracker_dev.py --data $(DATA_DIR) --config $(CONFIG)
	$(PYTHON) 03_equal_budget_replay/run_baselines_dev.py --data $(DATA_DIR) --config $(CONFIG)
	$(PYTHON) 04_learned_scheduler/run_train_dev.py --data $(DATA_DIR) --config $(CONFIG)

freeze:
	$(PYTHON) 04_learned_scheduler/freeze_manifest.py --config $(CONFIG) --out $(LOCKED_DIR)

evaluate:
	$(PYTHON) 04_learned_scheduler/run_locked_eval.py --data $(DATA_DIR) --locked $(LOCKED_DIR)

report:
	$(PYTHON) 05_figures_audit/generate_figures.py --data $(DATA_DIR) --locked $(LOCKED_DIR)

demo:
	$(PYTHON) 06_media_replay/render_replay.py --data $(DATA_DIR) --locked $(LOCKED_DIR)

reproduce: test evaluate report demo
