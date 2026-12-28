PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: reproduce verify test check paper

reproduce:
	$(PYTHON) src/analysis/pilot_controls_analysis.py
	$(PYTHON) src/analysis/rank_diagnostics.py
	$(PYTHON) src/analysis/component_types.py
	$(PYTHON) src/analysis/midpoint_change.py
	$(PYTHON) src/analysis/column_groups.py
	$(PYTHON) src/analysis/head_entry.py
	$(PYTHON) src/analysis/norm_split.py
	$(PYTHON) src/analysis/common_steps.py
	$(PYTHON) src/analysis/after_top.py
	$(PYTHON) src/analysis/matched_points.py
	$(PYTHON) src/analysis/spectral_summaries.py
	$(PYTHON) src/analysis/selection_controls.py
	$(PYTHON) src/analysis/early_mlps.py
	$(PYTHON) src/analysis/prompt_batches.py

verify:
	$(PYTHON) src/analysis/verify_paper.py

test:
	$(PYTHON) -m unittest discover -s src/tests -v
	$(MAKE) -C paper/source check test

check: test reproduce verify

paper:
	$(MAKE) -C paper/source
