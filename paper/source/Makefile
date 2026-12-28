PYTHON ?= python3
LATEXMK ?= latexmk

.PHONY: all check test regenerate
all: check
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex

check:
	$(PYTHON) -B tools/verify_numbers.py

test:
	$(PYTHON) -B -m unittest discover -s tools -p 'test_*.py' -v

regenerate:
	$(PYTHON) -B tools/make_overview.py
	$(PYTHON) -B tools/make_timing.py
	$(PYTHON) -B tools/make_timing_sizes.py
	$(PYTHON) -B tools/make_early_fall.py
	$(PYTHON) -B tools/make_omission.py
	$(PYTHON) -B tools/make_midpoint.py
	$(PYTHON) -B tools/make_selection.py
	$(PYTHON) -B tools/make_own_components.py
	$(PYTHON) -B tools/make_tables.py
	$(MAKE) check
