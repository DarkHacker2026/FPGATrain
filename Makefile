# SPDX-License-Identifier: Apache-2.0
PYTHON ?= python

.PHONY: help install lint test cocotb verify check-specs check-docs check-licenses check-rtl-sync fusesoc-check build-pkg clean

help:
	@echo "FPGATrain developer targets:"
	@echo "  install        Install package in editable dev mode"
	@echo "  lint           Run ruff and Verilator lint"
	@echo "  test           Run pytest suite"
	@echo "  cocotb         Run cocotb verification suites under Verilator"
	@echo "  verify         Run lint, pytest, cocotb, and spec/doc/license checks"
	@echo "  check-specs    Validate fixed-point spec and LFSR polynomials"
	@echo "  check-docs     Validate documentation links and required tables"
	@echo "  check-licenses Validate LICENSE files and SPDX headers"
	@echo "  fusesoc-check  Register FuseSoC library and inspect core"
	@echo "  build-pkg      Build sdist and wheel"
	@echo "  clean          Remove build and simulation artifacts"

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check .
	bash scripts/run_verilator_lint.sh

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q

cocotb:
	PYTHONPATH=src $(PYTHON) scripts/run_cocotb.py --sim verilator --all

verify: lint test cocotb check-specs check-docs check-licenses check-rtl-sync

check-rtl-sync:
	$(PYTHON) scripts/sync_rtl.py --check

check-specs:
	$(PYTHON) scripts/check_fixed_point_spec.py
	$(PYTHON) scripts/check_lfsr_polynomial.py

check-docs:
	$(PYTHON) scripts/check_docs.py

check-licenses:
	$(PYTHON) scripts/check_licenses.py

fusesoc-check:
	fusesoc library add fpgatrain . || true
	fusesoc core show fpgatrain:lib:ft_cores

build-pkg:
	$(PYTHON) -m build

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache sim_build obj_dir
