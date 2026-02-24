PYTHONPATH_ENV=PYTHONPATH=hydrogen_edm
MPL_ENV=MPLCONFIGDIR=/tmp/matplotlib-cache
PY=python3
OUT_DIR=outputs
FIG_DIR=paper/figs

.PHONY: all figures validations scans paper-check pdf-report view pages view-pages

all: figures validations scans paper-check pdf-report

figures:
	mkdir -p $(OUT_DIR)
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli make-figures --output-dir $(FIG_DIR) --output $(OUT_DIR)/figures.json

validations:
	mkdir -p $(OUT_DIR)
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/run_validations.py --output $(OUT_DIR)/validation.json

scans:
	mkdir -p $(OUT_DIR)
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli scan --n-max-list 4,6,8,10,12,14 --g-pt 5e-4 --sigma 0.35 --output $(OUT_DIR)/pt_basis_scan.csv

paper-check:
	test -f paper/report.md
	@echo "paper/report.md present"

pdf-report:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/build_pdf_report.py --project-root . --output paper/report.pdf

view: all
	open paper/figs/stark_validation.png
	open paper/figs/pt_convergence.png
	open paper/figs/scaling_z_and_coupling.png
	open paper/report.md
	open paper/report.pdf

pages: all
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/build_pages.py --project-root . --docs-dir docs

view-pages: pages
	open docs/index.html
