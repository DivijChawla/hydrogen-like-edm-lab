PYTHONPATH_ENV=PYTHONPATH=hydrogen_edm
MPL_ENV=MPLCONFIGDIR=/tmp/matplotlib-cache
PY=python3
OUT_DIR=outputs
FIG_DIR=paper/figs

.PHONY: all figures validations scans paper-check pdf-report view pages view-pages novelty-hunt novelty-stress novelty-operator-robustness novelty-operator-rmsmatch-control effective-radius-collapse claim-brief dirac-sps-pilot dirac-sps-crossover many-electron-demo uncertainty-budget independent-crosscheck relativistic-ablation manybody-surrogate-ablation inference-blind-audit novelty-dossier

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

pages: all independent-crosscheck relativistic-ablation manybody-surrogate-ablation inference-blind-audit dirac-sps-crossover
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/build_pages.py --project-root . --docs-dir docs

view-pages: pages
	open docs/index.html

novelty-hunt:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt
	cp outputs/novelty_hunt/figs/breakdown_heatmap.png paper/figs/novelty_breakdown_heatmap.png
	cp outputs/novelty_hunt/figs/method_gap_vs_g.png paper/figs/novelty_method_gap_vs_g.png
	cp outputs/novelty_hunt/figs/exponent_threshold_stability.png paper/figs/novelty_exponent_threshold_stability.png

novelty-stress: novelty-hunt
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt_focused --z-values 1,2,3,4,5,6,8,10,12,14,16 --nmax-values 14 --sigma-values 0.04,0.05,0.06,0.08,0.10,0.12,0.16,0.20,0.26,0.35,0.50 --g-num 71 --bootstrap 800
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt_focused_stable --z-values 1,2,3,4,5,6,8,10,12,14,16 --nmax-values 14 --sigma-values 0.06,0.08,0.10,0.12,0.16,0.20,0.26,0.35,0.50 --g-num 81 --bootstrap 800
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt_focused_fineg --z-values 1,2,3,4,5,6,8,10,12,14,16 --nmax-values 14 --sigma-values 0.06,0.08,0.10,0.12,0.16,0.20,0.26,0.35,0.50 --g-num 201 --bootstrap 600
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt_slice --z-values 1,2,3,4,6,8,10,12 --nmax-values 14 --sigma-values 0.06,0.08,0.12,0.20,0.35 --g-num 61 --bootstrap 800
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_compare_runs.py --project-root .
	cp outputs/novelty_hunt/figs/scan_design_exponent_comparison.png paper/figs/novelty_scan_design_exponent_comparison.png

novelty-operator-robustness:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt_gaussian --pt-profile gaussian
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt_yukawa --pt-profile yukawa
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_profile_compare.py --project-root .
	cp outputs/novelty_operator_robustness/figs/z_exponent_by_profile.png paper/figs/novelty_operator_profile_comparison.png

novelty-operator-rmsmatch-control:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt_gaussian --pt-profile gaussian
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_hunt.py --output-dir outputs/novelty_hunt_yukawa_rmsmatch --pt-profile yukawa --sigma-values 0.021213,0.028284,0.042426,0.070711,0.123744 --sigma-ref 0.070711
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/novelty_profile_compare.py --project-root . --gaussian-dir outputs/novelty_hunt_gaussian --yukawa-dir outputs/novelty_hunt_yukawa_rmsmatch --output-dir outputs/novelty_operator_robustness_rmsmatch
	cp outputs/novelty_operator_robustness_rmsmatch/figs/z_exponent_by_profile.png paper/figs/novelty_operator_profile_comparison_rmsmatch.png

effective-radius-collapse:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/effective_radius_collapse.py --project-root . --output-dir outputs/effective_radius_collapse
	cp outputs/effective_radius_collapse/figs/effective_radius_collapse_mismatch.png paper/figs/effective_radius_collapse_mismatch.png
	cp outputs/effective_radius_collapse/figs/effective_radius_collapse_ratio_by_z.png paper/figs/effective_radius_collapse_ratio_by_z.png

dirac-sps-pilot:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_novelty.py --output-dir outputs/dirac_sps_novelty
	cp outputs/dirac_sps_novelty/figs/dirac_breakdown_heatmap.png paper/figs/dirac_sps_breakdown_heatmap.png
	cp outputs/dirac_sps_novelty/figs/dirac_method_gap_vs_cs.png paper/figs/dirac_sps_method_gap_vs_cs.png
	cp outputs/dirac_sps_novelty/figs/dirac_exponent_threshold_stability.png paper/figs/dirac_sps_exponent_threshold_stability.png

dirac-sps-crossover:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_novelty.py --output-dir outputs/dirac_sps_crossover_transition --z-values 10,12,14,16,18,20,22,24,26,28,30 --nmax-values 4,5,6 --sigma-values 0.08,0.12,0.20,0.35 --c-min-log10 -9 --c-max-log10 0.5 --c-num 81 --gap-threshold 1e-5 --threshold-grid 1e-6,3e-6,1e-5,3e-5,1e-4 --bootstrap 600 --nmax-ref 6 --sigma-ref 0.20
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_crossover.py --full-scan outputs/dirac_sps_crossover_transition/full_scan.csv --output-dir outputs/dirac_sps_crossover_claim --thresholds 1e-5,3e-5 --window-size 4 --bootstrap 400
	cp outputs/dirac_sps_crossover_claim/figs/dirac_sps_transition_sliding.png paper/figs/dirac_sps_transition_sliding.png

many-electron-demo:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/many_electron_demo.py --output-dir outputs/many_electron_demo
	cp outputs/many_electron_demo/figs/many_electron_totals_vs_Z.png paper/figs/many_electron_totals_vs_Z.png
	cp outputs/many_electron_demo/figs/many_electron_sodium_shell_decomposition.png paper/figs/many_electron_sodium_shell_decomposition.png

uncertainty-budget:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/uncertainty_budget.py --project-root .

independent-crosscheck:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/independent_crosscheck.py --output-dir outputs/independent_crosscheck
	cp outputs/independent_crosscheck/figs/fd_alpha_cumulative.png paper/figs/fd_alpha_cumulative.png

relativistic-ablation:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/relativistic_ablation.py --output-dir outputs/relativistic_ablation
	cp outputs/relativistic_ablation/figs/relativistic_energy_mae_vs_z.png paper/figs/relativistic_energy_mae_vs_z.png
	cp outputs/relativistic_ablation/figs/relativistic_2p_split_vs_z.png paper/figs/relativistic_2p_split_vs_z.png
	cp outputs/relativistic_ablation/figs/relativistic_sps_small_component_ablation.png paper/figs/relativistic_sps_small_component_ablation.png

manybody-surrogate-ablation:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/manybody_surrogate_ablation.py --output-dir outputs/manybody_surrogate_ablation
	cp outputs/manybody_surrogate_ablation/figs/manybody_surrogate_layers_vs_z.png paper/figs/manybody_surrogate_layers_vs_z.png
	cp outputs/manybody_surrogate_ablation/figs/manybody_surrogate_relative_increments.png paper/figs/manybody_surrogate_relative_increments.png

inference-blind-audit:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/inference_blind_audit.py --output-dir outputs/inference_blind_audit
	cp outputs/inference_blind_audit/figs/inference_blind_true_vs_est.png paper/figs/inference_blind_true_vs_est.png
	cp outputs/inference_blind_audit/figs/inference_blind_pull_hist.png paper/figs/inference_blind_pull_hist.png

novelty-dossier: validations novelty-operator-robustness novelty-operator-rmsmatch-control effective-radius-collapse dirac-sps-pilot dirac-sps-crossover many-electron-demo uncertainty-budget independent-crosscheck relativistic-ablation manybody-surrogate-ablation inference-blind-audit
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/build_novelty_dossier.py --project-root .

claim-brief: novelty-dossier
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/build_claim_brief.py --project-root . --output-dir outputs/claim_brief
