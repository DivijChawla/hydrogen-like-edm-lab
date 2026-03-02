PYTHONPATH_ENV=PYTHONPATH=hydrogen_edm
MPL_ENV=MPLCONFIGDIR=/tmp/matplotlib-cache
PY=python3
OUT_DIR=outputs
FIG_DIR=paper/figs

.PHONY: all figures validations scans paper-check pdf-report view pages view-pages novelty-hunt novelty-stress novelty-operator-robustness novelty-operator-rmsmatch-control effective-radius-collapse claim-brief dirac-sps-pilot dirac-sps-upgraded dirac-sps-crossover dirac-profile-phase-audit dirac-profile-phase-audit-rmsmatch many-electron-demo uncertainty-budget independent-crosscheck relativistic-ablation manybody-surrogate-ablation inference-blind-audit novelty-dossier prl-dhf prl-coeff-scan prl-uq prl-fit prl-fit-ladder prl-compare prl-compare-de prl-compare-de-only prl-sota-audit prl-exclusion prl-calibration prl-correlation prl-robustness prl-sensitivity prl-feasibility prl-defensibility prl-independent-gls prl-forecast prl-forecast-dual prl-program-requirement prl-hard-gate prl-gate prl-claim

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

dirac-sps-upgraded:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_novelty.py --output-dir outputs/dirac_sps_novelty
	cp outputs/dirac_sps_novelty/figs/dirac_breakdown_heatmap.png paper/figs/dirac_sps_breakdown_heatmap.png
	cp outputs/dirac_sps_novelty/figs/dirac_method_gap_vs_cs.png paper/figs/dirac_sps_method_gap_vs_cs.png
	cp outputs/dirac_sps_novelty/figs/dirac_exponent_threshold_stability.png paper/figs/dirac_sps_exponent_threshold_stability.png

dirac-sps-crossover:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_novelty.py --output-dir outputs/dirac_sps_crossover_transition --z-values 10,12,14,16,18,20,22,24,26,28,30 --nmax-values 4,5,6 --sigma-values 0.08,0.12,0.20,0.35 --c-min-log10 -9 --c-max-log10 0.5 --c-num 81 --gap-threshold 1e-5 --threshold-grid 1e-6,3e-6,1e-5,3e-5,1e-4 --bootstrap 600 --nmax-ref 6 --sigma-ref 0.20
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_crossover.py --full-scan outputs/dirac_sps_crossover_transition/full_scan.csv --output-dir outputs/dirac_sps_crossover_claim --thresholds 1e-5,3e-5 --window-size 4 --bootstrap 400
	cp outputs/dirac_sps_crossover_claim/figs/dirac_sps_transition_sliding.png paper/figs/dirac_sps_transition_sliding.png

dirac-profile-phase-audit:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_novelty.py --output-dir outputs/dirac_sps_novelty_upgraded_broad_n468_gaussian --z-values 10,20,30,40,50,60,70 --nmax-values 4,6,8 --sigma-values 0.03,0.05,0.08,0.12,0.20,0.35 --c-min-log10 -8 --c-max-log10 0 --c-num 33 --nuclear-profile gaussian --gap-threshold 1e-5 --threshold-grid 1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3 --bootstrap 250 --nmax-ref 8 --sigma-ref 0.12
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_novelty.py --output-dir outputs/dirac_sps_novelty_upgraded_broad_n468_yukawa --z-values 10,20,30,40,50,60,70 --nmax-values 4,6,8 --sigma-values 0.03,0.05,0.08,0.12,0.20,0.35 --c-min-log10 -8 --c-max-log10 0 --c-num 33 --nuclear-profile yukawa --gap-threshold 1e-5 --threshold-grid 1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3 --bootstrap 250 --nmax-ref 8 --sigma-ref 0.12
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_profile_phase_audit.py --project-root . --run-dirs outputs/dirac_sps_novelty_upgraded_broad_n468_gaussian,outputs/dirac_sps_novelty_upgraded_broad_n468_yukawa --output-dir outputs/dirac_profile_phase_audit_upgraded_n468
	cp outputs/dirac_profile_phase_audit_upgraded_n468/figs/profile_phase_overview.png paper/figs/dirac_profile_phase_overview.png
	cp outputs/dirac_profile_phase_audit_upgraded_n468/figs/profile_threshold_curves.png paper/figs/dirac_profile_phase_threshold_curves.png

dirac-profile-phase-audit-rmsmatch:
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_novelty.py --output-dir outputs/dirac_sps_novelty_upgraded_broad_n468_gaussian --z-values 10,20,30,40,50,60,70 --nmax-values 4,6,8 --sigma-values 0.03,0.05,0.08,0.12,0.20,0.35 --c-min-log10 -8 --c-max-log10 0 --c-num 33 --nuclear-profile gaussian --gap-threshold 1e-5 --threshold-grid 1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3 --bootstrap 250 --nmax-ref 8 --sigma-ref 0.12
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_sps_novelty.py --output-dir outputs/dirac_sps_novelty_upgraded_broad_n468_yukawa_rmsmatch --z-values 10,20,30,40,50,60,70 --nmax-values 4,6,8 --sigma-values 0.010607,0.017678,0.028284,0.042426,0.070711,0.123744 --c-min-log10 -8 --c-max-log10 0 --c-num 33 --nuclear-profile yukawa --gap-threshold 1e-5 --threshold-grid 1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3 --bootstrap 250 --nmax-ref 8 --sigma-ref 0.042426
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/dirac_profile_phase_audit.py --project-root . --run-dirs outputs/dirac_sps_novelty_upgraded_broad_n468_gaussian,outputs/dirac_sps_novelty_upgraded_broad_n468_yukawa_rmsmatch --output-dir outputs/dirac_profile_phase_audit_upgraded_n468_rmsmatch
	cp outputs/dirac_profile_phase_audit_upgraded_n468_rmsmatch/figs/profile_phase_overview.png paper/figs/dirac_profile_phase_overview_rmsmatch.png
	cp outputs/dirac_profile_phase_audit_upgraded_n468_rmsmatch/figs/profile_threshold_curves.png paper/figs/dirac_profile_phase_threshold_curves_rmsmatch.png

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

prl-dhf:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli dhf-benchmark --systems Cs,Tl,Fr --n-max-list 4,6,8 --nuclear-model-list fermi,gaussian --data-dir data/experiments --calibration-threshold 0.12 --sigma 0.12 --coeff-output outputs/prl_claim/dhf_coeffs.csv --output outputs/prl_claim/dhf_benchmark.json

prl-coeff-scan:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli cpv-coeff-scan --systems Cs,Tl,Fr --n-max-list 4,6,8 --nuclear-model-list fermi,gaussian --data-dir data/experiments --calibration-threshold 0.12 --sigma 0.12 --output outputs/prl_claim/coeff_scan.csv --summary outputs/prl_claim/coeff_scan_summary.json

prl-uq:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli uq-report --coeff-table outputs/prl_claim/coeff_scan.csv --output outputs/prl_claim/uq_report.json

prl-fit:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli global-fit --experiment-pattern data/literature/gaul_berger_2024_former_experiments.csv --covariance-table data/literature/gaul_berger_2024_covariance.csv --coeff-table outputs/prl_claim/coeff_scan.csv --nuclear-model fermi --n-max 8 --ci-level 0.95 --fit-mode joint --used-rows-output outputs/prl_claim/global_fit_rows.csv --output outputs/prl_claim/global_fit.json

prl-fit-ladder:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli global-fit --experiment-pattern data/literature/gaul_berger_2024_former_experiments.csv --covariance-table data/literature/gaul_berger_2024_covariance.csv --coeff-table outputs/prl_claim/coeff_scan.csv --nuclear-model fermi --n-max 8 --ci-level 0.95 --fit-mode joint --output outputs/prl_claim/global_fit_joint.json
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli global-fit --experiment-pattern data/literature/gaul_berger_2024_former_experiments.csv --covariance-table data/literature/gaul_berger_2024_covariance.csv --coeff-table outputs/prl_claim/coeff_scan.csv --nuclear-model fermi --n-max 8 --ci-level 0.95 --fit-mode cs-only --output outputs/prl_claim/global_fit_cs_only.json
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli global-fit --experiment-pattern data/literature/gaul_berger_2024_former_experiments.csv --covariance-table data/literature/gaul_berger_2024_covariance.csv --coeff-table outputs/prl_claim/coeff_scan.csv --nuclear-model fermi --n-max 8 --ci-level 0.95 --fit-mode de-only --output outputs/prl_claim/global_fit_de_only.json

prl-compare:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli literature-compare --fit-summary outputs/prl_claim/global_fit.json --prior-bounds data/literature/prior_bounds.csv --parameter C_S --fit-mode joint --output outputs/prl_claim/literature_compare.json

prl-compare-de:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli literature-compare --fit-summary outputs/prl_claim/global_fit.json --prior-bounds data/literature/prior_bounds.csv --parameter d_e --fit-mode joint --output outputs/prl_claim/literature_compare_de.json

prl-compare-de-only:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli literature-compare --fit-summary outputs/prl_claim/global_fit_de_only.json --prior-bounds data/literature/prior_bounds.csv --parameter d_e --fit-mode de-only --output outputs/prl_claim/literature_compare_de_only.json

prl-sota-audit:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli sota-audit --fit-summary outputs/prl_claim/global_fit.json --uq-summary outputs/prl_claim/uq_report.json --prior-bounds data/literature/prior_bounds.csv --parameter C_S --fit-mode joint --uq-policy auto --safety-factor 1.0 --output outputs/prl_claim/sota_audit_cs.json
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli sota-audit --fit-summary outputs/prl_claim/global_fit.json --uq-summary outputs/prl_claim/uq_report.json --prior-bounds data/literature/prior_bounds.csv --parameter d_e --fit-mode joint --uq-policy auto --safety-factor 1.0 --output outputs/prl_claim/sota_audit_de.json
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli sota-audit --fit-summary outputs/prl_claim/global_fit_de_only.json --uq-summary outputs/prl_claim/uq_report.json --prior-bounds data/literature/prior_bounds.csv --parameter d_e --fit-mode de-only --uq-policy auto --safety-factor 1.0 --output outputs/prl_claim/sota_audit_de_only.json

prl-exclusion:
	mkdir -p outputs/prl_claim paper/figs
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_exclusion_plot.py --fit-summary outputs/prl_claim/global_fit.json --prior-bounds data/literature/prior_bounds.csv --output-fig paper/figs/prl_exclusion_joint.png --output-json outputs/prl_claim/exclusion_plot_summary.json

prl-calibration:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_calibration_gate.py --experiments-csv data/literature/direct_edm_measurements.csv --prior-bounds-csv data/literature/prior_bounds.csv --map-csv data/literature/calibration_map.csv --rel-tolerance 0.20 --output-json outputs/prl_claim/calibration_gate.json --output-csv outputs/prl_claim/calibration_gate_detail.csv

prl-correlation:
	mkdir -p outputs/prl_claim/correlation_audit
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_correlation_audit.py --experiment-csv data/literature/direct_edm_measurements.csv --prior-csv data/literature/prior_bounds.csv --output-dir outputs/prl_claim/correlation_audit --ci-level 0.95

prl-robustness:
	mkdir -p outputs/prl_claim/robustness
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_robustness_checks.py --experiment-csv data/literature/gaul_berger_2024_former_experiments.csv --covariance-csv data/literature/gaul_berger_2024_covariance.csv --prior-bounds-csv data/literature/prior_bounds.csv --obs-prior-map-csv data/literature/obs_prior_map.csv --output-dir outputs/prl_claim/robustness --ci-level 0.95

prl-sensitivity:
	mkdir -p outputs/prl_claim/sensitivity/figs
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_sensitivity_matrix.py --loo-detail-csv outputs/prl_claim/robustness/loo_detail.csv --experiment-csv data/literature/gaul_berger_2024_former_experiments.csv --fit-mode de-only --output-csv outputs/prl_claim/sensitivity/sensitivity_table_de_only.csv --output-matrix-fig outputs/prl_claim/sensitivity/figs/sensitivity_matrix_de_only.png --output-bar-fig outputs/prl_claim/sensitivity/figs/sensitivity_bar_de_only.png --output-json outputs/prl_claim/sensitivity/sensitivity_summary_de_only.json

prl-feasibility:
	mkdir -p outputs/prl_claim/feasibility
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_feasibility_frontier.py --experiment-csv data/literature/gaul_berger_2024_former_experiments.csv --covariance-csv data/literature/gaul_berger_2024_covariance.csv --prior-bounds-csv data/literature/prior_bounds.csv --output-dir outputs/prl_claim/feasibility --ci-level 0.95 --min-subset-size 3 --strict-max-single-drop-inflation 1.25 --strict-min-single-drop-pass-rate 0.90 --strict-max-top-share 0.60 --strict-min-n-eff 3.0 --strict-min-delete2-pass-rate 0.80 --frontier-max-single-drop-inflation 2.05 --frontier-max-top-share 0.76 --frontier-min-n-eff 1.57

prl-defensibility:
	mkdir -p outputs/prl_claim/defensibility/figs
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_defensibility_audit.py --experiment-csv data/literature/gaul_berger_2024_former_experiments.csv --covariance-csv data/literature/gaul_berger_2024_covariance.csv --prior-bounds-csv data/literature/prior_bounds.csv --loo-detail-csv outputs/prl_claim/robustness/loo_detail.csv --correlation-summary-json outputs/prl_claim/correlation_audit/correlation_summary.json --output-dir outputs/prl_claim/defensibility --ci-level 0.95 --max-single-drop-inflation 1.25 --min-single-drop-pass-rate 0.90 --max-top-share 0.60 --min-n-eff 3.0 --min-delete2-pass-rate 0.80 --frontier-max-single-drop-inflation 2.05 --frontier-max-top-share 0.76 --frontier-min-n-eff 1.57

prl-independent-gls:
	mkdir -p outputs/prl_claim/independent_gls
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_independent_gls_audit.py --experiment-csv data/literature/gaul_berger_2024_former_experiments.csv --covariance-csv data/literature/gaul_berger_2024_covariance.csv --output-json outputs/prl_claim/independent_gls/independent_gls_summary.json --output-csv outputs/prl_claim/independent_gls/independent_gls_detail.csv --ci-level 0.95 --rel-tol 1e-10

prl-forecast:
	mkdir -p outputs/prl_claim/forecast
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_breakthrough_forecast.py --experiment-csv data/literature/gaul_berger_2024_former_experiments.csv --covariance-csv data/literature/gaul_berger_2024_covariance.csv --prior-bounds-csv data/literature/prior_bounds.csv --output-dir outputs/prl_claim/forecast --ci-level 0.95 --sigma-min 5e-31 --sigma-max 8e-30 --n-sigma 40 --max-single-drop-inflation 1.25 --max-top-share 0.60 --min-n-eff 3.0

prl-forecast-dual:
	mkdir -p outputs/prl_claim/forecast
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_dual_future_forecast.py --experiment-csv data/literature/gaul_berger_2024_former_experiments.csv --covariance-csv data/literature/gaul_berger_2024_covariance.csv --prior-bounds-csv data/literature/prior_bounds.csv --output-dir outputs/prl_claim/forecast --ci-level 0.95 --sigma-min 5e-31 --sigma-max 8e-30 --n-sigma 24 --max-single-drop-inflation 1.25 --max-top-share 0.60 --min-n-eff 3.0

prl-program-requirement:
	mkdir -p outputs/prl_claim/forecast
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_program_requirement.py --experiment-csv data/literature/gaul_berger_2024_former_experiments.csv --covariance-csv data/literature/gaul_berger_2024_covariance.csv --prior-bounds-csv data/literature/prior_bounds.csv --output-dir outputs/prl_claim/forecast --ci-level 0.95 --n-future-max 8 --sigma-min 5e-31 --sigma-max 8e-30 --n-sigma 30 --max-single-drop-inflation 1.25 --max-top-share 0.60 --min-n-eff 3.0

prl-hard-gate:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) scripts/prl_hard_claim_gate.py --compare-cs outputs/prl_claim/literature_compare.json --compare-de outputs/prl_claim/literature_compare_de.json --compare-de-only outputs/prl_claim/literature_compare_de_only.json --audit-cs outputs/prl_claim/sota_audit_cs.json --audit-de outputs/prl_claim/sota_audit_de.json --audit-de-only outputs/prl_claim/sota_audit_de_only.json --robustness outputs/prl_claim/robustness/loo_summary.json --calibration outputs/prl_claim/calibration_gate.json --correlation outputs/prl_claim/correlation_audit/correlation_summary.json --defensibility outputs/prl_claim/defensibility/defensibility_summary.json --feasibility outputs/prl_claim/feasibility/feasibility_summary.json --independent-audit outputs/prl_claim/independent_gls/independent_gls_summary.json --claim-track de-only --defensibility-policy frontier --output outputs/prl_claim/hard_claim_gate.json

prl-gate:
	mkdir -p outputs/prl_claim
	$(PYTHONPATH_ENV) $(MPL_ENV) $(PY) -m hydrogen_edm.cli novelty-gate --fit-summary outputs/prl_claim/global_fit.json --uq-summary outputs/prl_claim/uq_report.json --benchmark-summary outputs/prl_claim/dhf_benchmark.json --prereg-card paper/prl_claim_preregistration.json --output outputs/prl_claim/summary.json

prl-claim: prl-dhf prl-coeff-scan prl-uq prl-fit prl-fit-ladder prl-compare prl-compare-de prl-compare-de-only prl-sota-audit prl-exclusion prl-calibration prl-correlation prl-robustness prl-sensitivity prl-feasibility prl-defensibility prl-independent-gls prl-hard-gate prl-gate
