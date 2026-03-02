from hydrogen_edm.dhf import default_system_specs, dhf_coefficients, run_dhf_benchmark


def test_dhf_coefficients_finite_for_cs_n4_gaussian():
    spec = default_system_specs()["Cs"]
    row = dhf_coefficients(spec, n_max=4, nuclear_model="gaussian", sigma=0.12)
    assert row["k_cs_dhf"] != 0.0
    assert abs(row["k_de_dhf"]) > abs(row["k_cs_dhf"])


def test_run_dhf_benchmark_single_system_runs_with_schema_data():
    coeff_df, summary = run_dhf_benchmark(
        systems=["Cs"],
        n_max_list=[4],
        nuclear_models=["gaussian"],
        data_dir="data/experiments",
        rel_threshold=0.25,
        sigma=0.12,
    )
    assert len(coeff_df) == 1
    assert "calibration" in summary
    assert "rows" in summary["calibration"]
