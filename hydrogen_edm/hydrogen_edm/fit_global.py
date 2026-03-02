"""Global joint fit, literature comparison and novelty-gate logic for PRL-track CPV bounds."""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .uq import blind_scale, rss_total


@dataclass(frozen=True)
class GlobalFitResult:
    c_s_hat: float
    d_e_hat: float
    c_s_sigma: float
    d_e_sigma: float
    cov_csd: float
    chi2: float
    ndof: int
    ci_level: float
    fit_mode: str


def _read_experiments(path_pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(path_pattern))
    if not paths and Path(path_pattern).is_dir():
        paths = sorted(str(p) for p in Path(path_pattern).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no experiment files matched: {path_pattern}")

    dfs = [pd.read_csv(p) for p in paths]
    df = pd.concat(dfs, ignore_index=True)
    required = {"system", "observable", "value", "stat_err", "syst_err", "corr_group", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"experiments missing required columns: {sorted(missing)}")
    return df


def _read_covariance(path: str | None) -> pd.DataFrame | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"covariance table not found: {path}")
    df = pd.read_csv(p)
    required = {"obs_id_i", "obs_id_j"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"covariance table missing required columns: {sorted(missing)}")
    if "covariance" not in df.columns and "rho" not in df.columns:
        raise ValueError("covariance table requires either 'covariance' or 'rho' column")
    return df


def _select_coeff_columns(coeff_df: pd.DataFrame) -> tuple[str, str]:
    if {"k_cs_final", "k_de_final"}.issubset(coeff_df.columns):
        return ("k_cs_final", "k_de_final")
    if {"k_cs_mbpt2", "k_de_mbpt2"}.issubset(coeff_df.columns):
        return ("k_cs_mbpt2", "k_de_mbpt2")
    if {"k_cs_rpa", "k_de_rpa"}.issubset(coeff_df.columns):
        return ("k_cs_rpa", "k_de_rpa")
    if {"k_cs_dhf", "k_de_dhf"}.issubset(coeff_df.columns):
        return ("k_cs_dhf", "k_de_dhf")
    raise ValueError("could not find coefficient columns in table")


def _pick_coeff_rows(coeff_df: pd.DataFrame, nuclear_model: str | None = None, n_max: int | None = None) -> pd.DataFrame:
    df = coeff_df.copy()
    if nuclear_model is not None and "nuclear_model" in df.columns:
        df = df[df["nuclear_model"] == nuclear_model]
    if n_max is not None and "n_max" in df.columns:
        df = df[df["n_max"] == n_max]
    if df.empty:
        raise ValueError("no coefficient rows after requested filters")

    if "correlation_level" in df.columns:
        level_priority = {"mbpt2": 0, "rpa": 1, "dhf": 2}
        df = df.copy()
        df["_level_priority"] = df["correlation_level"].map(level_priority).fillna(99).astype(int)
    else:
        df["_level_priority"] = 99

    sort_cols = [c for c in ["system", "n_max"] if c in df.columns] + ["_level_priority"]
    df = df.sort_values(sort_cols)

    out_rows = []
    for _, grp in df.groupby("system"):
        if "n_max" in grp.columns:
            out_rows.append(grp.sort_values(["n_max", "_level_priority"], ascending=[False, True]).iloc[0])
        else:
            out_rows.append(grp.sort_values("_level_priority").iloc[0])
    out = pd.DataFrame(out_rows)
    if "_level_priority" in out.columns:
        out = out.drop(columns=["_level_priority"])
    return out


def _build_covariance(stat: np.ndarray, syst: np.ndarray, corr_group: list[str]) -> np.ndarray:
    n = stat.size
    c = np.diag(stat * stat + syst * syst)
    groups: dict[str, list[int]] = {}
    for i, g in enumerate(corr_group):
        groups.setdefault(str(g), []).append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        s = syst[idx]
        block = np.outer(s, s)
        for ii, i in enumerate(idx):
            for jj, j in enumerate(idx):
                if i == j:
                    continue
                c[i, j] += block[ii, jj]
    return c


def _augment_covariance_from_table(base_cov: np.ndarray, used: pd.DataFrame, covariance_df: pd.DataFrame | None) -> np.ndarray:
    if covariance_df is None:
        return base_cov
    if "obs_id" not in used.columns:
        raise ValueError("covariance table requires 'obs_id' column in experiment rows")

    c = np.array(base_cov, copy=True)
    id_to_idx = {str(v): i for i, v in enumerate(used["obs_id"].astype(str).tolist())}
    sigma_total = np.sqrt(used["stat_err"].to_numpy(float) ** 2 + used["syst_err"].to_numpy(float) ** 2)

    for _, row in covariance_df.iterrows():
        oi = str(row["obs_id_i"])
        oj = str(row["obs_id_j"])
        if oi not in id_to_idx or oj not in id_to_idx:
            continue
        i = id_to_idx[oi]
        j = id_to_idx[oj]
        if "covariance" in row and pd.notna(row["covariance"]):
            cov_ij = float(row["covariance"])
        elif "rho" in row and pd.notna(row["rho"]):
            cov_ij = float(row["rho"]) * float(sigma_total[i]) * float(sigma_total[j])
        else:
            continue

        if i == j:
            c[i, i] += cov_ij
        else:
            c[i, j] += cov_ij
            c[j, i] += cov_ij

    return 0.5 * (c + c.T)


def _norm_parameter_name(name: str) -> str:
    x = str(name).strip().lower().replace("_", "").replace(" ", "")
    if x in {"cs", "ks", "c$\\_s$", "c_s"}:
        return "c_s"
    if x in {"de", "d$\\_e$", "d_e"}:
        return "d_e"
    return x


def _row_coefficients(
    row: pd.Series,
    coeff: pd.DataFrame,
    coeff_cs_col: str | None,
    coeff_de_col: str | None,
) -> tuple[float, float, str]:
    k_cs_row = row.get("k_cs_lit", np.nan)
    k_de_row = row.get("k_de_lit", np.nan)
    if pd.notna(k_cs_row) and pd.notna(k_de_row):
        return float(k_cs_row), float(k_de_row), "literature_row"

    if coeff_cs_col is None or coeff_de_col is None or coeff.empty:
        raise ValueError("row has no literature coefficients and no system-level coefficient table is available")

    sys = str(row["system"])
    if sys not in coeff.index:
        raise ValueError(f"row for system '{sys}' has no literature coefficients and no matching system-level coefficients")
    return float(coeff.loc[sys, coeff_cs_col]), float(coeff.loc[sys, coeff_de_col]), "model_table"


def fit_joint_cs_de(
    experiment_df: pd.DataFrame,
    coeff_df: pd.DataFrame,
    *,
    ci_level: float = 0.95,
    blind_tag: str | None = None,
    covariance_df: pd.DataFrame | None = None,
    fit_mode: str = "joint",
) -> tuple[GlobalFitResult, pd.DataFrame]:
    coeff_cs_col = None
    coeff_de_col = None
    coeff = pd.DataFrame()
    if not coeff_df.empty:
        try:
            coeff_cs_col, coeff_de_col = _select_coeff_columns(coeff_df)
            coeff = coeff_df.set_index("system")[[coeff_cs_col, coeff_de_col]]
        except ValueError:
            coeff = pd.DataFrame()
            coeff_cs_col = None
            coeff_de_col = None

    if {"k_cs_lit", "k_de_lit"}.issubset(experiment_df.columns):
        has_row_coeff = experiment_df["k_cs_lit"].notna() & experiment_df["k_de_lit"].notna()
    else:
        has_row_coeff = pd.Series(False, index=experiment_df.index)
    has_obs = experiment_df["observable"].astype(str).isin({"edm_proxy", "edm_limit", "edm_sigma"})
    used = experiment_df[has_obs | has_row_coeff].copy()
    if used.empty:
        raise ValueError("no EDM rows found in experiment data")

    mode = str(fit_mode).strip().lower()
    if mode not in {"joint", "cs-only", "de-only"}:
        raise ValueError(f"unsupported fit_mode '{fit_mode}', choose from joint, cs-only, de-only")

    n_params = 2 if mode == "joint" else 1
    A = np.zeros((len(used), n_params), dtype=float)
    y = used["value"].to_numpy(float)
    stat = used["stat_err"].to_numpy(float)
    syst = used["syst_err"].to_numpy(float)
    coeff_source: list[str] = []

    for i, (_, row) in enumerate(used.iterrows()):
        k_cs_i, k_de_i, src = _row_coefficients(row, coeff, coeff_cs_col, coeff_de_col)
        if mode == "joint":
            A[i, 0] = k_cs_i
            A[i, 1] = k_de_i
        elif mode == "cs-only":
            A[i, 0] = k_cs_i
        else:
            A[i, 0] = k_de_i
        coeff_source.append(src)

    if blind_tag is not None:
        y = y * blind_scale(blind_tag)

    C = _build_covariance(stat, syst, used["corr_group"].astype(str).tolist())
    C = _augment_covariance_from_table(C, used, covariance_df)
    c_scale = max(float(np.max(np.abs(C))), 1e-300)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        P = np.linalg.pinv(C / c_scale, rcond=1e-30) / c_scale

    # Precision-weighted column scaling improves conditioning when coefficients
    # differ by many orders of magnitude (common in mixed C_S / d_e fits).
    Ap = P @ A
    fisher_diag = np.einsum("ij,ij->j", A, Ap)
    col_scale = np.sqrt(np.maximum(np.abs(fisher_diag), 1e-300))
    As = A / col_scale[np.newaxis, :]

    fisher_s = As.T @ P @ As
    rhs_s = As.T @ P @ y
    cov_s = np.linalg.pinv(fisher_s, rcond=1e-14)
    beta = cov_s @ rhs_s
    theta = beta / col_scale
    s_inv = np.diag(1.0 / col_scale)
    cov = s_inv @ cov_s @ s_inv

    resid = y - A @ theta
    chi2 = float(resid.T @ P @ resid)
    ndof = max(int(y.size - n_params), 0)

    out = used.copy()
    if mode == "joint":
        theta_cs = float(theta[0])
        theta_de = float(theta[1])
        var_cs = float(cov[0, 0])
        var_de = float(cov[1, 1])
        cov_csd = float(cov[0, 1])
        out["k_cs"] = A[:, 0]
        out["k_de"] = A[:, 1]
    elif mode == "cs-only":
        theta_cs = float(theta[0])
        theta_de = 0.0
        var_cs = float(cov[0, 0])
        var_de = 0.0
        cov_csd = 0.0
        out["k_cs"] = A[:, 0]
        out["k_de"] = 0.0
    else:
        theta_cs = 0.0
        theta_de = float(theta[0])
        var_cs = 0.0
        var_de = float(cov[0, 0])
        cov_csd = 0.0
        out["k_cs"] = 0.0
        out["k_de"] = A[:, 0]
    out["coeff_source"] = coeff_source
    out["fit_mode"] = mode
    out["model"] = A @ theta
    out["residual"] = resid

    fit = GlobalFitResult(
        c_s_hat=theta_cs,
        d_e_hat=theta_de,
        c_s_sigma=float(np.sqrt(max(var_cs, 0.0))),
        d_e_sigma=float(np.sqrt(max(var_de, 0.0))),
        cov_csd=cov_csd,
        chi2=chi2,
        ndof=ndof,
        ci_level=float(ci_level),
        fit_mode=mode,
    )
    return fit, out


def ci_multiplier(ci_level: float) -> float:
    if abs(ci_level - 0.68) < 1e-9:
        return 1.0
    if abs(ci_level - 0.90) < 1e-9:
        return 1.6448536269514722
    if abs(ci_level - 0.95) < 1e-9:
        return 1.959963984540054
    if abs(ci_level - 0.99) < 1e-9:
        return 2.5758293035489004
    return 1.959963984540054


def parameter_bound_from_fit(fit: GlobalFitResult, parameter: str = "C_S") -> float:
    z = ci_multiplier(fit.ci_level)
    p = _norm_parameter_name(parameter)
    if p == "c_s":
        return float(abs(fit.c_s_hat) + z * fit.c_s_sigma)
    if p == "d_e":
        return float(abs(fit.d_e_hat) + z * fit.d_e_sigma)
    raise ValueError(f"unsupported parameter for bound extraction: {parameter}")


def legacy_single_parameter_bound(*, sigma_obs: float, coeff: float, ci_level: float) -> float:
    """Closed-form single-observable bound with no GLS/covariance machinery."""

    z = ci_multiplier(float(ci_level))
    return float(z * abs(float(sigma_obs)) / max(abs(float(coeff)), 1e-300))


def c_s_bound(fit: GlobalFitResult) -> float:
    return parameter_bound_from_fit(fit, parameter="C_S")


def summarize_global_fit(
    *,
    experiment_pattern: str,
    coeff_table: str,
    nuclear_model: str | None,
    n_max: int | None,
    ci_level: float,
    blind_tag: str | None,
    covariance_table: str | None = None,
    fit_mode: str = "joint",
) -> tuple[dict, pd.DataFrame]:
    exp_df = _read_experiments(experiment_pattern)
    coeff_df = pd.read_csv(coeff_table)
    coeff_sel = _pick_coeff_rows(coeff_df, nuclear_model=nuclear_model, n_max=n_max)
    cov_df = _read_covariance(covariance_table)

    fit, used = fit_joint_cs_de(
        exp_df,
        coeff_sel,
        ci_level=ci_level,
        blind_tag=blind_tag,
        covariance_df=cov_df,
        fit_mode=fit_mode,
    )
    bound = c_s_bound(fit)

    summary = {
        "fit": {
            "c_s_hat": fit.c_s_hat,
            "d_e_hat": fit.d_e_hat,
            "c_s_sigma": fit.c_s_sigma,
            "d_e_sigma": fit.d_e_sigma,
            "cov_csd": fit.cov_csd,
            "chi2": fit.chi2,
            "ndof": fit.ndof,
            "chi2_ndof": float(fit.chi2 / max(fit.ndof, 1)),
            "ci_level": fit.ci_level,
            "fit_mode": fit.fit_mode,
            "c_s_bound": bound,
            "d_e_bound": parameter_bound_from_fit(fit, parameter="d_e"),
        },
        "config": {
            "experiment_pattern": experiment_pattern,
            "coeff_table": coeff_table,
            "covariance_table": covariance_table,
            "nuclear_model": nuclear_model,
            "n_max": n_max,
            "blind": blind_tag is not None,
            "blind_tag": blind_tag,
            "fit_mode": fit_mode,
        },
        "systems_used": sorted(set(used["system"].astype(str).tolist())),
        "rows_used": int(len(used)),
        "rows_with_literature_coeff": int((used["coeff_source"] == "literature_row").sum()),
        "rows_with_model_coeff": int((used["coeff_source"] == "model_table").sum()),
    }
    return summary, used


def compare_to_literature_bounds(
    *,
    fit_summary: dict,
    prior_bounds: pd.DataFrame,
    parameter: str = "C_S",
    fit_mode: str | None = None,
    normalize_to_fit_ci: bool = True,
) -> dict:
    required = {"parameter", "bound", "ci_level", "source"}
    missing = required - set(prior_bounds.columns)
    if missing:
        raise ValueError(f"prior bounds table missing columns: {sorted(missing)}")

    p = _norm_parameter_name(parameter)
    rows = prior_bounds.copy()
    rows["_p"] = rows["parameter"].map(_norm_parameter_name)
    sel = rows[rows["_p"] == p].copy()
    mode = fit_mode
    if mode is None:
        mode = str(fit_summary.get("fit", {}).get("fit_mode", "joint"))
    if "fit_mode" in sel.columns:
        sel = sel[sel["fit_mode"].astype(str).str.lower() == str(mode).lower()].copy()
    if sel.empty:
        raise ValueError(f"no prior bounds found for parameter '{parameter}' and fit_mode '{mode}'")

    fit_obj = GlobalFitResult(
        c_s_hat=float(fit_summary["fit"]["c_s_hat"]),
        d_e_hat=float(fit_summary["fit"]["d_e_hat"]),
        c_s_sigma=float(fit_summary["fit"]["c_s_sigma"]),
        d_e_sigma=float(fit_summary["fit"]["d_e_sigma"]),
        cov_csd=float(fit_summary["fit"].get("cov_csd", 0.0)),
        chi2=float(fit_summary["fit"].get("chi2", 0.0)),
        ndof=int(fit_summary["fit"].get("ndof", 0)),
        ci_level=float(fit_summary["fit"]["ci_level"]),
        fit_mode=str(fit_summary["fit"].get("fit_mode", mode)),
    )
    best_bound = parameter_bound_from_fit(fit_obj, parameter=parameter)
    fit_ci = float(fit_summary["fit"]["ci_level"])
    sel = sel.copy()
    sel["bound"] = sel["bound"].astype(float)
    sel["ci_level"] = sel["ci_level"].astype(float)
    if normalize_to_fit_ci:
        z_fit = ci_multiplier(fit_ci)
        z_row = sel["ci_level"].map(ci_multiplier)
        sel["bound_normalized"] = sel["bound"] * z_fit / z_row
        prior_best = float(sel["bound_normalized"].min())
    else:
        sel["bound_normalized"] = sel["bound"]
        prior_best = float(sel["bound"].min())
    improvement = float(prior_best / max(best_bound, 1e-300))

    sel = sel.sort_values("bound_normalized")
    return {
        "parameter": p,
        "fit_mode": str(mode),
        "best_bound": best_bound,
        "fit_ci_level": fit_ci,
        "prior_best": prior_best,
        "improvement_factor": improvement,
        "is_stronger_than_prior_best": bool(best_bound < prior_best),
        "ci_normalization_applied": bool(normalize_to_fit_ci),
        "comparability_note": "Direct bound ranking is valid only when nuisance-parameter closure and operator basis match between fits.",
        "prior_rows": sel.drop(columns=["_p"]).to_dict(orient="records"),
    }


def summarize_literature_comparison(
    *,
    fit_summary_path: str,
    prior_bounds_path: str,
    parameter: str,
    fit_mode: str | None = None,
    normalize_to_fit_ci: bool = True,
) -> dict:
    fit_summary = load_json(fit_summary_path)
    prior = pd.read_csv(prior_bounds_path)
    out = compare_to_literature_bounds(
        fit_summary=fit_summary,
        prior_bounds=prior,
        parameter=parameter,
        fit_mode=fit_mode,
        normalize_to_fit_ci=normalize_to_fit_ci,
    )
    out["fit_summary_path"] = fit_summary_path
    out["prior_bounds_path"] = prior_bounds_path
    return out


def conservative_bound_with_uq(bound: float, uq_total_frac: float, safety_factor: float = 1.0) -> float:
    frac = max(float(uq_total_frac), 0.0) * max(float(safety_factor), 0.0)
    if frac >= 1.0:
        return float("inf")
    return float(bound / max(1.0 - frac, 1e-30))


def summarize_sota_audit(
    *,
    fit_summary_path: str,
    uq_summary_path: str,
    prior_bounds_path: str,
    parameter: str,
    fit_mode: str = "joint",
    safety_factor: float = 1.0,
    uq_policy: str = "auto",
) -> dict:
    fit_summary = load_json(fit_summary_path)
    uq_summary = load_json(uq_summary_path)
    prior = pd.read_csv(prior_bounds_path)

    nominal = compare_to_literature_bounds(
        fit_summary=fit_summary,
        prior_bounds=prior,
        parameter=parameter,
        fit_mode=fit_mode,
    )
    policy = str(uq_policy).strip().lower()
    if policy not in {"auto", "full", "fit-only"}:
        raise ValueError("uq_policy must be one of: auto, full, fit-only")

    rows_model = int(fit_summary.get("rows_with_model_coeff", 0))
    rows_lit = int(fit_summary.get("rows_with_literature_coeff", 0))
    rows_total = int(fit_summary.get("rows_used", rows_model + rows_lit))
    comps = dict(uq_summary.get("components", {}))

    full_uq = float(uq_summary.get("total_frac", 0.0))
    fit_only = float(
        rss_total(
            {
                "fit_model": float(comps.get("fit_model", 0.0)),
            }
        )
    )

    if policy == "full":
        uq_effective = full_uq
    elif policy == "fit-only":
        uq_effective = fit_only
    else:
        # auto:
        # - if fit uses any model coefficients, keep full UQ
        # - if fit is fully literature-coefficient driven, use fit-only meta UQ
        uq_effective = full_uq if rows_model > 0 else fit_only

    conservative = conservative_bound_with_uq(
        bound=float(nominal["best_bound"]),
        uq_total_frac=uq_effective,
        safety_factor=safety_factor,
    )
    prior_best = float(nominal["prior_best"])
    conservative_improvement = float(prior_best / max(conservative, 1e-300))

    return {
        "parameter": nominal["parameter"],
        "fit_mode": nominal["fit_mode"],
        "nominal": {
            "bound": float(nominal["best_bound"]),
            "improvement_factor": float(nominal["improvement_factor"]),
            "passes_vs_prior": bool(nominal["is_stronger_than_prior_best"]),
        },
        "conservative": {
            "bound": conservative,
            "improvement_factor": conservative_improvement,
            "passes_vs_prior": bool(conservative < prior_best),
        },
        "uq_policy": policy,
        "uq_total_frac_raw": full_uq,
        "uq_total_frac_effective": uq_effective,
        "rows": {
            "rows_used": rows_total,
            "rows_with_literature_coeff": rows_lit,
            "rows_with_model_coeff": rows_model,
        },
        "safety_factor": float(safety_factor),
        "prior_best": prior_best,
        "sources": {
            "fit_summary_path": fit_summary_path,
            "uq_summary_path": uq_summary_path,
            "prior_bounds_path": prior_bounds_path,
        },
    }


def evaluate_novelty_gate(
    *,
    fit_summary: dict,
    uq_summary: dict,
    benchmark_summary: dict,
    prereg_card: dict,
) -> dict:
    prior_best = float(prereg_card["prior_best_bound"])
    min_improve = float(prereg_card["min_improvement_factor"])
    max_uq = float(prereg_card["max_total_uq_frac"])

    bound = float(fit_summary["fit"]["c_s_bound"])
    improve = float(prior_best / max(bound, 1e-300))

    benchmark_pass = bool(benchmark_summary.get("all_pass", False))
    uq_total = float(uq_summary.get("total_frac", np.inf))
    uq_pass = uq_total <= max_uq
    fit_ok = float(fit_summary["fit"].get("chi2_ndof", np.inf)) <= float(prereg_card.get("max_chi2_ndof", 3.0))
    improve_pass = improve >= min_improve

    pass_all = bool(benchmark_pass and uq_pass and fit_ok and improve_pass)

    return {
        "best_bound": bound,
        "ci_level": float(fit_summary["fit"]["ci_level"]),
        "prior_best": prior_best,
        "improvement_factor": improve,
        "novelty_gate_pass": pass_all,
        "uncertainty_breakdown": dict(uq_summary.get("components", {})),
        "gate_components": {
            "benchmark_pass": benchmark_pass,
            "uq_pass": uq_pass,
            "fit_quality_pass": fit_ok,
            "improvement_pass": improve_pass,
        },
        "thresholds": {
            "min_improvement_factor": min_improve,
            "max_total_uq_frac": max_uq,
            "max_chi2_ndof": float(prereg_card.get("max_chi2_ndof", 3.0)),
        },
    }


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
