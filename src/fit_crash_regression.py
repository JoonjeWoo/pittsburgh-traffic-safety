"""Fit the agreed 2020-2022 intersection crash model without modifying source data.

Install requirements-regression.txt, then run:
    python src/fit_crash_regression.py

Outputs are in outputs/regression_initial/. They are in-sample results, not
validated forecasts or causal estimates. AADT, control flags, neighborhood
categories, and individual n_legs categories are preserved as supplied.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import patsy
import scipy
import statsmodels
import statsmodels.api as sm
from scipy.stats import nbinom

ROOT = Path(__file__).resolve().parents[1]
FORMULA = (
    "crashes_int ~ np.log(aadt_major) + np.log(aadt_minor)"
    " + has_signal + has_stop_sign + has_crosswalk + has_hiviz_crosswalk"
    " + has_bike_lane + has_speed_hump_100m + C(n_legs) + max_lanes"
    " + prt_stops_100m + C(neighborhood)"
)
BINARY = ["has_signal", "has_stop_sign", "has_crosswalk", "has_hiviz_crosswalk",
          "has_bike_lane", "has_speed_hump_100m"]
NUMERIC = ["crashes_int", "aadt_major", "aadt_minor", "n_legs", "max_lanes",
           "prt_stops_100m", *BINARY]
REQUIRED = [*NUMERIC, "neighborhood"]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "outputs/pgh_intersections_with_safety.csv")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/regression_initial")
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    original_hash = file_hash(args.input)
    raw = pd.read_csv(args.input)
    assert raw.int_id.notna().all() and raw.int_id.is_unique, "Missing/duplicate intersection IDs"
    data = raw.copy()
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="raise")
        assert np.isfinite(data[col].dropna()).all(), f"Nonfinite {col}"
    for col in BINARY:
        assert data[col].dropna().isin([0, 1]).all(), f"Invalid binary {col}"
    for col in ["crashes_int", "n_legs", "max_lanes", "prt_stops_100m"]:
        vals = data[col].dropna()
        assert ((vals >= 0) & (vals == np.floor(vals))).all(), f"Invalid count {col}"
    for col in ["aadt_major", "aadt_minor"]:
        assert (data[col].dropna() > 0).all(), f"Log requires positive {col}; no values altered"
    missing = data[REQUIRED].isna()
    excluded = data.loc[missing.any(axis=1), ["int_id", "street_names", "neighborhood", "crashes_int"]].copy()
    excluded["missing_predictors"] = missing.loc[excluded.index].apply(
        lambda r: "; ".join(r.index[r]), axis=1)
    excluded.to_csv(out / "excluded_intersections.csv", index=False)
    data = data.loc[~missing.any(axis=1)].copy()
    for col in ["crashes_int", "n_legs", "prt_stops_100m", *BINARY]:
        data[col] = data[col].astype(int)
    for col in ["aadt_major", "aadt_minor", "has_signal", "has_stop_sign", "neighborhood"]:
        assert (data[col] == raw.loc[data.index, col]).all(), f"Unexpected modification: {col}"
    data[["int_id", *REQUIRED]].to_csv(out / "model_data.csv", index=False)
    y, X = patsy.dmatrices(FORMULA, data, return_type="dataframe", NA_action="raise")
    y = y.iloc[:, 0]
    assert len(y) == len(data), "Unexpected formula row exclusion"
    rank = int(np.linalg.matrix_rank(X.to_numpy()))
    assert rank == X.shape[1], "Design matrix is rank deficient"
    print(f"Fitting {len(data)} intersections; {X.shape[1]} design columns", flush=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        poisson = sm.GLM(y, X, family=sm.families.Poisson()).fit(maxiter=300, tol=1e-10)
        nb_model = sm.NegativeBinomial(y, X, loglike_method="nb2")
        start = np.r_[poisson.params.to_numpy(), 0.5]
        nb_first = nb_model.fit(start_params=start, method="bfgs", maxiter=2000,
                                gtol=1e-7, disp=False)
        # Same model, second optimizer: verify likelihood and coefficient stability.
        nb = nb_model.fit(start_params=nb_first.params.to_numpy(), method="lbfgs",
                          maxiter=2000, pgtol=1e-9, factr=1e3, disp=False)
        params = nb.params
        ci = nb.conf_int()
        coef = pd.DataFrame({"term": params.index, "coefficient": params.to_numpy(),
                             "standard_error": nb.bse.to_numpy(), "p_value": nb.pvalues.to_numpy(),
                             "ci95_low": ci.iloc[:, 0].to_numpy(), "ci95_high": ci.iloc[:, 1].to_numpy()})
        with np.errstate(over="ignore", invalid="ignore"):
            for source, dest in [("coefficient", "count_ratio"), ("ci95_low", "ratio_ci95_low"),
                                 ("ci95_high", "ratio_ci95_high")]:
                coef[dest] = np.exp(coef[source])
        coef.loc[coef.term == "alpha", ["count_ratio", "ratio_ci95_low", "ratio_ci95_high"]] = np.nan
        coef["interpretation_note"] = "Model-based Wald inference; exploratory associations"
        extreme = coef.coefficient.abs() > 15
        coef.loc[extreme, "interpretation_note"] = "Extreme estimate: finite Wald inference unreliable"
        coef.to_csv(out / "coefficients_all.csv", index=False)
        core = coef.loc[~coef.term.str.startswith("C(neighborhood)") & (coef.term != "Intercept")]
        core.to_csv(out / "coefficients_main.csv", index=False)
        (out / "statsmodels_summary.txt").write_text(nb.summary().as_text(), encoding="utf-8")
        mu = np.asarray(nb.predict(X))
        mu_poisson = np.asarray(poisson.predict(X))
        alpha = float(params["alpha"])
        score = np.asarray(nb_model.score(params.to_numpy()))
        information = -np.asarray(nb_model.hessian(params.to_numpy()))
        eig = np.linalg.eigvalsh(information)
    assert alpha > 0 and np.isfinite(mu).all() and (mu > 0).all()
    fitted = data[["int_id", "street_names", "neighborhood", "centroid_lat", "centroid_lon",
                   "crashes_int", "has_argoverse_match", "scenario_count"]].copy()
    fitted["fitted_crashes_2020_2022"] = mu
    fitted["observed_minus_fitted"] = y.to_numpy() - mu
    fitted["pearson_residual"] = (y.to_numpy() - mu) / np.sqrt(mu + alpha * mu**2)
    # Conditional count intervals omit parameter uncertainty; explicitly named.
    fitted["conditional_pi95_low"] = nbinom.ppf(.025, 1 / alpha, 1 / (1 + alpha * mu))
    fitted["conditional_pi95_high"] = nbinom.ppf(.975, 1 / alpha, 1 / (1 + alpha * mu))
    fitted.to_csv(out / "fitted_intersections.csv", index=False)
    data.assign(fitted=mu).groupby(pd.qcut(mu, 10, duplicates="drop"), observed=True).agg(
        intersections=("int_id", "size"), observed_mean=("crashes_int", "mean"),
        fitted_mean=("fitted", "mean")).to_csv(out / "in_sample_calibration.csv")

    # Provisional geographic crosswalk to the original 15; never silently replace targets.
    targets = pd.read_csv(ROOT / "data/top_15_intersections_15m.csv")
    rows = []
    for _, t in targets.iterrows():
        lat1, lon1 = np.radians([t.latitude, t.longitude])
        lat2, lon2 = np.radians(raw.centroid_lat), np.radians(raw.centroid_lon)
        h = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
        distances = 6371008.8 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        ordered = np.argsort(distances.to_numpy())
        nearest = raw.iloc[ordered[0]]
        match = fitted.loc[fitted.int_id == nearest.int_id]
        row = dict(original_rank=int(t["rank"]), original_intersection=t.intersection,
                   original_crash_count=int(t.crash_count), candidate_int_id=int(nearest.int_id),
                   candidate_street_names=nearest.street_names,
                   match_distance_m=float(distances.iloc[ordered[0]]),
                   second_nearest_distance_m=float(distances.iloc[ordered[1]]),
                   match_status="Provisional nearest-location match; verify physical junction",
                   included_in_model=not match.empty)
        if not match.empty:
            row.update(match.iloc[0].to_dict())
        rows.append(row)
    target_result = pd.DataFrame(rows)
    target_result.to_csv(out / "original_15_fitted.csv", index=False)

    metrics = []
    for name, model, pred in [("Poisson", poisson, mu_poisson), ("Negative binomial NB2", nb, mu)]:
        metrics.append(dict(model=name, log_likelihood=float(model.llf), aic=float(model.aic),
                            in_sample_mae=float(np.abs(y-pred).mean()),
                            in_sample_rmse=float(np.sqrt(np.mean((y-pred)**2)))))
    pd.DataFrame(metrics).to_csv(out / "model_comparison.csv", index=False)
    diagnostics = dict(
        formula=FORMULA, input=str(args.input.resolve()), input_sha256=original_hash,
        outcome="Reported intersection crashes, 2020-2022 combined", input_rows=len(raw),
        model_rows=len(data), excluded_rows=len(excluded), excluded_crashes=int(excluded.crashes_int.sum()),
        model_crashes=int(y.sum()), model_zero_crash_intersections=int((y == 0).sum()),
        design_columns=X.shape[1], design_rank=rank, neighborhood_levels=int(data.neighborhood.nunique()),
        neighborhood_reference=sorted(data.neighborhood.unique())[0], n_legs_reference=int(data.n_legs.min()),
        aadts_modified=False, control_flags_modified=False, neighborhood_categories_modified=False,
        n_legs_categories_modified=False, dispersion_alpha=alpha,
        bfgs_converged=bool(nb_first.mle_retvals.get("converged", False)),
        lbfgs_converged=bool(nb.mle_retvals.get("converged", False)),
        optimizer_loglik_difference=float(nb.llf - nb_first.llf),
        optimizer_max_coefficient_difference=float(np.abs(nb.params-nb_first.params).max()),
        score_max_abs_per_observation=float(np.abs(score).max()/len(y)),
        information_min_eigenvalue=float(eig.min()), information_max_eigenvalue=float(eig.max()),
        information_condition_number=float(np.linalg.cond(information)),
        warnings=list(dict.fromkeys(str(w.message) for w in caught)),
        extreme_terms=coef.loc[extreme, ["term", "coefficient", "standard_error"]].to_dict("records"),
        poisson_pearson_dispersion=float(poisson.pearson_chi2/poisson.df_resid),
        nb_pearson_dispersion=float(np.sum(fitted.pearson_residual**2)/(len(y)-X.shape[1])),
        observed_zero_fraction=float((y == 0).mean()),
        nb_expected_zero_fraction=float(np.mean((1+alpha*mu)**(-1/alpha))),
        all_original_targets_in_model=bool(target_result.included_in_model.all()),
        validation="In-sample fit only; no held-out validation performed",
        inference="Model-based standard errors assume independent intersections; no spatial correction",
        prediction_intervals="Conditional on fitted parameters; parameter uncertainty excluded",
        versions={"python":platform.python_version(), "numpy":np.__version__, "pandas":pd.__version__,
                  "scipy":scipy.__version__, "patsy":patsy.__version__, "statsmodels":statsmodels.__version__},
        comparison=metrics)
    assert file_hash(args.input) == original_hash, "Source file changed"
    (out / "diagnostics.json").write_text(json.dumps(json_safe(diagnostics), indent=2, allow_nan=False), encoding="utf-8")
    notes = ["INITIAL FIT: exploratory, in-sample results", "", FORMULA, "",
             f"Included {len(data)} intersections; excluded {len(excluded)} with missing required fields.",
             "Source AADT values and log terms, control flags, neighborhoods and n_legs categories unchanged.",
             f"NB2 alpha: {alpha:.6f}", f"BFGS converged: {diagnostics['bfgs_converged']}; L-BFGS converged: {diagnostics['lbfgs_converged']}",
             f"Information condition number: {diagnostics['information_condition_number']:.3g}",
             "Extreme coefficients can be numerical approximations to boundary estimates; do not treat convergence alone as reliable inference.",
             "No held-out prediction validation, spatial correction, or causal identification.",
             "Original-15 crosswalk uses nearest coordinates and is provisional.",
             "Conditional count intervals exclude parameter uncertainty.", "",
             pd.DataFrame(metrics).to_string(index=False), "", "Main coefficients:", core.to_string(index=False)]
    (out / "fit_report.txt").write_text("\n".join(notes), encoding="utf-8")
    print(json.dumps(json_safe(diagnostics), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
