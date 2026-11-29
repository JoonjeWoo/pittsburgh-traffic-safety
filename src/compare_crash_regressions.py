"""Refit NB2 models with/without neighborhood and evaluate a persistent test set.

Run: python src/compare_crash_regressions.py
Requires requirements-regression.txt. Uses the existing merged input unchanged.
The working model omits neighborhood. The neighborhood model is a comparator.
Split membership is saved under data/model_splits/, outside ignored outputs/.
Existing membership is reused, never regenerated or optimized against outcomes.
No geographic blocking, cross-validation, regularization or category pooling.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import warnings

from fit_crash_regression import ROOT, FORMULA, REQUIRED, NUMERIC, BINARY, file_hash, json_safe
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.special import xlogy
from scipy.stats import nbinom
import hashlib

NO_NEIGHBORHOOD = FORMULA.removesuffix(" + C(neighborhood)")
SPLIT_NAME = "crash_counts_2020_2022_v1"
SEED = 42
TEST_FRACTION = .20


def outcome_hash(data):
    rows = data[["int_id", "crashes_int"]].sort_values("int_id").astype("int64")
    return hashlib.sha256(rows.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def prepare_data(input_path):
    raw = pd.read_csv(input_path)
    if raw.int_id.isna().any() or not raw.int_id.is_unique:
        raise ValueError("Input IDs must be unique and nonmissing")
    data = raw.copy()
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="raise")
        if not np.isfinite(data[col].dropna()).all():
            raise ValueError(f"Nonfinite {col}")
    for col in BINARY:
        if not data[col].dropna().isin([0, 1]).all():
            raise ValueError(f"Invalid binary {col}")
    for col in ["crashes_int", "n_legs", "max_lanes", "prt_stops_100m"]:
        v = data[col].dropna()
        if not ((v >= 0) & (v == np.floor(v))).all():
            raise ValueError(f"Invalid count {col}")
    for col in ["aadt_major", "aadt_minor"]:
        if not (data[col].dropna() > 0).all():
            raise ValueError(f"Nonpositive {col}; values will not be changed")
    # Same common eligible sample as the initial fit, not a whole-file dropna.
    data = data.dropna(subset=REQUIRED).copy()
    for col in ["int_id", "crashes_int", "n_legs", "prt_stops_100m", *BINARY]:
        data[col] = data[col].astype(int)
    for col in ["aadt_major", "aadt_minor", "has_signal", "has_stop_sign", "neighborhood"]:
        assert (data[col] == raw.loc[data.index, col]).all()
    return raw, data.sort_values("int_id").reset_index(drop=True)


def load_or_create_split(data, split_dir, source_hash):
    split_dir.mkdir(parents=True, exist_ok=True)
    csv_path = split_dir / f"{SPLIT_NAME}.csv"
    meta_path = split_dir / f"{SPLIT_NAME}.json"
    if csv_path.exists() != meta_path.exists():
        raise ValueError("Incomplete split manifest; refusing to overwrite or redraw")
    reused = csv_path.exists()
    if reused:
        membership = pd.read_csv(csv_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if file_hash(csv_path) != meta["membership_sha256"]:
            raise ValueError("Saved split was modified; refusing to continue")
        if meta["eligible_outcomes_sha256"] != outcome_hash(data):
            raise ValueError("Eligible IDs/outcomes changed; retain this split and explicitly reconcile data")
    else:
        ordered = data.sort_values("int_id").reset_index(drop=True)
        perm = np.random.default_rng(SEED).permutation(len(ordered))
        n_test = int(np.ceil(TEST_FRACTION * len(ordered)))
        membership = ordered[["int_id"]].copy()
        membership["split"] = "train"
        membership.loc[perm[:n_test], "split"] = "test"
        # Exclusive creation prevents accidental replacement of a frozen benchmark.
        with csv_path.open("x", encoding="utf-8", newline="") as f:
            membership.to_csv(f, index=False, lineterminator="\n")
        meta = dict(
            split_id=SPLIT_NAME, created_utc=datetime.now(timezone.utc).isoformat(),
            method="Simple random intersection split; sorted int_id, NumPy default_rng permutation",
            seed=SEED, test_fraction=TEST_FRACTION, test_count=n_test,
            train_count=len(ordered)-n_test, eligible_count=len(ordered),
            geographic_blocking=False, outcome_stratification=False,
            initial_input_sha256=source_hash, eligible_outcomes_sha256=outcome_hash(data),
            membership_sha256=file_hash(csv_path),
            reuse_policy="Join future models by int_id. Never reshuffle. Compare on identical test IDs. "
                        "Reject changed eligible IDs/outcomes rather than silently changing the benchmark.",
            scope="2020-2022 total crash prediction at held-out intersections, not future-year forecasting",
            prior_analysis="The full dataset was used for an earlier exploratory fit. Both evaluated models "
                           "are now refitted from scratch without test outcomes. This is a development benchmark.")
        with meta_path.open("x", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    if (not membership.int_id.is_unique or set(membership.int_id) != set(data.int_id)
            or not set(membership.split).issubset({"train", "test"})):
        raise ValueError("Invalid split membership")
    assert membership.split.eq("test").sum() == meta["test_count"]
    assert membership.split.eq("train").sum() == meta["train_count"]
    return membership, meta, reused


def fit_model(formula, train, test, out):
    y, X = patsy.dmatrices(formula, train, return_type="dataframe", NA_action="raise")
    # Encode held-out predictors using training design information only.
    Xt = patsy.build_design_matrices([X.design_info], test, return_type="dataframe",
                                    NA_action="raise")[0]
    y = y.iloc[:, 0]
    assert np.linalg.matrix_rank(X) == X.shape[1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        init = sm.GLM(y, X, family=sm.families.Poisson()).fit(maxiter=300, tol=1e-10)
        model = sm.NegativeBinomial(y, X, loglike_method="nb2")
        first = model.fit(start_params=np.r_[init.params.to_numpy(), .5], method="bfgs",
                          maxiter=2000, gtol=1e-7, disp=False)
        fit = model.fit(start_params=first.params.to_numpy(), method="lbfgs", maxiter=2000,
                        pgtol=1e-9, factr=1e3, disp=False)
        mu = np.asarray(fit.predict(Xt))
        train_mu = np.asarray(fit.predict(X))
        ci = fit.conf_int()
        coefs = pd.DataFrame({"term":fit.params.index, "coefficient":fit.params.to_numpy(),
                              "standard_error":fit.bse.to_numpy(), "p_value":fit.pvalues.to_numpy(),
                              "ci95_low":ci.iloc[:, 0].to_numpy(), "ci95_high":ci.iloc[:, 1].to_numpy()})
        with np.errstate(over="ignore"):
            coefs["count_ratio_per_unit"] = np.exp(coefs.coefficient)
        coefs.loc[coefs.term == "alpha", "count_ratio_per_unit"] = np.nan
        coefs["interpretation"] = "Model-based inference; exploratory association"
        extreme = coefs.coefficient.abs() > 15
        coefs.loc[extreme, "interpretation"] = "Extreme coefficient; finite Wald inference unreliable"
        info = -model.hessian(fit.params.to_numpy())
    alpha = float(fit.params["alpha"])
    if not fit.mle_retvals.get("converged") or not (np.isfinite(mu).all() and (mu > 0).all() and alpha > 0):
        raise RuntimeError("Model failed convergence/prediction checks; do not report comparison")
    # Independent SciPy likelihood reconciliation on training observations.
    np.testing.assert_allclose(nbinom.logpmf(y, 1/alpha, 1/(1+alpha*train_mu)).sum(), fit.llf, atol=1e-6)
    out.mkdir(parents=True, exist_ok=True)
    coefs.to_csv(out / "coefficients.csv", index=False)
    (out / "statsmodels_summary.txt").write_text(fit.summary().as_text(), encoding="utf-8")
    diagnostics = dict(formula=formula, training_rows=len(train), test_rows=len(test),
                       training_design_columns=X.shape[1], dispersion_alpha=alpha,
                       training_log_likelihood=float(fit.llf), training_aic=float(fit.aic),
                       bfgs_converged=bool(first.mle_retvals.get("converged")),
                       lbfgs_converged=bool(fit.mle_retvals.get("converged")),
                       optimizer_loglik_difference=float(fit.llf-first.llf),
                       information_condition_number=float(np.linalg.cond(info)),
                       score_max_abs_per_observation=float(np.abs(model.score(fit.params.to_numpy())).max()/len(train)),
                       extreme_terms=coefs.loc[extreme, ["term", "coefficient", "standard_error"]].to_dict("records"),
                       warnings=list(dict.fromkeys(str(w.message) for w in caught)))
    (out / "diagnostics.json").write_text(json.dumps(json_safe(diagnostics), indent=2), encoding="utf-8")
    return mu, alpha, diagnostics


def metric_values(y, mu, alpha):
    return dict(mae=float(np.abs(y-mu).mean()), rmse=float(np.sqrt(np.mean((y-mu)**2))),
                mean_negative_log_likelihood=float(-nbinom.logpmf(y, 1/alpha, 1/(1+alpha*mu)).mean()),
                mean_poisson_deviance=float(2*np.mean(xlogy(y, y/mu)-y+mu)),
                observed_crashes=int(y.sum()), predicted_crashes=float(mu.sum()),
                predicted_to_observed_ratio=float(mu.sum()/y.sum()),
                observed_zero_fraction=float((y == 0).mean()),
                predicted_zero_fraction=float(np.mean((1+alpha*mu)**(-1/alpha))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "outputs/pgh_intersections_with_safety.csv")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/regression_holdout_v1")
    ap.add_argument("--split-dir", type=Path, default=ROOT / "data/model_splits")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source_hash = file_hash(args.input)
    raw, data = prepare_data(args.input)
    membership, meta, reused = load_or_create_split(data, args.split_dir, source_hash)
    data = data.merge(membership, on="int_id", how="left", validate="one_to_one")
    train, test = data.loc[data.split == "train"].copy(), data.loc[data.split == "test"].copy()
    assert set(train.int_id).isdisjoint(test.int_id)
    # Validate predictor support, not outcomes; never redraw the saved split.
    for col in ["neighborhood", "n_legs"]:
        unseen = set(test[col])-set(train[col])
        if unseen:
            raise ValueError(f"Test categories absent from training ({col}): {unseen}; split retained")
    print(f"Split {'reused' if reused else 'saved'}: {len(train)} train / {len(test)} test", flush=True)
    data.to_csv(args.output / "analysis_data_with_split.csv", index=False)
    raw.loc[~raw.int_id.isin(data.int_id), ["int_id", "street_names", "crashes_int"]].to_csv(
        args.output / "excluded_intersections.csv", index=False)
    predictions = test[["int_id", "street_names", "neighborhood", "crashes_int",
                        "centroid_lat", "centroid_lon", "has_argoverse_match", "scenario_count"]].copy()
    results, fitted_models = [], {}
    for name, formula in [("without_neighborhood", NO_NEIGHBORHOOD), ("with_neighborhood", FORMULA)]:
        print(f"Fitting {name} on training rows only", flush=True)
        mu, alpha, diag = fit_model(formula, train, test, args.output / name)
        fitted_models[name] = dict(mu=mu, alpha=alpha, diagnostics=diag)
        predictions[f"predicted_{name}"] = mu
        predictions[f"observed_minus_predicted_{name}"] = test.crashes_int.to_numpy()-mu
        results.append(dict(model=name, test_intersections=len(test), **metric_values(test.crashes_int.to_numpy(), mu, alpha)))
        print(json.dumps(results[-1]), flush=True)
    predictions.to_csv(args.output / "test_predictions.csv", index=False)
    comparison = pd.DataFrame(results)
    comparison.to_csv(args.output / "test_comparison.csv", index=False)
    # Identical test rows, paired bootstrap. Descriptive uncertainty assumes independent intersections.
    y = test.crashes_int.to_numpy()
    rng = np.random.default_rng(20261129)
    differences = {k:[] for k in ["mae", "rmse", "mean_negative_log_likelihood"]}
    loss = {}
    for name, model in fitted_models.items():
        mu, a = model["mu"], model["alpha"]
        loss[name] = {"mae":np.abs(y-mu), "rmse":(y-mu)**2,
                      "mean_negative_log_likelihood":-nbinom.logpmf(y, 1/a, 1/(1+a*mu))}
    for _ in range(2000):
        idx = rng.integers(0, len(y), size=len(y))
        for metric in differences:
            v = [loss[n][metric][idx].mean() for n in ["without_neighborhood", "with_neighborhood"]]
            if metric == "rmse":
                v = np.sqrt(v)
            differences[metric].append(v[0]-v[1])
    uncertainty = []
    for metric, samples in differences.items():
        uncertainty.append(dict(metric=metric, difference_without_minus_with=results[0][metric]-results[1][metric],
                                bootstrap_ci95_low=float(np.quantile(samples,.025)),
                                bootstrap_ci95_high=float(np.quantile(samples,.975)),
                                interpretation="Negative favors without neighborhood; paired test-row bootstrap, no spatial adjustment"))
    pd.DataFrame(uncertainty).to_csv(args.output / "comparison_uncertainty.csv", index=False)
    calibration = []
    for name, model in fitted_models.items():
        tmp = pd.DataFrame({"observed":y, "predicted":model["mu"]})
        tmp["bin"] = pd.qcut(tmp.predicted, 10, duplicates="drop")
        c = tmp.groupby("bin", observed=True).agg(intersections=("observed", "size"),
              observed_mean=("observed", "mean"), predicted_mean=("predicted", "mean")).reset_index()
        c["model"] = name
        calibration.append(c)
    pd.concat(calibration).to_csv(args.output / "test_calibration.csv", index=False)
    # Report which original targets happen to be in the frozen test sample.
    crosswalk_path = ROOT / "outputs/regression_initial/original_15_fitted.csv"
    if crosswalk_path.exists():
        crosswalk = pd.read_csv(crosswalk_path)[["original_rank", "original_intersection", "candidate_int_id", "match_status"]]
        crosswalk = crosswalk.merge(membership, left_on="candidate_int_id", right_on="int_id", validate="one_to_one")
        crosswalk = crosswalk.merge(predictions, on="int_id", how="left", validate="one_to_one")
        crosswalk.to_csv(args.output / "original_15_test_membership.csv", index=False)
    summary = dict(split=meta, split_reused=reused, current_input_sha256=source_hash,
                   working_model="without_neighborhood", input_rows=len(raw), eligible_rows=len(data),
                   train_rows=len(train), test_rows=len(test), excluded_rows=len(raw)-len(data),
                   training_crashes=int(train.crashes_int.sum()), test_crashes=int(test.crashes_int.sum()),
                   test_zero_crash_intersections=int(test.crashes_int.eq(0).sum()),
                   aadts_modified=False, geographic_blocking=False,
                   models={k:v["diagnostics"] for k,v in fitted_models.items()}, comparison=results,
                   paired_bootstrap=uncertainty,
                   limitations=["Random intersection holdout, not geographic or future-year validation.",
                       "Both models are train-only fits; the original full-data neighborhood fit is not evaluated on this test set.",
                       "Initial exploratory analysis used the full dataset before this split was frozen.",
                       "Repeated model selection on these test outcomes makes this a development benchmark, not an untouched final test.",
                       "Reported intervals assume independent test intersections; spatial dependence is not accounted for.",
                       "Features and AADT are used exactly as supplied; preprocessing predates the split."])
    (args.output / "comparison_summary.json").write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    notes = ["HELD-OUT COMPARISON: NB2 without vs with neighborhood", "",
             f"Frozen split: {len(train)} train; {len(test)} test; seed {SEED}.",
             "Working model: without neighborhood. Both models are refitted on training data only.",
             "AADT and all other predictors unchanged; no geographic blocking.", "",
             comparison.to_string(index=False), "", "Paired bootstrap differences (without minus with):",
             pd.DataFrame(uncertainty).to_string(index=False), "", "Fit diagnostics:",
             *[f"{k}: alpha={v['alpha']:.6f}; condition number={v['diagnostics']['information_condition_number']:.3g}; "
               f"extreme terms={v['diagnostics']['extreme_terms']}" for k,v in fitted_models.items()],
             "", "Interpretation limits:", *summary["limitations"], "",
             "Reuse data/model_splits/crash_counts_2020_2022_v1.csv by int_id for future models. Do not redraw."]
    (args.output / "comparison_report.txt").write_text("\n".join(notes), encoding="utf-8")
    assert file_hash(args.input) == source_hash, "Source input changed"
    print("Saved comparison and predictions to", args.output, flush=True)


if __name__ == "__main__":
    main()
