"""Compare non-neighborhood Poisson with NB2 on the already frozen split.

Run after compare_crash_regressions.py. Never creates or changes test membership.
"""
import json
import warnings
from compare_crash_regressions import (
    ROOT, SPLIT_NAME, NO_NEIGHBORHOOD, prepare_data, load_or_create_split,
    file_hash, json_safe, metric_values,
)
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.stats import poisson, nbinom
from scipy.special import xlogy


def main():
    source = ROOT / "outputs/pgh_intersections_with_safety.csv"
    split_dir = ROOT / "data/model_splits"
    previous = ROOT / "outputs/regression_holdout_v1"
    out = ROOT / "outputs/regression_poisson_v1"
    split_path = split_dir / f"{SPLIT_NAME}.csv"
    assert split_path.exists(), "Run the persistent split comparison first"
    before = file_hash(split_path)
    source_hash = file_hash(source)
    old_summary = json.loads((previous / "comparison_summary.json").read_text())
    assert old_summary["current_input_sha256"] == source_hash, "NB comparison used different input"
    raw, data = prepare_data(source)
    membership, meta, reused = load_or_create_split(data, split_dir, source_hash)
    assert reused
    data = data.merge(membership, on="int_id", validate="one_to_one")
    train = data.loc[data.split == "train"].copy()
    test = data.loc[data.split == "test"].copy()
    y_train, X = patsy.dmatrices(NO_NEIGHBORHOOD, train, return_type="dataframe", NA_action="raise")
    Xt = patsy.build_design_matrices([X.design_info], test, return_type="dataframe", NA_action="raise")[0]
    print(f"Poisson: {len(train)} training and {len(test)} fixed test intersections", flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = sm.GLM(y_train.iloc[:, 0], X, family=sm.families.Poisson()).fit(maxiter=300, tol=1e-10)
    assert fit.converged
    mu = np.asarray(fit.predict(Xt))
    assert np.isfinite(mu).all() and (mu > 0).all()
    prior_predictions = pd.read_csv(previous / "test_predictions.csv").set_index("int_id")
    assert set(prior_predictions.index) == set(test.int_id)
    nb_mu = prior_predictions.loc[test.int_id, "predicted_without_neighborhood"].to_numpy()
    y = test.crashes_int.to_numpy()
    np.testing.assert_array_equal(y, prior_predictions.loc[test.int_id, "crashes_int"].to_numpy())
    nb_diag = json.loads((previous / "without_neighborhood/diagnostics.json").read_text())
    assert nb_diag["formula"] == NO_NEIGHBORHOOD
    alpha = nb_diag["dispersion_alpha"]
    nb_metrics = dict(model="Negative binomial", **metric_values(y, nb_mu, alpha))
    p_metrics = dict(model="Poisson", mae=float(np.abs(y-mu).mean()),
                     rmse=float(np.sqrt(np.mean((y-mu)**2))),
                     mean_negative_log_likelihood=float(-poisson.logpmf(y, mu).mean()),
                     mean_poisson_deviance=float(2*np.mean(xlogy(y, y/mu)-y+mu)),
                     observed_crashes=int(y.sum()), predicted_crashes=float(mu.sum()),
                     predicted_to_observed_ratio=float(mu.sum()/y.sum()),
                     observed_zero_fraction=float((y == 0).mean()),
                     predicted_zero_fraction=float(np.exp(-mu).mean()))
    out.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame([nb_metrics, p_metrics])
    comparison.to_csv(out / "test_comparison.csv", index=False)
    predictions = test[["int_id", "street_names", "crashes_int"]].copy()
    predictions["predicted_negative_binomial"] = nb_mu
    predictions["predicted_poisson"] = mu
    predictions.to_csv(out / "test_predictions.csv", index=False)
    ci = fit.conf_int()
    pd.DataFrame({"term":fit.params.index, "coefficient":fit.params.to_numpy(),
                  "standard_error":fit.bse.to_numpy(), "p_value":fit.pvalues.to_numpy(),
                  "ci95_low":ci.iloc[:, 0].to_numpy(), "ci95_high":ci.iloc[:, 1].to_numpy(),
                  "count_ratio_per_unit":np.exp(fit.params.to_numpy())}).to_csv(out / "poisson_coefficients.csv", index=False)
    (out / "poisson_summary.txt").write_text(fit.summary().as_text(), encoding="utf-8")
    # Paired bootstrap of performance differences on identical rows; no spatial adjustment.
    losses = {
        "mae": (np.abs(y-mu), np.abs(y-nb_mu)),
        "rmse": ((y-mu)**2, (y-nb_mu)**2),
        "mean_negative_log_likelihood": (-poisson.logpmf(y, mu), -nbinom.logpmf(y, 1/alpha, 1/(1+alpha*nb_mu))),
    }
    rng = np.random.default_rng(20261129)
    samples = {k:[] for k in losses}
    for _ in range(2000):
        ix = rng.integers(0, len(y), size=len(y))
        for metric, (a,b) in losses.items():
            av, bv = a[ix].mean(), b[ix].mean()
            if metric == "rmse":
                av, bv = np.sqrt(av), np.sqrt(bv)
            samples[metric].append(av-bv)
    intervals = [dict(metric=k, difference_poisson_minus_nb=p_metrics[k]-nb_metrics[k],
                      ci95_low=float(np.quantile(v,.025)), ci95_high=float(np.quantile(v,.975)))
                 for k,v in samples.items()]
    pd.DataFrame(intervals).to_csv(out / "comparison_uncertainty.csv", index=False)
    np.testing.assert_allclose(poisson.logpmf(y_train.iloc[:, 0], fit.fittedvalues).sum(), fit.llf, atol=1e-6)
    assert file_hash(source) == source_hash and file_hash(split_path) == before
    diagnostics = dict(formula=NO_NEIGHBORHOOD, split_id=SPLIT_NAME, split_sha256=before,
                       split_reused=True, training_rows=len(train), test_rows=len(test),
                       input_sha256=source_hash, poisson_converged=bool(fit.converged),
                       poisson_training_pearson_dispersion=float(fit.pearson_chi2/fit.df_resid),
                       nb_dispersion_alpha=alpha, comparison=comparison.to_dict("records"),
                       paired_bootstrap_poisson_minus_nb=intervals,
                       warnings=list(dict.fromkeys(str(w.message) for w in caught)),
                       limitations=["Same development benchmark reused; not a fresh untouched final test.",
                                    "2020-2022 aggregate counts, not future-year forecasts.",
                                    "No geographic blocking. Bootstrap assumes independent intersections.",
                                    "Poisson coefficient intervals are model-based and may be too narrow under overdispersion."])
    (out / "diagnostics.json").write_text(json.dumps(json_safe(diagnostics), indent=2), encoding="utf-8")
    print(json.dumps(json_safe(diagnostics), indent=2), flush=True)


if __name__ == "__main__":
    main()
