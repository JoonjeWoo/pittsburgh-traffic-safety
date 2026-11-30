"""NB2 random neighborhood intercepts, estimated by Gaussian quadrature MLE.

Run: python src/fit_partial_pooling.py
One model, no tuning sweep. Reuses the saved split and prior NB test predictions.
Integrates training-estimated neighborhood uncertainty into test means/log scores.
Legs are 3, 4, 5+. Fixed-effect uncertainty is not integrated into predictions.
"""
import json
from compare_crash_regressions import (ROOT, SPLIT_NAME, NO_NEIGHBORHOOD,
    prepare_data, load_or_create_split, file_hash, json_safe)
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.special import roots_hermitenorm, gammaln, digamma, logsumexp, xlogy
from scipy.optimize import minimize, check_grad
from scipy.stats import nbinom


class IntegratedNB:
    def __init__(self, X, y, groups, nodes=81):
        self.X, self.y, self.groups = X, y, groups
        self.indices = [np.flatnonzero(groups == g) for g in range(groups.max()+1)]
        self.z, w = roots_hermitenorm(nodes)
        self.logw = np.log(w / np.sqrt(2*np.pi))

    def evaluate(self, theta, details=False):
        beta, log_alpha, log_sigma = theta[:-2], theta[-2], theta[-1]
        r, sigma = np.exp(-log_alpha), np.exp(log_sigma)
        b = sigma*self.z
        eta = (self.X @ beta)[:, None] + b
        denom = np.logaddexp(np.log(r), eta)
        y = self.y[:, None]
        ll = (gammaln(y+r)-gammaln(r)-gammaln(y+1)
              + r*np.log(r) + y*eta - (r+y)*denom)
        group_ll = np.vstack([ll[idx].sum(axis=0) for idx in self.indices])
        log_joint = group_ll+self.logw
        group_marginal = logsumexp(log_joint, axis=1)
        posterior = np.exp(log_joint-group_marginal[:, None])
        if details:
            return group_marginal.sum(), posterior, b
        row_weights = posterior[self.groups]
        d_eta = y-(r+y)*np.exp(eta-denom)
        d_log_alpha = -r*(digamma(y+r)-digamma(r)+np.log(r)+1-denom-(r+y)*np.exp(-denom))
        gradient = np.r_[self.X.T @ (row_weights*d_eta).sum(axis=1),
                         np.sum(row_weights*d_log_alpha), np.sum(row_weights*d_eta*b)]
        return -group_marginal.sum()/len(y), -gradient/len(y)


def main():
    source = ROOT/'outputs/pgh_intersections_with_safety.csv'
    split_dir = ROOT/'data/model_splits'
    prior = ROOT/'outputs/regression_holdout_v1'
    out = ROOT/'outputs/regression_partial_pooling_v1'
    split_file = split_dir/f'{SPLIT_NAME}.csv'
    assert split_file.exists(), 'Existing split required'
    source_hash, split_hash = file_hash(source), file_hash(split_file)
    prior_summary = json.loads((prior/'comparison_summary.json').read_text())
    assert prior_summary['current_input_sha256'] == source_hash
    _, data = prepare_data(source)
    membership, meta, reused = load_or_create_split(data, split_dir, source_hash)
    assert reused
    data = data.merge(membership, on='int_id', validate='one_to_one')
    data['legs_group'] = pd.Categorical(np.where(data.n_legs >= 5, '5+', data.n_legs.astype(str)),
                                        categories=['3','4','5+'])
    train, test = data.loc[data.split=='train'].copy(), data.loc[data.split=='test'].copy()
    names = sorted(train.neighborhood.unique())
    group = {name:i for i,name in enumerate(names)}
    assert set(test.neighborhood).issubset(group)
    groups = train.neighborhood.map(group).to_numpy()
    test_groups = test.neighborhood.map(group).to_numpy()
    formula = NO_NEIGHBORHOOD.replace('C(n_legs)', 'C(legs_group)')
    yy, design = patsy.dmatrices(formula, train, return_type='dataframe', NA_action='raise')
    test_design = patsy.build_design_matrices([design.design_info], test, return_type='dataframe')[0]
    X, Xt, y = design.to_numpy(), test_design.to_numpy(), yy.iloc[:,0].to_numpy()
    # Numerical reparameterization only; back-transform coefficients to original units.
    center, scale = X.mean(axis=0), X.std(axis=0)
    center[0], scale[0] = 0, 1
    assert (scale > 0).all()
    Xs, Xts = (X-center)/scale, (Xt-center)/scale
    init = sm.GLM(y, Xs, family=sm.families.NegativeBinomial(alpha=1)).fit()
    theta = np.r_[init.params, np.log(.9), np.log(.3)]
    model = IntegratedNB(Xs, y, groups)
    gradient_error = check_grad(lambda t:model.evaluate(t)[0], lambda t:model.evaluate(t)[1],
                                theta, direction='random', rng=np.random.default_rng(42))
    assert gradient_error < 1e-4, gradient_error
    bounds = [(None,None)]*Xs.shape[1]+[(-7,4),(-7,2)]
    print(f'Fitting partial pooling: {len(train)} train, {len(test)} test, {len(names)} neighborhoods', flush=True)
    fits = []
    # Higher resolution is an integration-accuracy check, not another specification.
    for nodes in [81,161,321]:
        model = IntegratedNB(Xs, y, groups, nodes)
        result = minimize(model.evaluate, theta, jac=True, method='L-BFGS-B', bounds=bounds,
                          options={'maxiter':500, 'ftol':1e-12, 'gtol':1e-7})
        theta = result.x
        check = IntegratedNB(Xs, y, groups, nodes*2+1)
        ll, post, b = model.evaluate(theta, details=True)
        check_ll, check_post, check_b = check.evaluate(theta, details=True)
        means = np.exp(Xts@theta[:-2])*(post@np.exp(b))[test_groups]
        check_means = np.exp(Xts@theta[:-2])*(check_post@np.exp(check_b))[test_groups]
        error = abs(check_ll-ll)
        prediction_error = float(np.max(np.abs(means-check_means)))
        fits.append(dict(nodes=nodes, success=bool(result.success), message=str(result.message),
                         iterations=int(result.nit), log_likelihood=float(ll),
                         max_abs_gradient=float(np.abs(result.jac).max()),
                         higher_resolution_likelihood_difference=float(error),
                         higher_resolution_max_prediction_difference=prediction_error))
        print(json.dumps(fits[-1]), flush=True)
        if result.success and np.abs(result.jac).max() < 1e-5 and error < .01 and prediction_error < .001:
            model, post, b, means = check, check_post, check_b, check_means
            break
    else:
        raise RuntimeError('Fit/integration checks did not pass; do not report test scores')
    alpha, sigma = np.exp(theta[-2:])
    ytest = test.crashes_int.to_numpy()
    component_mu = np.exp((Xts@theta[:-2])[:,None]+b)
    with np.errstate(divide='ignore'):
        log_post = np.log(post[test_groups])
    test_log_prob = logsumexp(log_post+nbinom.logpmf(ytest[:,None], 1/alpha,
                                                  1/(1+alpha*component_mu)), axis=1)
    zero_prob = np.sum(post[test_groups]*(1+alpha*component_mu)**(-1/alpha), axis=1)
    metrics = dict(model='partial_pooling_grouped_legs', test_intersections=len(test),
                   mae=float(np.abs(ytest-means).mean()), rmse=float(np.sqrt(np.mean((ytest-means)**2))),
                   mean_negative_log_likelihood=float(-test_log_prob.mean()),
                   mean_poisson_deviance=float(2*np.mean(xlogy(ytest,ytest/means)-ytest+means)),
                   observed_crashes=int(ytest.sum()), predicted_crashes=float(means.sum()),
                   predicted_to_observed_ratio=float(means.sum()/ytest.sum()),
                   observed_zero_fraction=float((ytest==0).mean()), predicted_zero_fraction=float(zero_prob.mean()))
    old_predictions = pd.read_csv(prior/'test_predictions.csv').set_index('int_id').loc[test.int_id]
    np.testing.assert_array_equal(old_predictions.crashes_int.to_numpy(), ytest)
    assert len(old_predictions)==meta['test_count']
    old_metrics = pd.read_csv(prior/'test_comparison.csv')
    for old_name in ['without_neighborhood','with_neighborhood']:
        old_mu = old_predictions['predicted_'+old_name].to_numpy()
        np.testing.assert_allclose(np.abs(old_mu-ytest).mean(), old_metrics.set_index('model').loc[old_name,'mae'])
    out.mkdir(parents=True, exist_ok=True)
    comparison = pd.concat([old_metrics,pd.DataFrame([metrics])], ignore_index=True)
    comparison.to_csv(out/'test_comparison.csv', index=False)
    predictions = old_predictions.reset_index()
    predictions['predicted_partial_pooling'] = means
    predictions['log_predictive_probability_partial_pooling'] = test_log_prob
    predictions.to_csv(out/'test_predictions.csv', index=False)
    beta = theta[:-2]/scale
    beta[0] -= np.sum(center*beta)
    pd.DataFrame({'term':design.columns,'coefficient':beta,'count_ratio_per_unit':np.exp(beta)}).to_csv(
        out/'fixed_coefficients.csv',index=False)
    mean_b = post@b
    sd_b = np.sqrt(np.maximum(post@(b*b)-mean_b**2,0))
    pd.DataFrame({'neighborhood':names,'training_intersections':np.bincount(groups),
                  'training_crashes':np.bincount(groups,weights=y),
                  'posterior_mean_log_intercept':mean_b,'posterior_sd_log_intercept':sd_b,
                  'posterior_mean_count_multiplier':post@np.exp(b)}).to_csv(out/'neighborhood_effects.csv',index=False)
    np.savez_compressed(out/'quadrature_state.npz', coefficients=beta, alpha=alpha, sigma=sigma,
                         neighborhood_names=np.array(names), posterior_weights=post, random_intercept_nodes=b)
    diagnostics = dict(formula=formula+' + (1 | neighborhood)', method='NB2 GLMM, Gaussian random intercept; marginal maximum likelihood by Gauss-Hermite quadrature',
                        train_rows=len(train),test_rows=len(test),neighborhoods=len(names),
                        nb_dispersion_alpha=float(alpha), neighborhood_sd=float(sigma),
                        gradient_check_error=float(gradient_error),numerical_checks=fits,
                        prediction_integration_nodes=len(b),input_sha256=source_hash,split_sha256=split_hash,
                        split_reused=True, aadt_modified=False, geographic_blocking=False,
                        test_outcomes_used_for_fitting=False,
                        predictions='Mean and NB-mixture log score integrate neighborhood effects conditional on training observations; fixed parameters held at MLE',
                        limitations=['Two changes together: cannot attribute score changes uniquely to pooling or leg grouping.',
                                     'Repeatedly used development test set; no new untouched evaluation.',
                                     'No coefficient confidence intervals computed; no spatial dependence correction.'],
                        comparison=comparison.to_dict('records'))
    (out/'diagnostics.json').write_text(json.dumps(json_safe(diagnostics),indent=2),encoding='utf-8')
    assert file_hash(source)==source_hash and file_hash(split_file)==split_hash
    print(comparison.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
