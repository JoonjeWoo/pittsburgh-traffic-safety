"""Resumable citywide EB screening. Run: python src/run_eb_screening.py

Optional --stage fit|eb|shortlist (default all). Completed stages are reused.
The saved train/test membership and earlier validation results are never changed.
"""
import argparse
import json
from datetime import datetime, timezone
from fit_partial_pooling import IntegratedNB
from compare_crash_regressions import ROOT, NO_NEIGHBORHOOD, prepare_data, file_hash, json_safe
import numpy as np
import pandas as pd
import patsy
from scipy.optimize import minimize, brentq
from scipy.special import gammaln, logsumexp
from scipy.stats import gamma

OUT = ROOT/'outputs/eb_screening_v1'
SOURCE = ROOT/'outputs/pgh_intersections_with_safety.csv'
FORMULA = NO_NEIGHBORHOOD.replace('C(n_legs)', 'C(legs_group)')
STATE = OUT/'progress.json'
SHORTLIST_SCOPE = 'argoverse_covered'


def write_progress(state):
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(json_safe(state),indent=2),encoding='utf-8')
    temporary.replace(STATE)
    lines = ['CITYWIDE EB SCREENING - RESUME NOTES', '',
             'Run from project root: .venv-regression/Scripts/python.exe src/run_eb_screening.py',
             'Completed stages are reused automatically. No need to refit.', '',
             *[f'{i}. {stage}: {"COMPLETE" if stage in state["completed"] else "PENDING"}'
               for i,stage in enumerate(['fit','eb','shortlist'],1)], '',
             'Scope: all 6,586 eligible intersections, original 2020-2022 crash window.',
             'Fixed specification: NB2; Gaussian neighborhood random intercept; legs 3/4/5+.',
             'AADT values/log terms and remaining predictors unchanged.',
             'Earlier validation results and saved train/test split remain untouched.',
             'Ranking: EB mean minus neighborhood baseline excluding the target count.',
             'Shortlist: five highest EB excess values among intersections with Argoverse coverage and positive scenario counts.',
             'Global coefficients/variances are estimated on all data and held fixed in this exclusion.',
             'This is screening for investigation, not a causal estimate of preventable crashes.',
             'Final engineering/location verification remains a separate task.', '',
             'Files: full_fit.json, full_model.npz, citywide_eb_ranking.csv, top_5_candidates.csv,',
             'original_15_eb.csv, screening_notes.txt; all under outputs/eb_screening_v1/.']
    (ROOT/'EB_PROGRESS.txt').write_text('\n'.join(lines),encoding='utf-8')


def data_design():
    raw, data = prepare_data(SOURCE)
    data['legs_group'] = pd.Categorical(np.where(data.n_legs>=5,'5+',data.n_legs.astype(str)),categories=['3','4','5+'])
    yy, X = patsy.dmatrices(FORMULA,data,return_type='dataframe',NA_action='raise')
    names = sorted(data.neighborhood.unique())
    groups = data.neighborhood.map({n:i for i,n in enumerate(names)}).to_numpy()
    return raw,data,yy.iloc[:,0].to_numpy(),X,names,groups


def fit_stage(state):
    _,data,y,design,names,groups = data_design()
    X = design.to_numpy()
    center,scale = X.mean(0),X.std(0)
    center[0],scale[0] = 0,1
    Xs = (X-center)/scale
    previous = ROOT/'outputs/regression_partial_pooling_v1'
    old = np.load(previous/'quadrature_state.npz')
    assert list(pd.read_csv(previous/'fixed_coefficients.csv').term)==list(design.columns)
    beta = old['coefficients']
    start_beta = beta*scale
    start_beta[0] += center@beta
    theta = np.r_[start_beta,np.log(old['alpha']),np.log(old['sigma'])]
    checks = []
    print(f'Stage 1: refitting all {len(data)} eligible intersections',flush=True)
    for nodes in [81,161,321]:
        model = IntegratedNB(Xs,y,groups,nodes)
        result = minimize(model.evaluate,theta,jac=True,method='L-BFGS-B',
                          bounds=[(None,None)]*Xs.shape[1]+[(-7,4),(-7,2)],
                          options={'maxiter':500,'ftol':1e-12,'gtol':1e-7})
        theta = result.x
        high = IntegratedNB(Xs,y,groups,nodes*2+1)
        ll,post,b = model.evaluate(theta,details=True)
        llh,posth,bh = high.evaluate(theta,details=True)
        delta = float(np.max(np.abs(np.exp(Xs@theta[:-2])*((post@np.exp(b))-(posth@np.exp(bh)))[groups])))
        checks.append(dict(nodes=nodes,converged=bool(result.success),iterations=int(result.nit),
                           gradient_max=float(np.abs(result.jac).max()),loglik=float(llh),
                           integration_loglik_difference=float(abs(llh-ll)),max_prediction_difference=delta))
        if result.success and np.abs(result.jac).max()<1e-5 and abs(llh-ll)<.01 and delta<.001:
            break
    else:
        raise RuntimeError('Fit/integration checks failed. Stage not marked complete.')
    beta = theta[:-2]/scale
    beta[0] -= center@beta
    alpha,sigma = np.exp(theta[-2:])
    np.savez_compressed(OUT/'full_model.npz',coefficients=beta,alpha=alpha,sigma=sigma,
                        nodes=bh,log_prior_weights=high.logw,neighborhood_names=np.array(names),
                        design_columns=np.array(design.columns,dtype=str))
    pd.DataFrame({'term':design.columns,'coefficient':beta,'count_ratio_per_unit':np.exp(beta)}).to_csv(OUT/'full_coefficients.csv',index=False)
    summary = dict(formula=FORMULA+' + (1 | neighborhood)',rows=len(data),crashes=int(y.sum()),
                    neighborhoods=len(names),alpha=float(alpha),neighborhood_sd=float(sigma),
                    numerical_checks=checks,input_sha256=state['input_sha256'],
                    status='Full-data screening fit; not held-out evaluation')
    (OUT/'full_fit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    state['completed']['fit'] = {'model_sha256':file_hash(OUT/'full_model.npz')}
    write_progress(state)
    print('Stage 1 saved.',flush=True)


def eb_stage(state):
    _,data,y,design,names,groups = data_design()
    s = np.load(OUT/'full_model.npz')
    assert file_hash(OUT/'full_model.npz')==state['completed']['fit']['model_sha256']
    assert list(s['design_columns'])==list(design.columns) and list(s['neighborhood_names'])==names
    alpha = float(s['alpha']); r = 1/alpha
    mu = np.exp((design.to_numpy()@s['coefficients'])[:,None]+s['nodes'])
    ll = (gammaln(y[:,None]+r)-gammaln(r)-gammaln(y[:,None]+1)
          +r*np.log(r)+y[:,None]*np.log(mu)-(r+y[:,None])*np.log(r+mu))
    group_ll = np.vstack([ll[groups==g].sum(0) for g in range(len(names))])
    full_log = group_ll+s['log_prior_weights']
    full_log -= logsumexp(full_log,axis=1)[:,None]
    # Exact deletion of the target likelihood from neighborhood inference, with
    # fitted global parameters held fixed. No per-intersection model refits.
    loo_log = group_ll[groups]-ll+s['log_prior_weights']
    loo_log -= logsumexp(loo_log,axis=1)[:,None]
    recovered = loo_log+ll
    recovered -= logsumexp(recovered,axis=1)[:,None]
    np.testing.assert_allclose(np.exp(recovered),np.exp(full_log[groups]),atol=1e-11)
    weights = np.exp(full_log[groups])
    baseline = np.sum(np.exp(loo_log)*mu,axis=1)
    # Hierarchy: lambda|b ~ Gamma(r, rate=r/mu(b)); y|lambda ~ Poisson(lambda).
    # The site's outcome enters once in the full joint posterior.
    shape = r+y
    rate = 1+r/mu
    conditional_mean = shape[:,None]/rate
    eb = np.sum(weights*conditional_mean,axis=1)
    second = np.sum(weights*shape[:,None]*(shape[:,None]+1)/rate**2,axis=1)
    sd = np.sqrt(np.maximum(second-eb**2,0))
    assert np.isfinite(eb).all() and (eb>0).all() and (baseline>0).all()
    ranked = data.copy()
    ranked['model_baseline_loo_neighborhood'] = baseline
    ranked['eb_expected_crashes_2020_2022'] = eb
    ranked['eb_excess_crashes_2020_2022'] = eb-baseline
    ranked['eb_excess_crashes_per_year'] = (eb-baseline)/3
    ranked['eb_posterior_sd'] = sd
    ranked['prob_expected_count_exceeds_baseline'] = np.sum(weights*gamma.sf(baseline[:,None],a=shape[:,None],scale=1/rate),axis=1)
    ranked['aadts_include_class_median'] = ranked.aadt_major_source.eq('class_median')|ranked.aadt_minor_source.eq('class_median')
    ranked['complex_location_review'] = ranked.street_names.fillna('').str.contains(r'Ramp|I-\d|Brg|Busway',case=False,regex=True)
    ranked = ranked.sort_values(['eb_excess_crashes_2020_2022','int_id'],ascending=[False,True])
    ranked.insert(0,'eb_rank',np.arange(1,len(ranked)+1))
    ranked.to_csv(OUT/'citywide_eb_ranking.csv',index=False)
    # Store posterior components once for shortlist uncertainty, without refitting.
    np.savez_compressed(OUT/'eb_posterior.npz',int_id=data.int_id.to_numpy(),shape=shape,rate=rate,
                        weights=weights,baseline=baseline,eb=eb)
    state['completed']['eb'] = {'ranking_sha256':file_hash(OUT/'citywide_eb_ranking.csv'),
                               'rows':len(ranked),'validation':'LOO likelihood update recovers full posterior'}
    write_progress(state)
    print('Stage 2 saved: coherent EB ranking; neighborhood deletion check passed.',flush=True)


def shortlist_stage(state):
    assert file_hash(OUT/'citywide_eb_ranking.csv')==state['completed']['eb']['ranking_sha256']
    ranked = pd.read_csv(OUT/'citywide_eb_ranking.csv')
    covered = ranked.has_argoverse_match.astype(str).str.lower().eq('true') & ranked.scenario_count.gt(0)
    top = ranked.loc[covered].sort_values(['eb_excess_crashes_2020_2022','int_id'],ascending=[False,True]).head(5).copy()
    assert len(top)==5, 'Fewer than five intersections with Argoverse coverage'
    top.insert(0,'argoverse_rank',np.arange(1,6))
    s = np.load(OUT/'eb_posterior.npz')
    low,high = [],[]
    for int_id in top.int_id:
        i = np.flatnonzero(s['int_id']==int_id)[0]
        def cdf(x):
            return float(s['weights'][i]@gamma.cdf(x,a=s['shape'][i],scale=1/s['rate'][i]))
        upper = max(float(s['eb'][i])*2,1)
        while cdf(upper)<.975:
            upper *= 2
        low.append(brentq(lambda x:cdf(x)-.025,0,upper))
        high.append(brentq(lambda x:cdf(x)-.975,0,upper))
    top['eb_expected_ci95_low'] = low
    top['eb_expected_ci95_high'] = high
    top['recommendation_status'] = 'Priority safety-review candidate; engineering/location verification required'
    top['map_url'] = 'https://www.google.com/maps?q='+top.centroid_lat.astype(str)+','+top.centroid_lon.astype(str)
    top.to_csv(OUT/'top_5_candidates.csv',index=False)
    original = pd.read_csv(ROOT/'outputs/regression_initial/original_15_fitted.csv')
    original = original[['original_rank','original_intersection','candidate_int_id','match_status']]
    original.merge(ranked,left_on='candidate_int_id',right_on='int_id',how='left',validate='one_to_one').to_csv(OUT/'original_15_eb.csv',index=False)
    notes = [
        'CITYWIDE EMPIRICAL BAYES SCREENING', '',
        'Refit: all 6,586 eligible intersections, 2020-2022 combined. Specification unchanged except previously agreed 3/4/5+ legs and partial pooling.',
        'Ranking: EB posterior mean crash frequency minus expected frequency based on covariates and other intersections in the neighborhood.',
        'Shortlist is restricted to Argoverse-covered intersections with positive scenario counts. eb_rank retains the unrestricted citywide rank; argoverse_rank gives the covered shortlist order.',
        'For each site, remove its NB likelihood from neighborhood inference to construct the comparison baseline.',
        'The EB estimate uses the coherent joint Gamma-Poisson/Gaussian-neighborhood posterior, so the site history enters once.',
        'Global coefficients and dispersion use all observations: this is empirical Bayes screening, not fully refitted leave-one-out prediction.',
        'Excesses are three-year counts; annual values divide by 3. These are NOT predicted preventable crashes or effects of roadwork.',
        'Intervals describe latent expected frequency conditional on fitted global parameters; parameter uncertainty and ranking-selection uncertainty are excluded.',
        'No crash severity weighting was applied. Injury/VRU counts and Argoverse coverage accompany the ranking for review.',
        'AADT estimates are unchanged. Imputed counts and features from other years limit interpretation.',
        'Complex road, ramp and bridge names are review flags, not automatic exclusions. No field or imagery verification has been performed.',
        'The 310 locations missing required predictors remain excluded. Earlier validation is preserved separately.', '',
        top[['eb_rank','int_id','street_names','crashes_int','model_baseline_loo_neighborhood',
             'eb_expected_crashes_2020_2022','eb_excess_crashes_2020_2022','injury_crashes_int',
             'vru_crashes_int','has_argoverse_match','aadts_include_class_median','complex_location_review']].to_string(index=False)]
    (OUT/'screening_notes.txt').write_text('\n'.join(notes),encoding='utf-8')
    state['completed']['shortlist'] = {'selection_scope':SHORTLIST_SCOPE,'candidate_ids':top.int_id.tolist(),'candidate_file_sha256':file_hash(OUT/'top_5_candidates.csv')}
    write_progress(state)
    print('\n'.join(notes[-1:]),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['all','fit','eb','shortlist'],default='all')
    args = ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    split = ROOT/'data/model_splits/crash_counts_2020_2022_v1.csv'
    protected = {str(p.relative_to(ROOT)):file_hash(p) for p in [SOURCE,split,
                 ROOT/'outputs/regression_partial_pooling_v1/test_comparison.csv']}
    if STATE.exists():
        state = json.loads(STATE.read_text())
        assert state['protected_files']==protected, 'Input/validation changed; do not silently reuse results'
    else:
        state = {'input_sha256':file_hash(SOURCE),'protected_files':protected,'completed':{}}
    write_progress(state)
    for stage,func in [('fit',fit_stage),('eb',eb_stage),('shortlist',shortlist_stage)]:
        if args.stage not in ['all',stage]:
            continue
        if stage in state['completed'] and not (stage=='shortlist' and state['completed'][stage].get('selection_scope')!=SHORTLIST_SCOPE):
            print(f'Stage {stage} already complete; reusing saved results.',flush=True)
            continue
        if stage=='eb' and 'fit' not in state['completed']:
            raise ValueError('Complete fit stage first')
        if stage=='shortlist' and 'eb' not in state['completed']:
            raise ValueError('Complete EB stage first')
        func(state)
    assert all(file_hash(ROOT/p)==h for p,h in protected.items())


if __name__=='__main__':
    main()
