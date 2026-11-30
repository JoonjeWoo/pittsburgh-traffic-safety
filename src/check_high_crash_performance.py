"""Read-only diagnostics from saved test predictions; no models are fitted."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'No neighborhood': 'predicted_without_neighborhood',
    'Fixed neighborhood': 'predicted_with_neighborhood',
    'Partial pooling': 'predicted_partial_pooling',
}


def summarize(frame, column):
    observed, predicted = frame.crashes_int.to_numpy(), frame[column].to_numpy()
    return dict(intersections=len(frame), observed_total=int(observed.sum()),
                predicted_total=float(predicted.sum()), observed_mean=float(observed.mean()),
                predicted_mean=float(predicted.mean()),
                mae=float(np.abs(predicted-observed).mean()),
                rmse=float(np.sqrt(np.mean((predicted-observed)**2))),
                mean_error_predicted_minus_observed=float(np.mean(predicted-observed)),
                underpredicted_intersections=int((predicted<observed).sum()),
                predicted_to_observed_ratio=float(predicted.sum()/observed.sum()) if observed.sum() else np.nan)


def main():
    source = ROOT/'outputs/regression_partial_pooling_v1/test_predictions.csv'
    out = ROOT/'outputs/high_crash_diagnostics'
    data = pd.read_csv(source)
    split = pd.read_csv(ROOT/'data/model_splits/crash_counts_2020_2022_v1.csv')
    assert data.int_id.is_unique and set(data.int_id)==set(split.loc[split.split=='test','int_id'])
    assert np.isfinite(data[list(MODELS.values())]).all().all()
    out.mkdir(parents=True,exist_ok=True)
    bins = pd.cut(data.crashes_int, [-1,0,2,4,9,np.inf], labels=['0','1-2','3-4','5-9','10+'])
    rows = []
    for band in bins.cat.categories:
        sub = data.loc[bins==band]
        if len(sub):
            for model,col in MODELS.items():
                rows.append(dict(observed_crash_band=str(band),model=model,**summarize(sub,col)))
    by_observed = pd.DataFrame(rows)
    by_observed.to_csv(out/'errors_by_observed_crashes.csv',index=False)
    high = data.loc[data.crashes_int>=5].copy()
    high_summary = pd.DataFrame([dict(model=m,**summarize(high,c)) for m,c in MODELS.items()])
    high_summary.to_csv(out/'high_crash_comparison.csv',index=False)
    high['underprediction_partial_pooling'] = high.crashes_int-high.predicted_partial_pooling
    high.sort_values('underprediction_partial_pooling',ascending=False).to_csv(
        out/'high_crash_intersections.csv',index=False)
    # Observed-count groups select on the outcome, so check calibration independently
    # using groups defined only by predicted counts. This is descriptive, not a test.
    rows = []
    for model,col in MODELS.items():
        bands = pd.cut(data[col], [0,.5,1,2,5,np.inf], right=False,
                       labels=['0-<0.5','0.5-<1','1-<2','2-<5','5+'])
        for band in bands.cat.categories:
            sub = data.loc[bands==band]
            if len(sub):
                rows.append(dict(predicted_crash_band=str(band),model=model,**summarize(sub,col)))
    by_predicted = pd.DataFrame(rows)
    by_predicted.to_csv(out/'calibration_by_predicted_crashes.csv',index=False)
    for model in MODELS:
        check = by_observed.loc[by_observed.model==model]
        assert check.intersections.sum()==len(data) and check.observed_total.sum()==data.crashes_int.sum()
    notes = [
        'HIGH-CRASH TEST DIAGNOSTICS',
        'No model fitting. Same 1,318 saved test intersections; counts cover 2020-2022.',
        'High-crash is defined here as at least 5 observed crashes; bands: 0, 1-2, 3-4, 5-9, 10+.',
        'Observed-count bands select on the outcome. Underprediction in a high-observed group is partly expected even for a calibrated model.',
        'Use predicted-count calibration bands to distinguish this selection effect from overall miscalibration.',
        'Small upper-count groups are descriptive; no significance or causal conclusions are implied.',
        'The saved test set is now a development benchmark; no new untouched test was used.',
        '', 'At least 5 observed crashes:', high_summary.to_string(index=False),
        '', 'Partial pooling, observed-count bands:',
        by_observed.loc[by_observed.model=='Partial pooling'].to_string(index=False),
        '', 'Partial pooling, predicted-count bands:',
        by_predicted.loc[by_predicted.model=='Partial pooling'].to_string(index=False),
    ]
    (out/'diagnostic_report.txt').write_text('\n'.join(notes),encoding='utf-8')
    print('\n'.join(notes))
    print('\nLargest partial-pooling underpredictions among high-crash test locations:')
    print(high.sort_values('underprediction_partial_pooling',ascending=False)[
        ['int_id','street_names','crashes_int','predicted_partial_pooling']].head(8).to_string(index=False))


if __name__=='__main__':
    main()
