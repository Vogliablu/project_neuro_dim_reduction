"""Cross-check released outputs and publish animal-specific descriptive summaries."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .corrected_audit import OUT, ROOT
from .corrected_figures import trajectories, demixed, geometry, multisession
from .population_data import PILOTS
from .tdr import fit_tdr, vector_angle, PAIRS
from .tdr_statistics import angular_contrast

PRIMARY = 'good_mua'
MULTI = OUT/'multisession'


def table(df):
    def fmt(value):
        if pd.isna(value):
            return '—'
        if isinstance(value, (float, np.floating)):
            return f'{value:.3f}'
        return str(value).replace('|','/')
    return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'---|'*len(df.columns)] +
                     ['| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None)])


def aggregate(elig):
    models = {m:[] for m in ['pca','dpca','tdr']}
    angles, sensitivity, checks = [],[],[]
    for row in elig[elig.status=='eligible'].itertuples():
        folder = OUT/row.method/row.session/row.population
        base = OUT/'validation'/row.session
        summary = pd.read_csv(folder/'summary.csv')
        models[row.method].append(summary)
        ids = pd.read_csv(base/'units.csv')
        with np.load(folder/'model.npz') as m, np.load(base/'features.npz') as z:
            cols = pd.Index(ids.unit_id).get_indexer(m['units'])
            assert len(cols)==row.n_units and len(set(cols))==len(cols) and min(cols)>=0
            if row.population=='good':
                assert ids.quality.iloc[cols].eq('good').all()
            b = pd.read_csv(base/'behavior.csv.gz')
            rows = m['rows']
            assert len(rows)==row.n_trials and np.all(np.diff(rows)>0)
            y = b.iloc[rows][['player','reward']].to_numpy()
            def rates(event):
                ix=pd.Index(z[event+'_rows']).get_indexer(rows)
                assert (ix>=0).all() and z[event+'_valid'][ix][:,cols].all()
                return z[event+'_counts'][ix][:,:,cols]*10.
            if row.method=='pca':
                x = np.concatenate([rates('navigation'),rates('feedback')],axis=1)
                for r in (0,1):
                    for o in (0,1):
                        avg=x[(y==[1-r,1-o]).all(1)].mean(0)
                        project=((avg-m['mean'])/m['scale']-m['center'])@m['components'].T
                        np.testing.assert_allclose(project,m['trajectories'][r,o],atol=1e-10)
                assert np.isclose(pd.read_csv(folder/'spectrum.csv').variance_fraction.sum(),1)
            elif row.method=='dpca':
                x = (rates('feedback')-m['mean'])/m['scale']
                for r in (0,1):
                    for o in (0,1):
                        np.testing.assert_allclose(x[(y==[1-r,1-o]).all(1)].mean(0).T,m['tensor'][:,r,o],atol=1e-10)
                assert np.isclose(pd.read_csv(folder/'variance.csv').target_variance_fraction.sum(),1)
            else:
                ix=pd.Index(z['feedback_rows']).get_indexer(rows)
                exact=z['tdr_counts'][ix][:,cols]
                np.testing.assert_array_equal(exact, rates('feedback').sum(1)/10)
                fit=fit_tdr(exact,b.iloc[rows])
                np.testing.assert_allclose(fit.axes,m['axes'],atol=1e-10)
                np.testing.assert_allclose(list(fit.angles().values()),[vector_angle(m['display'][:,i],m['display'][:,j]) for i,j in PAIRS])
                draws=pd.read_csv(folder/'bootstrap.csv.gz')
                a=pd.read_csv(folder/'angles.csv').drop(columns='population')
                for pair in fit.angles():
                    samples=draws[draws.pair==pair].groupby('variant').degrees
                    a[pair+'_low']=a.variant.map(samples.quantile(.025))
                    a[pair+'_high']=a.variant.map(samples.quantile(.975))
                folds=pd.read_csv(folder/'geometry_folds.csv')
                a['successful_geometry_folds']=folds.status.eq('complete').sum()
                angles.append(a.assign(session=row.session,subject=row.subject,date=row.date,population=row.population))
                for variant,field in [('tokens_only','captured_tokens'),('duration_only','trial_duration')]:
                    record=dict(session=row.session,subject=row.subject,date=row.date,population=row.population,variant=variant)
                    try:
                        adjusted=fit_tdr(exact,b.iloc[rows],nuisance_columns=(field,)).angles()
                        record.update(**adjusted,delta_degrees=angular_contrast(adjusted),status='complete')
                    except ValueError as exc:
                        record['status']=str(exc)
                    sensitivity.append(record)
                if summary.forecast_n.item()>0:
                    preds=pd.read_csv(folder/'forecasts.csv')
                    assert preds.row.is_unique and b.forecast_eligible.iloc[preds.row].all()
                    assert (b.reward.iloc[preds.row]==0).all()
                    np.testing.assert_array_equal(preds.switch,b.switch_next.iloc[preds.row])
                    f=pd.read_csv(folder/'forecast_folds.csv').dropna(subset='first_test_row')
                    assert (f.first_test_row-f.last_train_row>5).all()
            checks.append(dict(session=row.session,population=row.population,method=row.method,
                               verified_against_event_features=True))
    models={m:pd.concat(arr,ignore_index=True) for m,arr in models.items()}
    for m,df in models.items():
        df.to_csv(OUT/m/'session_results.csv',index=False)
    all_angles=pd.concat(angles,ignore_index=True)
    all_angles.to_csv(MULTI/'session_angles.csv',index=False)
    single=pd.DataFrame(sensitivity)
    single.to_csv(MULTI/'individual_covariates.csv',index=False)
    pd.DataFrame(checks).to_csv(MULTI/'model_checks.csv',index=False)
    return models,all_angles,single


def validation(audit):
    triples=[]
    for session in audit.session:
        base=OUT/'validation'/session
        ledger=pd.read_csv(base/'window_ledger.csv.gz')
        for event,g in ledger.groupby('event'):
            triples.append(dict(session=session,event=event,total=len(g),supported=g.event_support.sum(),
                                covered=g.recording_covered.sum(),before_next=g.before_next_navigation.sum(),
                                eligible=g.physical_eligible.sum()))
    w=pd.DataFrame(triples)
    w.to_csv(OUT/'validation/event_availability.csv',index=False)
    selected=audit[audit.date.isin([20221220,20221222,20221223,20230113,20230125,20230228,20230315,20230317])]
    detail=selected[['session','nwb_event_bound_failure_trials','feedback_corrected_trials','navigation_relative_drift_ms_per_hour','targeted_cells']].copy()
    detail.columns=['Recording','NWB-bound conflicts','Provider-corrected feedback trials','Onset slope (ms/h)','Compared spike cells']
    byevent=w.groupby('event').eligible.sum()
    text=f"""# Validation of the 47 corrected neural recordings

All 19 Lalo and 28 Offenbach files loaded and had exactly one archive NWB match. Each of the {audit.n_trials.sum():,} recording-trials also matched the dated social-task CSV by trial number and original trial ID. Simultaneous dyad recordings can share behavioral trials. Role was recoded relative to the implanted animal (Lalo agent 1, Offenbach agent 0). Outcome, both choices, acting-player choice, integer touched-token count and source switch sequences agreed. Units matched by original NWB ID, quality, cluster ID and name.

The adapter verified ragged offsets, array dimensions, per-trial recorded-bin counts, 100 ms width, 10 ms step, centers and full-window endpoints. The last full window ended within one step of feedback +3 s. Across {audit.total_bins.sum():,} overlapping bins and {(audit.total_bins*audit.n_units).sum():,} stored unit-bin cells, every rate was finite and agreed with count / 0.1 at stored precision. The 46 sessions with recording bounds had full coverage. The {int(audit.unknown_coverage_bins.sum()):,} bins in Offenbach December 23 still lack recording bounds. Finite values alone cannot certify a recording interval.

The source-spike check sampled 12 evenly spaced trials per recording and seven grid locations per trial, with all covered units at each location. All {audit.targeted_cells.sum():,} compared cells agreed exactly. Unknown coverage contributed zero comparisons. Separately, every extracted event window was recounted from NWB spikes, and its disjoint bin sum reproduced the single direct interval count. [Session audit and input fingerprints](validation/session_audit.csv) · [Event availability](validation/event_availability.csv)

## Clock provenance and discrepancies

The provider identifies the stored navigation onset and feedback times as synchronized to the Open Ephys spike clock. This analysis used both arrays directly. No acquisition-TTL ledger was available for independent confirmation. Seven NWBs retain incompatible epoch-sized trial bounds on {audit.nwb_event_bound_failure_trials.sum():,} recording-trials. Their matched labels, local HDF5 chronology and spike checks permit descriptive event-aligned fits under the provider's statement. Forecasts require an additional comparable trial boundary.

Two exports declare that a **positive** navigation-off TTL residual above 1 s was omitted when the provider calculated feedback. Their recorded correction counts were 277 (December 20) and 310 (December 22). The loader compared the declared count, rule and result against the stored feedback field. Maximum formula error was {audit.feedback_formula_max_error_s.max():.3g} s. There were {audit.nav_off_ttl_residual_over_one_step_trials.sum():,} residuals larger than one step in absolute value, including residuals omitted by the provider. The original residuals remain in each session's behavior table.

The slope below compares elapsed neural time with elapsed behavioral time from the first matched event. It describes relative clock progression. No timezone reinterpretation, offset or fitted slope entered extraction. The previously reported onset drifts persist for both January 25 recordings and Offenbach January 13.

{table(detail)}

## Physical support

A window must fit the stored analysis interval, reported recording extent and end by the next navigation onset. A 500 ms navigation window must also end by navigation offset and feedback. The final trial of each recording lacks the next boundary and is excluded. Candidate support yielded {byevent.navigation:,} navigation and {byevent.feedback:,} feedback recording-trials. Each ledger retains the original row and explains missing support. The 46 covered recordings had valid stored activity in every cell. Bin intervals include the left edge and exclude the right. Navigation bin centers are 50–450 ms and feedback centers are 50–550 ms. The 600 ms count is taken directly from the source spike train. Overlapping stored windows serve as validation samples.

Chen et al. use a 600 ms post-outcome response, and their released actor/observer TDR code selects 0–0.6 s for feedback. The 500 ms navigation-onset epoch is this project's exploratory window. Navigation follows the animals' choices and has a different interpretation from the prior choice-contact alignment. The current shared PCA basis gives each retained 100 ms observation equal weight (five navigation bins and six feedback bins per trial). [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/) · [Author window implementation](../../data/reference/chen_tdr/pyTdr/actor_observer_angles_labeled.py) · [Prior window policy](../full_dataset_event_validation/event_window_policy.md)

## Compatibility and reproduction

The strict legacy loader remains available. The corrected workflow explicitly enables provider timing and validates both observed formula strings. The ragged-to-fixed adapter uses physical windows, then calls the existing PCA, canonical ridge dPCA and biological TDR implementations. Raw inputs were opened read-only. The audit records HDF5 SHA-256 and source archive member CRCs. The analyses did not require the superseded HDF5 files. Two legacy regression fixtures now include the committed digests of four presentation exports added after the historical manifests. Every earlier manifest entry is still checked byte for byte. The full regression suite can be run with `.venv/bin/python -m pytest -q`. [Regression results](validation/regression_tests.txt)

Run the following stages from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/20_corrected_population.py audit
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/20_corrected_population.py pilot
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/20_corrected_population.py cohort
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/20_corrected_population.py report
```
"""
    (OUT/'validation_report.md').write_text(text)


def summaries(elig, models, angles, single):
    counts=elig[elig.status=='eligible'].groupby(['population','method','subject']).size().unstack(fill_value=0)
    counts.to_csv(MULTI/'eligible_counts.csv')
    medians=[]
    for method,fields in [('pca',['pc1','pc2','participation_ratio']),
                          ('dpca',['template_r2','balanced_r2','role','outcome','time','role_outcome','role_time','outcome_time','role_outcome_time']),
                          ('tdr',['actor_outcome__observer_outcome','actor_outcome__switch_evidence','observer_outcome__switch_evidence','delta_degrees','incremental_auc'])]:
        for (pop,sub),group in models[method].groupby(['population','subject']):
            for field in fields:
                v=group[field].dropna()
                if len(v):
                    medians.append(dict(subject=sub,population=pop,method=method,measure=field,
                                        sessions=len(v),median=v.median(),q25=v.quantile(.25),q75=v.quantile(.75),minimum=v.min(),maximum=v.max()))
    pd.DataFrame(medians).to_csv(MULTI/'animal_summaries.csv',index=False)
    pri={k:v[v.population==PRIMARY] for k,v in models.items()}
    report=[]
    for sub in ('Lalo','Offenbach'):
        p,d,t=[pri[m][pri[m].subject==sub] for m in ('pca','dpca','tdr')]
        report.append({'Animal':sub,'PC1 (%)':100*p.pc1.median(),'Participation ratio':p.participation_ratio.median(),
                       'Template R²':d.template_r2.median(),'Balanced R²':d.balanced_r2.median(),
                       'Actor–observer (°)':t.actor_outcome__observer_outcome.median(),
                       'Actor–SE (°)':t.actor_outcome__switch_evidence.median(),
                       'Observer–SE (°)':t.observer_outcome__switch_evidence.median(),'Δ (°)':t.delta_degrees.median()})
    primary=angles[(angles.population==PRIMARY)&(angles.variant=='primary')]
    all_primary=angles[angles.population==PRIMARY]
    effects=[]
    for (sub,var),g in all_primary.groupby(['subject','variant']):
        effects.append({'Animal':sub,'Model':var,'Sessions':len(g),'Median Δ (°)':g.delta_degrees.median(),
                        'Δ > 0':(g.delta_degrees>0).sum(),'95% interval above 0':(g.delta_ci_low>0).sum(),
                        '95% interval below 0':(g.delta_ci_high<0).sum()})
    paired=angles[angles.variant=='primary'].pivot(index='session',columns='population',values='delta_degrees').dropna()
    signs=((paired.good>0)!=(paired.good_mua>0)).sum()
    forecast=pri['tdr'][pri['tdr'].forecast_n>0]
    predictions=[]
    for sub,g in forecast.groupby('subject'):
        predictions.append({'Animal':sub,'Sessions':len(g),'Scored trials':g.forecast_n.sum(),
                            'SE AUC':g.se_auc.median(),'Behavior AUC':g.behavior_auc.median(),
                            'Combined AUC':g.combined_auc.median(),'Incremental AUC':g.incremental_auc.median(),
                            'Δ Brier improvement':g.brier_improvement.median()})
    old=pd.read_csv(ROOT/'results/alignment_qc_replication/session_results.csv')
    old=old[(old.population=='coverage90')&(old.variant=='primary')].copy()
    old['corrected_key']='sub-'+old.session.str.replace('_','_ses-')
    old=old.merge(primary[['session','delta_degrees','delta_ci_low','delta_ci_high']].rename(
        columns={'session':'corrected_key','delta_degrees':'corrected_deg','delta_ci_low':'corrected_low','delta_ci_high':'corrected_high'}),
        on='corrected_key',how='left')
    old[['session','delta_degrees','corrected_deg','corrected_low','corrected_high']].to_csv(MULTI/'prior_comparison.csv',index=False)
    pilot_table=elig[(elig.session.isin(PILOTS)) & (elig.population==PRIMARY)].pivot(index='session',columns='method',values='status')
    for m,key in [('pca','participation_ratio'),('dpca','template_r2'),('tdr','delta_degrees')]:
        pilot_table[key]=pri[m].set_index('session')[key]
    pilot_angles=primary[primary.session.isin(PILOTS)][['session','n_base_trials','actor_outcome__observer_outcome','actor_outcome__switch_evidence','observer_outcome__switch_evidence','delta_degrees','delta_ci_low','delta_ci_high']]
    pilot_report=f"""# Four-recording pilot

The January 20 recordings provide matched behavioral chronology in two independent neural populations. Lalo February 28 and Offenbach March 17 were chosen by date and animal before any neural fitting. Good + MUA is the primary population throughout and good-only is a prespecified sensitivity.

{table(pilot_table.reset_index())}

{table(pilot_angles)}

The archived January 20 event extractions also reproduce exactly by trial ID, unit ID, role, outcome and every spike count for both unit selections. Both January 20 recordings contributed 452 joint navigation/feedback trials for PCA and 485 feedback trials for dPCA/TDR input. Shared trial chronology reverses the actor role across the two animals. This makes the pair useful for checking labels. Each session has its own units, normalization and axes.

The pilot validated the numerical workflow and identified local exclusions. Lalo January 20 passed all three methods. Offenbach January 20 dPCA encountered constant unit 42 in an inner training fold. Lalo February 28 and Offenbach March 17 each had training-constant units in PCA and dPCA. Their TDR full fits passed. No unit was dropped to rescue these fits. Successful outputs reproduce from their source features, including the complete PCA variance spectrum, dPCA variance partition, TDR dot products and paired Δ angles. The pilot gate accepted identified, reproducible local exclusions and required a successful numerical example of each method before extending it. [Pilot checks](pilot_checks.csv) · [Trial counts and exact local exclusions](pilot_eligibility.csv)

Forecasts were possible on the two January 20 recordings. For Lalo February 28 and Offenbach March 17 the epoch-sized NWB bounds prevented certification that a 600 ms response predated the next choice. TDR's retrospective switch-distance target remained available. The sign of a fitted angle or a held-out score was never an eligibility condition.
"""
    (OUT/'pilot_report.md').write_text(pilot_report)
    summary_table=pd.DataFrame(report)
    delta_compare=single[(single.population==PRIMARY)&(single.status=='complete')].pivot(index='session',columns='variant',values='delta_degrees').join(primary.set_index('session').delta_degrees)
    cond_names=['role','outcome','time','role_outcome','role_time','outcome_time','role_outcome_time']
    v=pri['dpca'].groupby('subject')[cond_names].median()*100
    v.columns=[s.replace('_',' × ') for s in v.columns]
    counts=counts.reset_index()
    counts['Total']=counts.Lalo+counts.Offenbach
    n_weak=(primary.n_valid<150).sum()
    previous=old[['session','delta_degrees','corrected_deg','corrected_low','corrected_high']].copy()
    previous.columns=['Session','Previous Δ (°)','Corrected Δ (°)','Corrected 95% lower','Corrected 95% upper']
    compact=pri['dpca'].template_r2
    dpbal=pri['dpca'].balanced_r2.notna().sum()
    final=f"""# Corrected neural population analyses

The corrected export matched the behavioral sources for all **47 recordings from two animals**. Good + MUA supported **{len(pri['pca'])} PCA, {len(pri['dpca'])} dPCA and {len(pri['tdr'])} descriptive TDR fits**. The median observer–SE minus actor–SE angle was positive in each animal, with substantial differences across sessions and after behavioral adjustment. Held-out forecasts showed little evidence that adding switch-evidence activity improved prediction over behavior.

## Eligibility

{table(counts)}

Each count is a recording satisfying that method and population's gates. Dates shared by both animals can contain the same behavior. All models use simultaneous, session-specific units. Session summaries are unweighted within-animal descriptions. No animal-population test was performed. [All 282 eligibility decisions, cell counts and exclusion reasons](session_eligibility.csv)

- **Input and windows.** Require unique subject/date/NWB/CSV matches, exact identifiers and behavioral labels, verified ragged arrays, known recording extent, valid activity and complete half-open physical support. The next HDF5 navigation must be known and occur after the window ends or at its end. Navigation [0, 0.5) s must end by navigation offset and feedback. Feedback [0, 0.6) s uses six source-spike intervals or one direct count. PCA intersects the two trial sets. dPCA and TDR use feedback trials. Chronology and behavioral targets retain the original rows through neural exclusions. Offenbach December 23 lacks coverage for every method. [Validation report](validation_report.md)
- **Shared fitting gates.** Require ≥12 trials in each current role × outcome cell and all four cells in five chronological outer partitions. Purge five original rows adjacent to each held-out block and check train/test recording intervals for overlap. Fit good-only and good + MUA independently, retaining the full quality-selected unit set. A zero-variance unit blocks any fit whose normalization needs it. Eligibility never depends on the direction of an effect.
- **PCA.** Require ≥2 units and nonconstant features for the full fit and all five training folds. Standardize each unit across all trial-bin observations in the fitting set. Use one basis for all four means and both epochs. Retain all eigenvalues. Participation ratio is (Σλ)²/Σλ². The 95% percentile intervals redraw contiguous ten-original-trial blocks 200 times, refitting the standardized covariance.
- **dPCA.** Require ≥3 units and all four role × outcome cells in all training and validation partitions. Use the canonical ridge reduced-rank solver, equal-weight cell means and the seven time, role, outcome and interaction marginalizations. Nested blocked CV tunes λ on three inner folds from 0, .001, .01, .1, 1 and 10. Normalization and templates are fitted on training trials only. A separate equal-count sensitivity subsamples all four cells within each outer train and test block. It requires ≥3 trials per cell after partitioning. The primary held-out template R² is 1 − summed test SSE / summed test baseline SS. Per-session variance shares have 100 ten-trial-block bootstrap draws with new normalization and cell means. Fold ranges describe score variability.
- **TDR.** Require ≥3 units, nonconstant full-fit counts, full-rank designs and identifiable coefficient columns. Within each role require >5 observations per outcome × acting-player choice cell. Require >10 per capped switch distance × choice cell. The outcome coefficient points from reward (0) toward omission (1). The switch-evidence target is −min(observed actor-referenced distance, 3), increasing toward a switch. It uses each recorded animal's next choice relative to the preceding acting player's choice. Unobserved endpoints are censored. Fit three separate OLS models on common z-scored direct counts, with acting-player left/right choice (−1/+1) and intercept. Use positive-diagonal QR of target and choice within each regression. Compare the three target directions directly. Δ = observer–SE angle − actor–SE angle. A positive Δ places the actor-outcome direction closer to SE. Five purged chronological fold fits reconstruct switch labels within training partitions. Descriptive eligibility uses the full fit. Fold failures are reported separately.
- **Within-session uncertainty.** TDR uses 200 draws of adjacent three-switch-episode clusters, preserving trial vectors. Both Δ angles use the same fit and draw. Unknown endpoints leave the bootstrap but remain eligible for full-fit outcome regressions. Conditional percentile intervals use the successful draws, with valid/attempted counts and failed fits published. {n_weak} primary recordings had fewer than 150 successful draws, with a minimum of {primary.n_valid.min()}. Those intervals deserve particular caution. Seeds start at 2026.

## Session estimates by animal

Cells below are medians across eligible recordings of each animal. Δ is calculated within each recording before taking its median.

{table(summary_table)}

For feedback dPCA, held-out template R² ranged from {compact.min():.3f} to {compact.max():.3f} across primary recordings. Equal-count validation was available for {dpbal}/{len(compact)}. The seven columns below give median fractions of centered condition-mean variance in percent. A session's fractions sum to 100%. Separately computed medians need not. Task-related separation is descriptive and does not establish causality. [PCA results](pca/session_results.csv) · [dPCA results](dpca/session_results.csv)

{table(v.reset_index())}

## TDR robustness

{table(pd.DataFrame(effects))}

The good-only and good + MUA primary Δ signs differed in {signs}/{len(paired)} matched recordings. Across both animals, median absolute changes from adding touched tokens alone or duration alone were {abs(delta_compare.tokens_only-delta_compare.delta_degrees).median():.1f}° and {abs(delta_compare.duration_only-delta_compare.delta_degrees).median():.1f}°, respectively. The joint adjustment is shown above. Tokens and duration can themselves depend on behavior and reward. Adjustment measures sensitivity and leaves movement, sensory and outcome-related confounding unresolved. Quality labels come from the source sorting metadata. Low trial counts or intermittent unit activity can affect which sessions pass each method. [All three pairwise angles and within-session intervals](multisession/session_angles.csv) · [Separate covariate sensitivities](multisession/individual_covariates.csv)

## Held-out next-choice prediction

Predictions were scored only on unrewarded trials where feedback +600 ms fell within a comparable NWB trial interval and before the next trial start. Each fit trained on earlier blocks only, with five original rows of separation. The switch axis, scaling and all three logistic readouts used training trials only. Future choices and distances entered supervised labels only. Behavior used current recorded and acting choices, recorded role and tokens touched during navigation. Final trial duration was excluded from forecasting. Test labels were censored at block boundaries. At least two training classes and ten training switches were required, together with the training TDR cell/rank criteria. The first block has no preceding training data.

{table(pd.DataFrame(predictions))}

The AUC entries are within-animal medians of per-session estimates, each pooling that recording's available forward predictions. {int((forecast.forecast_folds==1).sum())}/{len(forecast)} evaluated primary recordings contributed only one test block. Uncertainty redraws ten-original-trial blocks of the scored predictions 200 times, conditional on fitted models. Differences use the same held-out trials for both models. Sample counts, failed folds, probabilities, incremental AUC and Brier changes are saved per session. The clock-conflict sessions cannot support the additional pre-next-trial gate. [TDR and forecast results](tdr/session_results.csv)

## Comparison with the prior four-session analysis

{table(previous)}

The prior primary angles were positive in three of four recordings and their bootstrap intervals were wholly positive in two. Lalo February 23 and Offenbach January 9 have no corrected HDF5 input. For the two shared recordings, the earlier analysis used coverage-selected columns and a joint choice/feedback cohort. The corrected analysis uses source good + MUA labels and all eligible feedback trials. The December 20 feedback formula also changed on 277 trials. These differences prevent attributing a change in angle uniquely to clock correction. The older incremental AUC intervals all included zero. The new analysis uses forward-only training, a forecast-time gate and different available behavioral covariates. [Prior results](../alignment_qc_replication/REPORT.md) · [Matched comparison](multisession/prior_comparison.csv)

## Figures for the presentation

1. Open with the January 20 trajectories. Each row is a different recording, with a shared basis across the two columns. [PCA trajectories](pca/january20_trajectories.png)
2. Show the Lalo January 20 feedback components beside the variance partition. The whiskers are conditional bootstrap intervals. [dPCA components and variance](dpca/january20_components.png)
3. Introduce the three directions with the actual pairwise plane angles. Each plane uses arbitrary display coordinates and the original neural inner product. [TDR geometry](tdr/january20_geometry.png)
4. Use the by-animal Δ plot for the main cross-recording result. Then show the changes under unit selection and covariate adjustment. [Session angles](multisession/delta_by_recording.png) · [Sensitivity](multisession/sensitivity.png)
5. Use the walk-forward prediction plot to distinguish a descriptive angular association from prediction of a later choice. [Held-out prediction](multisession/heldout_prediction.png)

Every figure has a matching SVG and 320 dpi PNG. [Pilot report](pilot_report.md) · [Within-animal medians and interquartile ranges](multisession/animal_summaries.csv) · [Model reproduction checks](multisession/model_checks.csv)

The experiment has two biological subjects. Repeated sessions, paired dates, changing recorded populations, sparse training features and partial forward-fold coverage limit generalization. Provider timing provenance supports the chosen event clock. Independent acquisition-TTL timing precision and within-recording gaps beyond the supplied coverage evidence remain unresolved.
"""
    (OUT/'FINAL_REPORT.md').write_text(final)


def publish():
    MULTI.mkdir(exist_ok=True)
    audit=pd.read_csv(OUT/'validation/session_audit.csv')
    elig=pd.read_csv(OUT/'session_eligibility.csv')
    assert len(elig)==47*2*3 and not elig.duplicated(['session','population','method']).any()
    assert len(audit)==47 and audit.targeted_mismatch.sum()==0
    with threadpool_limits(limits=1):
        models,angles,single=aggregate(elig)
    validation(audit)
    summaries(elig,models,angles,single)
    trajectories()
    demixed()
    geometry()
    multisession(angles,single,models['tdr'])
    code = [*Path(__file__).parent.glob('*.py'),ROOT/'scripts/20_corrected_population.py']
    provenance={'seed':2026,'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code)},
                'packages':{name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','scikit-learn','matplotlib','h5py']}}
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
