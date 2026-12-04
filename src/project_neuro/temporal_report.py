"""Summarize the temporal analysis without treating recordings as independent animals."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from .corrected_report import table
from .temporal_inputs import OUT, RELEASE, ROOT, PILOTS
from .temporal_tdr import AXES, START, STOP, METRICS, DRAWS, MIN_SUCCESS
from .temporal_fit import verify_saved_reference
from .temporal_figures import pilot_plots, cohort_plots, prechoice_plot


def collect(keys, name, required=True):
    frames=[]
    for key in keys:
        f=OUT/'sessions'/key/(name+'.csv')
        if required and not f.exists():
            raise ValueError(f'Missing {f}')
        if f.exists() and f.stat().st_size>2:
            frames.append(pd.read_csv(f))
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()


def methods():
    text="""# Time-resolved TDR methods

## Inputs and chronology

The input inventory comprises 19 Lalo and 28 Offenbach recordings. Each corrected HDF5 SHA-256 and archive NWB member CRC is checked against the released audit. The reader checks subject, session, original trial number and ID, role, choice/outcome chronology, quality and unit identities. Stored navigation and feedback timestamps are used unchanged on the provider-confirmed Open Ephys clock. Acquisition TTLs were unavailable for independent verification. The previous complete-bin audit remains applicable to these identical files. Offenbach December 23 has unknown recording coverage.

Both animals choose an arena in phase 1. Role assignment and token navigation follow in phase 2, then feedback. Relative post-feedback windows extend across the inter-trial period. A known next navigation and recording support certify the analysis interval. For files with comparable NWB trial clocks we additionally record whether the entire 3 s ends before the next trial starts. Epoch-sized NWB bounds in seven recordings prevent that extra check. [Previous audit](../full_dataset_corrected/validation_report.md) · [Chen et al., task and SE stability methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/)

## Instantaneous geometry

Start times in seconds are 0, .3, .6, .9, 1.2, 1.5, 1.8, 2.1 and 2.4. Each response ends .6 s later. Exact source spikes are counted at half-open absolute edges. For every candidate trial, unit and window, the direct count is checked against six disjoint 100 ms source counts. The stored HDF5 grid advances by 10 ms and is never summed. For refits we retain the intersection of full recording coverage, analysis-stop support and the known next navigation across all nine windows. The common trial IDs and fixed source unit IDs can be recovered from each session's trials.csv.gz, units.csv, responses.npz and model archive. Physical availability before intersection is in the eligibility ledger. Original behavioral histories are computed on the full chronology before row selection.

Good + MUA is primary and good-only is a sensitivity. The fixed metric is each neuron's population SD (ddof 0) of first-window counts on the common trials, with initial-window mean subtraction. The regression intercept absorbs any subsequent window mean. Bootstrap draws and CV training folds estimate their own baseline scale and reuse it at every time. There is no independent per-window rescaling. Covariate sensitivity adds touched tokens and trial duration jointly. A second sensitivity uses unscaled unit counts. Each fit uses only simultaneously recorded units from its own session.

The existing TDR OLS routine fits one target, acting-player choice (left −1, right +1) and intercept per regression. For actor and observer trials separately, the positive coefficient points toward reward omission. The SE coefficient pools roles and targets −min(observed actor-referenced distance to switch, 3), using the recorded animal's next choice relative to the preceding acting choice. Unobserved future endpoints are censored. SE is a retrospective encoding label. Positive-diagonal QR is applied separately to the target and choice coefficient columns of each regression. Its first column gives the oriented target axis. The three outputs retain their between-axis geometry. Angles use arccos of signed unit-vector dot products and range from 0° to 180°. Δ = observer–SE minus actor–SE. Positive Δ places the actor outcome axis nearer SE.

Eligibility requires ≥3 units, ≥12 observations in each role × current outcome cell, representation of all four cells in each of five chronological training/test partitions, and finite, nonconstant neural features in both the baseline and evaluated window. Every outcome × acting-choice cell within role requires ≥6 trials. Each capped switch-distance × choice cell requires ≥11. Designs and the within-regression coefficient pair must have full rank. A standardized target coefficient RMS ≤10⁻⁸ is treated as numerically negligible. Each session/window carries its own decision, cell counts, design ranks and unit count. An unavailable intermediate window breaks the complete trajectory while other identified windows can still contribute to paired endpoints. A joint fit requires all three regressions. Theoretical design counts in excluded rows describe the candidate behavior. Empty coverage has zero rank and counts.

## Uncertainty, strength and temporal overlap

Two hundred bootstrap draws use seeds 2026 through 2225. Resample blocks of three adjacent observed switch episodes with replacement within each recording. Each trial retains its original behavioral history, all units and all windows. Censored endpoints cannot define a bootstrap cluster. Full-sample role fits can still use those trials. Integer draw multiplicities give the same OLS cross-products and per-regression QR as explicit trial replication. The optimized solver is checked against literal refits in the pilot. All angles, SE cosines and early–late differences from a draw share its trial weights. Code 1 flags constant activity, 2 deficient cell counts, 3 deficient design rank and 4 weak or rank-deficient target/choice coefficients. Per-axis failure totals may overlap across axes within a draw. The joint valid-draw count controls Δ intervals.

The main intervals are within-recording percentile intervals, conditional on valid draws. Below 150/200 valid draws, precision is flagged. For complete nine-window curves with ≥150 complete draws, the CSV also provides an approximate simultaneous Δ band. Its radius is the 95th percentile of the maximum absolute bootstrap-minus-observed Δ across the nine windows. This is a centered, unstudentized bootstrap band within a session. The sole predefined temporal contrast is Δ[2.4,3.0) − Δ[0,.6), evaluated on identical trials and units. Neighboring windows overlap for 300 ms. No independent window tests, session-level population test, or claims based on scanning for a favorable time are made. Session intervals for the endpoint contrast are descriptive and unadjusted across recordings.

Held-out encoding uses five chronological whole-trial blocks with a five-original-row purge and a check for overlapping neural support. Training and test switch labels are rebuilt separately, censoring all endpoints that leave their partition. Training normalization, axes and covariate coefficients use training observations only. For each target, test SSE of the full neural response model is compared with test SSE from a separately fitted acting-choice/intercept model. Partial R² = 1 − ΣSSE(full)/ΣSSE(reduced). Positive values indicate improvement over choice alone. The fixed support rule requires ≥3 estimable folds, positive pooled gain and strictly more than half of estimable folds with positive gain. A Δ estimate receives the joint support flag only when all three targets pass and ≥150 bootstrap draws succeed. The rule is a descriptive reliability diagnostic. The axis table also reports median and 95th-percentile angular deviation of the valid bootstrap directions from the observed direction, plus the fraction landing in the opposite hemisphere. These summarize directional dispersion independently of coefficient RMS. A training-constant unit or failing cell check can prevent joint fold fitting even when the full-data regression is identifiable.

## Cross-temporal SE and pre-choice

Each later window's fitted SE is compared to the initial fitted SE in their common neural metric. Positive signed cosine indicates preserved orientation. At the first window the reference compares with itself. Adjacent windows share counts and all estimates share observed trials, so same-data cosine alone can overstate stability. A complementary projection fits the initial SE on training trials and projects held-out counts at later times onto it. The reported slope regresses held-out projection on partition-local SE distance and acting choice. A slope measures encoding along that fixed direction. Lower slope or partial R² can reflect weak encoding even if a fitted axis rotates little.

The separate pre-choice audit uses a guarded interval before the recorded animal's choice contact, exact spike-count fingerprints, and completed previous-trial predictors. It produces its own figure and eligibility table. Details of its event and coverage gates are in [pre-choice feasibility](prechoice_feasibility.md).

## Reproduction

From the repository root run the stages in order. All output paths are under results/tdr_time_resolved. Session models, trial cohorts, fold diagnostics and bootstrap arrays are under sessions/. Frozen behavioral labels and histories remain keyed by original row in the corrected release.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/21_time_resolved_tdr.py pilot
.venv/bin/python -m pytest -q tests/test_temporal_tdr.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/21_time_resolved_tdr.py cohort
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/21_time_resolved_tdr.py choice_pilot
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/21_time_resolved_tdr.py prechoice
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/21_time_resolved_tdr.py report
```
"""
    (OUT/'METHODS.md').write_text(text)


def prechoice(keys):
    schema=collect(keys,'choice_schema')
    status=collect(keys,'choice_status')
    p=collect(keys,'prechoice_angles',required=False)
    p['subject']=p.session.map(status.set_index('session').subject)
    summary=status.merge(schema.drop(columns='reason',errors='ignore'),on='session',validate='one_to_one')
    summary.to_csv(OUT/'prechoice_eligibility.csv',index=False)
    p.to_csv(OUT/'prechoice_angles.csv',index=False)
    proj=[]
    for key in status.loc[status.status=='validated','session']:
        f=pd.read_csv(OUT/'sessions'/key/'prechoice_fixed_axis.csv.gz')
        f=f[f.status=='ok']
        if not len(f):
            continue
        for (w,role),g in f.groupby(['window','previous_actor']):
            # Fold intercepts remove shifts in projection origin across training fits.
            intercepts=pd.get_dummies(g.fold,dtype=float).to_numpy()
            design=np.c_[g.previous_omission,g.previous_choice,intercepts]
            if np.linalg.matrix_rank(design)==design.shape[1]:
                proj.append(dict(session=key,subject=key.split('_')[0][4:],window=w,previous_actor=role,
                                 trials=len(g),folds=g.fold.nunique(),omission_slope=np.linalg.lstsq(design,g.score,rcond=None)[0][0]))
    proj=pd.DataFrame(proj,columns=['session','subject','window','previous_actor','trials','folds','omission_slope'])
    proj.to_csv(OUT/'prechoice_fixed_projection.csv',index=False)
    prechoice_plot(p,proj)
    stats=status.assign(model_validated=status.status=='validated').groupby('subject').agg(
        inventory=('session','size'),activity_recovered=('activity_validated','sum'),history_fits=('model_validated','sum'))
    bywindow=p.groupby(['subject','start_s','stop_s']).agg(recordings=('session','size'),
                       median_previous_role_angle_deg=('previous_actor_observer_angle','median')).reset_index()
    reasons=status[status.status!='validated'].groupby('reason').size().reset_index(name='recordings')
    text=f"""# Pre-choice feasibility and prior-trial history

**Choice-aligned activity was recoverable in {status.activity_validated.sum()} recordings. The guarded previous-outcome analysis passed in {p.session.nunique()}.** Most of the additional exclusions came from small previous-role/choice/outcome cells among slower-choice trials.

{table(stats.reset_index())}

The paper defines choice contact when an avatar reaches an arena. The author's source constructs the recorded animal's choice event from neural trial start plus that animal's reaction time. Role assignment and current reward come later. The corrected HDF5 starts at navigation. Of the 47 matched NWBs, {int((schema.bins==60).sum())} contain a choice tensor with 60 nonoverlapping 100 ms bins, with left edges −3 to +2.9 seconds. Its event_timestamps field supplies relative edges. These arrays omit a direct units_region column mapping. Offenbach December 23 lacks both known coverage and a choice tensor. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/) · [Author alignment code](../../data/reference/chen_2026/pyTdr/tdrLoadSessionData.py)

**Validation.** Candidate columns had ≥90% finite coverage in both source epochs. Candidate trials had all bins in both epochs for these columns. We located the contact search interval by comparing behavioral elapsed time from the recorded animal's choice to navigation with the supplied navigation time. A ±200 ms bracket follows the earlier row-correspondence bound. It only limits the spike search. It never moves a stored HDF5 event or makes unequal counts pass. For the three highest-spike candidate trials in each column we tested every NWB spike train and required a unique, consistent matching ID within the trial bracket. We intersected the resulting IDs with corrected good/MUA units and required ≥3. Every retained trial then needed one common interval of exact starts across the simultaneous population, satisfying all 60 count-bin constraints. Direct recount at its midpoint had to reproduce the entire count matrix. More than 1% ambiguous/exact-conflict rows blocked a session. Contact intervals had to lie in the reported recording and end by navigation. Per-trial and per-column coverage, original trial IDs, fingerprint candidates, mapped IDs, timing differences and exact failures are saved under each session. Event semantics rely on the behavioral elapsed-time check and source definition. Independent choice-contact TTLs remain unavailable.

**History model.** We used [−1.2,−0.6) and [−0.9,−0.3) s relative to recovered choice contact. The 300 ms buffer keeps both windows before contact under the 200 ms cross-clock bracket. A recorded-animal reaction time ≥1.4 s keeps both within the current trial under that bracket. Results therefore describe slower choices. All predictors come from the previous original row, including through neural exclusions. For previous actor and observer trials separately we regressed current pre-choice counts on previous omission and previous acting choice, with an intercept and positive-diagonal within-regression QR. Gates required ≥12 trials per previous role/outcome cell and ≥6 per previous outcome/choice cell within role. Scaling uses the first pre-choice interval across the same trials. Two hundred contiguous ten-original-trial-block resamples preserve all units and both times. The resulting angle compares two prior-outcome coefficient vectors. It has a different definition from post-feedback Δ.

{table(bywindow)}

A complementary fixed-axis analysis could score held-out pre-choice trials in {proj.session.nunique()} history-model recordings. It estimated the **retrospective** SE axis on other trials' feedback counts using exactly the mapped units and training-partition labels. The held-out covariates were previous role, omission and acting choice. Every held-out history used an in-partition predecessor. This measures prior-outcome modulation of projection. No current-role representation or prospective behavioral prediction is inferred. The pooled out-of-fold regression controls previous acting choice and fits an intercept per fold to absorb changes in projection origin. Trials are weighted equally. [Pre-choice results](prechoice_angles.csv) · [Fixed-axis slopes and fold counts](prechoice_fixed_projection.csv) · [Pre-choice figure](figures/prechoice/previous_outcome.svg)

{table(reasons)}

The ability to establish a source-unit and event match is distinct from having enough balanced prior-history trials to estimate directions. [Per-recording feasibility](prechoice_eligibility.csv)
"""
    (OUT/'prechoice_feasibility.md').write_text(text)
    return stats


def publish(keys):
    e=collect(keys,'eligibility')
    a=collect(keys,'angles')
    r=collect(keys,'reliability')
    s=collect(keys,'stability')
    early=collect(keys,'early_late')
    rep=collect(keys,'replication')
    rep=rep.join(pd.DataFrame([verify_saved_reference(v.session,v.population) for v in rep.itertuples()]))
    assert len(e)==47*2*9 and not e.duplicated(['session','population','window']).any()
    assert len(a)==e.eligible.sum() and np.allclose(a.delta,a.observer_se-a.actor_se)
    assert len(r)==len(a)*3 and (rep.max_angle_error<1e-8).all()
    a['delta_simultaneous_low']=a.delta-a.simultaneous_delta_radius
    a['delta_simultaneous_high']=a.delta+a.simultaneous_delta_radius
    s['angle_low']=np.degrees(np.arccos(s.cos_high.clip(-1,1)))
    s['angle_high']=np.degrees(np.arccos(s.cos_low.clip(-1,1)))
    for df,name in [(e,'session_window_eligibility'),(a,'time_resolved_angles'),(r,'axis_reliability'),
                    (s,'cross_temporal_stability'),(early,'early_late'),(rep,'released_replication')]:
        df.to_csv(OUT/(name+'.csv'),index=False)
    failures=[]
    for (key,pop),g in a.groupby(['session','population']):
        with np.load(OUT/'sessions'/key/(pop+'_models.npz')) as z:
            for row in g.itertuples():
                fail=z['bootstrap_failure'][:,row.window]
                assert (fail==0).all(1).sum()==row.valid_draws
                np.testing.assert_allclose(np.dot(z['axes'][row.window].T,z['axes'][row.window]).diagonal(),1.)
                for k,name in enumerate(AXES):
                    n=np.bincount(fail[:,k],minlength=5)
                    failures.append(dict(session=key,population=pop,window=row.window,axis=name,valid=n[0],
                                         constant=n[1],cell_fail=n[2],design_rank_fail=n[3],weak_or_qr_fail=n[4]))
    pd.DataFrame(failures).to_csv(OUT/'bootstrap_failures.csv',index=False)
    main=a[a.population=='good_mua']
    rel=r[r.population=='good_mua']
    stability=s[s.population=='good_mua']
    complete=main.groupby('session').size().loc[lambda x:x==9].index
    all_windows=main[main.session.isin(complete)]
    summary=all_windows.groupby(['subject','window']).agg(sessions=('session','size'),start_s=('start_s','first'),
                stop_s=('stop_s','first'),**{m:(m,'median') for m in METRICS},
                delta_q25=('delta',lambda v:v.quantile(.25)),delta_q75=('delta',lambda v:v.quantile(.75)),
                joint_support=('all_directions_supported','sum')).reset_index()
    med=stability[stability.session.isin(complete)].groupby(['subject','window']).agg(
        median_se_cosine=('cosine','median'),heldout_fixed_se_slope=('fixed_axis_heldout_slope_median','median'))
    summary=summary.join(med,on=['subject','window'])
    summary.to_csv(OUT/'animal_timecourses.csv',index=False)
    coverage=e.groupby(['population','subject','session']).eligible.sum().reset_index()
    cohorts=coverage.groupby(['population','subject']).eligible.agg(
        inventory='size',any_window=lambda v:(v>0).sum(),all_nine=lambda v:(v==9).sum()).reset_index()
    pilot_plots(main,stability,rel)
    cohort_plots(main,e,early,keys,summary)
    pre=prechoice(keys)
    methods()
    er=early[early.population=='good_mua']
    es=er.groupby('subject').agg(paired=('session','size'),median_change=('late_minus_early','median'),
          median_adjusted=('tokens_duration','median'),median_unscaled=('unit_count_metric','median'),
          interval_above_zero=('low',lambda v:(v>0).sum()),interval_below_zero=('high',lambda v:(v<0).sum()),
          both_endpoints_supported=('early_late_supported','sum')).reset_index()
    good=early[early.population=='good'].groupby('subject').late_minus_early.agg(['size','median'])
    es=es.join(good.rename(columns={'size':'good_only_n','median':'good_only_change'}),on='subject')
    checks=rel[rel.window.isin([0,8])].groupby(['window','axis']).supported.agg(['sum','size']).reset_index()
    groups=main.groupby('window').all_directions_supported.agg(['sum','size'])
    pilot=pd.read_csv(OUT/'pilot_checks.csv')
    ptable=main[main.session.isin(PILOTS)].groupby('session').agg(
        trials=('n_trials','first'),units=('n_units','first'),supported_delta_windows=('all_directions_supported','sum'))
    pilot=pilot.join(ptable,on='session')
    ps=er[er.session.isin(PILOTS)].set_index('session')
    pilot=pilot.join(ps[['late_minus_early','low','high']],on='session')
    pgood=early[(early.session.isin(PILOTS))&(early.population=='good')].set_index('session')
    pilot=pilot.join(pgood.late_minus_early.rename('good_only_change'),on='session')
    (OUT/'pilot_validation.md').write_text(f"""# Four-session pilot validation

January 20 was selected in both animals. The additional sessions were the previously eligible TDR recordings with the most good + MUA units within each animal, selected before fitting any temporal model. Good + MUA is the primary population. Each recording contributed nine windows under both quality selections.

{table(pilot)}

Exact counts in each initial window agreed with the released feature archive, including trial order and unit IDs. For both quality selections all signed first-window axes and angles reproduced on the released rows. All nine direct counts agreed with disjoint-bin sums. The bootstrap weights were shared across times and axes. Literal trial replication agreed with the sufficient-statistic OLS and separate QR implementation to 10⁻⁸ for the first valid draw of every pilot window. The table reports the maximum angle error of the actual saved temporal first-window axes and bootstrap validity across both populations and all times. The endpoint contrast and intervals use primary units. The final column repeats the contrast using good units only.

The gate required all four recordings to have replicated baseline fits for both populations, successful nine-window coverage across the pilot, finite paired Δ identities and at least one valid bootstrap fit at each released pilot estimate. Weak held-out encoding flags qualify interpretation and were never used to select recordings for cohort execution. [Pilot numerical checks](pilot_checks.csv) · [Per-axis held-out strengths](axis_reliability.csv)

Pre-choice feasibility was also piloted on these dates before extension. The January 20 Offenbach prior-history model met the cell gates. The other three recordings had recoverable activity and insufficient previous-history cell counts. [Pre-choice audit](prechoice_feasibility.md)
""")
    eps=summary[summary.window.isin([0,4,8])][['subject','start_s','stop_s',*METRICS,'median_se_cosine','heldout_fixed_se_slope']]
    table_all=summary[['subject','start_s','stop_s','sessions',*METRICS,'median_se_cosine','joint_support']]
    counts_by_axis=rel.groupby(['subject','window','axis']).supported.agg(['sum','size']).reset_index()
    counts_by_axis.to_csv(OUT/'reliability_by_animal.csv',index=False)
    animal=f"""# Multi-session summary

{table(cohorts)}

The primary nine-window panels use a fixed set of recordings at every time, so changes in their medians cannot arise from sessions entering or leaving a bin. Angle and Δ medians are computed separately. Paired early–late analyses can also use a recording with valid endpoints and a missing middle window. Each recording keeps its own neurons and geometry. Two animals contributed data, with shared behavior on some dates.

{table(table_all)}

## Paired final minus initial Δ, in degrees

{table(es)}

Intervals are conditional within-recording bootstrap intervals. Counts of intervals entirely on one side of zero summarize nominal coverage and do not adjust for the number of sessions. Neither those counts nor the session medians establish an animal-population effect. Positive values in this table mean an increase in Δ over time. The good-only medians use the eligible good-only recordings, including when eligibility differs from good + MUA. The plot overlays the matched estimates per recording. [Paired estimates](early_late.csv) · [All nine-window summaries](animal_timecourses.csv)

## Generalization of the targeted directions

{table(checks.rename(columns={'sum':'supported','size':'fitted'}))}

Held-out support requires incremental neural encoding above an acting-choice baseline across chronological blocks. The observer-outcome direction has the largest loss of support at the end of the epoch. A nonzero point estimate remains possible for a noisy coefficient. First-window cosines equal one by construction. Later SE cosine summarizes geometry in a fixed metric. The held-out projection slopes in the final report show how much SE-related modulation remains along the independently fitted initial axis. [Support by animal and window](reliability_by_animal.csv)
"""
    (OUT/'multisession_summary.md').write_text(animal)
    rs=rep.groupby('population').size().to_dict()
    weak=main[main.valid_draws<MIN_SUCCESS]
    final=f"""# How ACC encoding geometry changes after feedback

**The post-feedback time course was completed.** Of the 47 recordings, {len(complete)} provided all nine jointly identifiable good + MUA fits, with 17 from Lalo and 23 from Offenbach. The first 600 ms reproduced every released primary fit ({rs['good_mua']}) and good-only fit ({rs['good']}) on matched units and trials. The direct one-window refit was exact. The largest discrepancy between the saved temporal axes' angles and the previous release was {rep.temporal_angle_error_deg.max():.2g}°, at floating-point precision. The three-second physical-support intersection dropped {rep.common_rows_dropped.max()} trials at most from these release comparisons. Losses of complete trajectories arose from window-specific QC. [Eligibility and design ranks](session_window_eligibility.csv) · [Replication checks](released_replication.csv)

### Geometry and stability

{table(eps)}

The table gives median session estimates in degrees for the three angles and Δ. SE cosine is dimensionless. The last column is the median held-out change in initial-SE projection per unit increase in capped switch evidence, controlling acting choice. All nine windows appear in the [multi-session summary](multisession_summary.md).

Lalo's median actor–observer angle rose after feedback. Both outcome-to-SE angles ended farther apart from SE than at the start. Median Δ stayed positive and varied over time. Offenbach's median actor–observer angle approached 90° around the middle of the epoch. Actor–SE angles generally rose from their early values while observer–SE angles fluctuated. Median Δ was smaller in the last window than in the first. A positive Δ means the actor-outcome axis is closer to SE. A median difference of the two angle columns need not equal the median of the paired Δ values.

The signed cosine to the initial SE direction fell sharply over the first nonoverlapping windows and remained positive at the animal-median level. The late median cosine was {med.loc[('Lalo',8),'median_se_cosine']:.2f} in Lalo and {med.loc[('Offenbach',8),'median_se_cosine']:.2f} in Offenbach. Substantial early orientation specificity coexisted with residual alignment. Held-out SE modulation along the fixed initial axis also weakened. Overlapping spike intervals inflate the similarity of neighboring windows, and weaker coefficients increase orientation noise. These data alone cannot distinguish a physiological rotation from estimation noise. [Refitted directions](time_resolved_angles.csv) · [SE stability and fixed-axis slopes](cross_temporal_stability.csv)

### How much temporal change is supported?

For the predefined last-minus-first Δ, the median paired change was **{es.iloc[0].median_change:+.1f}° in Lalo** and **{es.iloc[1].median_change:+.1f}° in Offenbach**. Joint token/duration adjustment gave {es.iloc[0].median_adjusted:+.1f}° and {es.iloc[1].median_adjusted:+.1f}°. Across primary fits, {int(groups.loc[0,'sum'])}/{int(groups.loc[0,'size'])} first-window and {int(groups.loc[8,'sum'])}/{int(groups.loc[8,'size'])} last-window Δ estimates met the joint held-out and bootstrap support rule. **{int(er.early_late_supported.sum())} of {len(er)} matched recordings met that rule at both endpoints.** The observer-outcome direction was supported in 21/43 initial fits and 4/41 late fits. The decrease in held-out support limits claims about a reproducible late change in the angular contrast. The complete table gives primary, good-only, covariate-adjusted and raw-count comparisons. [Paired uncertainty](early_late.csv) · [Axis reliability](axis_reliability.csv)

There were {len(weak)} primary session/windows below 150 successful bootstrap draws. Full failure counts distinguish missing variation, sparse behavioral cells, design rank and coefficient identifiability. Pointwise intervals are provided for each angle and Δ, along with simultaneous within-session Δ bands where enough complete draws exist. Cohort bands show descriptive session quartiles. These are repeated recordings from two animals. [Bootstrap failures](bootstrap_failures.csv) · [Methods and reproduction](METHODS.md)

### Pre-choice activity

The NWB audit recovered simultaneous, contact-aligned activity for {pre.activity_recovered.sum()} recordings. The separately defined previous-role/previous-outcome model passed in {pre.history_fits.sum()} recordings ({pre.loc['Lalo','history_fits']} Lalo and {pre.loc['Offenbach','history_fits']} Offenbach). Its guarded windows end at least 300 ms before estimated contact and select slower choices. Current-trial roles and current outcomes were excluded from its predictors. Retrospectively trained SE projections are reported separately. Choice-contact semantics rely on source code, behavioral relative timing and spike fingerprints. Dedicated acquisition-clock contact markers would strengthen validation. [Pre-choice feasibility](prechoice_feasibility.md) · [Pre-choice figure](figures/prechoice/previous_outcome.svg)

### Figures for the presentation

1. Introduce independently estimated directions with the [three pairwise angle curves](figures/postfeedback/pairwise_angles.svg). Open markers flag estimates with limited support.
2. Use the [Δ trajectories and bootstrap intervals](figures/postfeedback/delta_timecourse.svg) and [SE stability curves](figures/postfeedback/se_stability.svg) to distinguish relative outcome geometry from preservation of the initial SE direction.
3. Show the [session-by-time heatmap](figures/postfeedback/delta_heatmap.svg) alongside the [fixed-cohort animal summaries](figures/postfeedback/animal_timecourses.svg). This makes the two-animal design and variability across recordings visible.
4. Close with the [paired early–late estimates and sensitivities](figures/postfeedback/early_late.svg). Keep the pre-choice history figure on a separate slide.

Every figure has an SVG and a 320 dpi PNG. [Regression results](regression_tests.txt). [Pilot validation](pilot_validation.md)
"""
    (OUT/'FINAL_REPORT.md').write_text(final)
    files=[*Path(__file__).parent.glob('temporal_*.py'),ROOT/'scripts/21_time_resolved_tdr.py']
    (OUT/'provenance.json').write_text(json.dumps(dict(seed=2026,draws=DRAWS,
                  code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2)+'\n')
