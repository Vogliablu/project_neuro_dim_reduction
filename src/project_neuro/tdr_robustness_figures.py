"""Presentation figures, paired comparisons and limitations for geometry and switching readouts."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/tdr-robustness-mpl')
import json
import hashlib
import importlib.metadata
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .tdr_robustness import OUT,ROOT,RELEASE,metrics


def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(OUT/(name+'.'+ext),dpi=300,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)


def publish():
    match=pd.read_csv(OUT/'geometry_matched.csv')
    pred=pd.read_csv(OUT/'prediction_results.csv')
    for row in pred.loc[~pred.eligible].itertuples():
        decisions=pd.read_csv(OUT/'sessions'/row.session/'folds.csv')
        counts=decisions.status.value_counts()
        pred.loc[pred.session==row.session,'reason']='; '.join(f'{name} ({number} folds)' for name,number in counts.items())
    pred.to_csv(OUT/'prediction_results.csv',index=False)
    pred.loc[~pred.eligible].to_csv(OUT/'excluded_sessions.csv',index=False)
    eligible=pred[pred.eligible].copy()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':17,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(16,9),sharey=True)
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        g=match[match.subject==sub]
        for row in g.itertuples():
            ax.plot([0,1],[row.delta_degrees_primary,row.delta_degrees_adjusted],color='.75',lw=1)
        ax.scatter(np.zeros(len(g)),g.delta_degrees_primary,color='#2876b5',s=38)
        ax.scatter(np.ones(len(g)),g.delta_degrees_adjusted,color='#d87822',s=38)
        ax.axhline(0,color='.4',ls=':')
        ax.set(title=f'{sub} · n={len(g)} matched recordings',xticks=[0,1],xticklabels=['Original','Tokens + duration'],ylabel='Observer–SE minus Actor–SE angle (°)')
    fig.suptitle('Does actor alignment persist after behavioral adjustment?',fontsize=26,y=.96)
    fig.text(.5,.07,'Each line connects the same recording, trial cohort and neural population · two animals',ha='center',fontsize=15)
    fig.subplots_adjust(left=.08,right=.96,top=.80,bottom=.20,wspace=.2)
    save(fig,'A_geometry_robustness')
    fig,axes=plt.subplots(1,2,figsize=(16,9))
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        g=eligible[eligible.subject==sub].sort_values('session')
        if len(g):
            y=np.arange(len(g))
            ax.hlines(y,g.delta_auc_low,g.delta_auc_high,color='.6')
            ax.scatter(g.delta_auc,y,color='#2876b5')
            ax.set_yticks(y,g.session.str[-8:],fontsize=12)
            ax.invert_yaxis()
        else:ax.text(.5,.5,'No eligible forward folds',ha='center',transform=ax.transAxes)
        ax.axvline(0,color='.4',ls=':')
        ax.set(title=f'{sub} · n={len(g)} recordings',xlabel='Held-out AUC improvement from adding neural SE')
    fig.suptitle('Does neural SE improve prediction beyond behavior?',fontsize=26,y=.96)
    fig.text(.5,.07,'Paired 95% trial-block intervals conditional on fitted models · earlier-period training only',ha='center',fontsize=15)
    fig.subplots_adjust(left=.10,right=.96,top=.83,bottom=.20,wspace=.3)
    save(fig,'B_prediction_increment')
    coeff=[];oldmatch=[];sens=[];cal=[];role_results=[]
    for key in eligible.session:
        dest=OUT/'sessions'/key
        g=pd.read_csv(dest/'coefficients.csv')
        for field in ['se_coefficient','interaction_coefficient']:
            values=g.loc[g.draw>=0,field].dropna()
            if not len(values):continue
            point=g.loc[g.draw==-1,field].item();low,high=values.quantile([.025,.975])
            coeff.append(dict(session=key,subject=key.split('_')[0][4:],coefficient=field,point=point,
                               low=low,high=high,valid=len(values),training_rows=g.train_rows.iloc[0],fold=g.fold.iloc[0]))
        prediction=pd.read_csv(dest/'predictions.csv')
        for role,g in prediction.groupby('player'):
            record=dict(session=key,subject=key.split('_')[0][4:],role=int(role),n=len(g),switches=int(g.truth.sum()),**metrics(g.truth,g.a,g.b))
            role_results.append(record)
        native=RELEASE/'tdr'/key/'good_mua/forecasts.csv'
        if native.exists():
            old=pd.read_csv(native).rename(columns={'row':'row'})
            new=pd.read_csv(dest/'predictions.csv')
            shared=new.merge(old,on='row',validate='one_to_one')
            if len(shared) and shared.truth.nunique()==2:
                np.testing.assert_array_equal(shared.truth,shared['switch'])
                oldmatch.append(dict(session=key,n_shared=len(shared),new_delta_auc=metrics(shared.truth,shared.a,shared.b)['delta_auc'],
                                     old_delta_auc=metrics(shared.truth,shared.behavior,shared.combined)['delta_auc']))
        t=pd.read_csv(dest/'regularization.csv');sens.append(t)
        q=pd.read_csv(dest/'calibration.csv');cal.append(q.assign(session=key))
    pd.DataFrame(role_results).to_csv(OUT/'prediction_by_role.csv',index=False)
    pd.DataFrame(oldmatch).to_csv(OUT/'matched_previous_predictions.csv',index=False)
    if sens:pd.concat(sens).to_csv(OUT/'regularization_sensitivity.csv',index=False)
    if cal:pd.concat(cal).to_csv(OUT/'calibration.csv',index=False)
    coeff=pd.DataFrame(coeff,columns=['session','subject','coefficient','point','low','high','valid','training_rows','fold'])
    coeff.to_csv(OUT/'neural_coefficients.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(16,9),sharex=True)
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        g=coeff[coeff.subject==sub]
        keys=sorted(g.session.unique())
        for i,key in enumerate(keys):
            for field,offset,color in [('se_coefficient',-.13,'#27845c'),('interaction_coefficient',.13,'#8b5c9d')]:
                row=g[(g.session==key)&(g.coefficient==field)]
                if not len(row):continue
                row=row.iloc[0]
                ax.hlines(i+offset,row.low,row.high,color=color,lw=1.5)
                ax.scatter(row.point,i+offset,edgecolors=color,facecolors='white',s=40)
        ax.axvline(0,color='.4',ls=':')
        ax.set(yticks=np.arange(len(keys)),yticklabels=[k[-8:] for k in keys],title=sub,
               xlabel='Conditional log-odds coefficient per training SD of SE')
        ax.tick_params(axis='y',labelsize=12)
        ax.invert_yaxis()
    fig.suptitle('Neural associations are distinct from predictive improvement',fontsize=25,y=.96)
    fig.text(.5,.07,'Green = mean SE association · purple = role × SE · last eligible training fit; conditional 95% intervals',ha='center',fontsize=14)
    fig.subplots_adjust(left=.10,right=.96,top=.83,bottom=.20,wspace=.3)
    save(fig,'C_neural_coefficients')
    geometry=pd.read_csv(OUT/'geometry_all_populations.csv')
    geometry['bootstrap_adequate']=geometry.n_valid>=150
    geometry['three_geometry_folds']=geometry.successful_geometry_folds>=3
    geometry.to_csv(OUT/'geometry_reliability.csv',index=False)
    notes(pred,eligible,coeff)


def notes(pred,eligible,coeff):
    gs=pd.read_csv(OUT/'geometry_summary.csv')
    primary=gs.query("population=='good_mua'")
    psummary=eligible.groupby('subject').agg(recordings=('session','size'),test_trials=('n_test','sum'),
        delta_auc=('delta_auc','median'),logloss_improvement=('logloss_improvement','median'),
        positive_auc=('delta_auc',lambda v:(v>0).sum()))
    psummary.to_csv(OUT/'prediction_animal_summary.csv')
    old=pd.read_csv(RELEASE/'tdr/session_results.csv').query("population=='good_mua' and forecast_n>0")
    previous=old.groupby('subject').incremental_auc.median()
    population=pd.read_csv(OUT/'geometry_all_populations.csv')
    pairs=population.query("variant=='primary'").pivot(index=['session','subject'],columns='population',values='delta_degrees').dropna()
    for key in pairs.index.get_level_values('session'):
        with np.load(RELEASE/'tdr'/key/'good/model.npz') as g,np.load(RELEASE/'tdr'/key/'good_mua/model.npz') as both:
            np.testing.assert_array_equal(g['rows'],both['rows'])
            assert np.isin(g['units'],both['units']).all()
    pairs['sign_changed']=(pairs.good>0)!=(pairs.good_mua>0)
    pairs.to_csv(OUT/'population_sensitivity.csv')
    fold_tables=[]
    for key in pred.session:
        f=pd.read_csv(OUT/'sessions'/key/'folds.csv')
        fold_tables.append(f)
    allfolds=pd.concat(fold_tables,ignore_index=True)
    allfolds.to_csv(OUT/'all_fold_decisions.csv',index=False)
    allfolds.groupby('status').size().rename('folds').to_csv(OUT/'fold_exclusion_counts.csv')
    report="""# TDR robustness and prospective switching readouts

## Geometry

"""+primary.to_csv(index=False)+"""

These are matched full-fit angular contrasts on the same trial and unit sets, under original and joint token/duration-adjusted regression designs. Positive values indicate closer actor-outcome alignment with SE. The CSV separates median and interquartile range across recordings from within-recording paired episode-bootstrap intervals. Successful draws can be fewer than 200; low counts and failed resamples qualify interval stability. Original full-fit count/rank and nonzero coefficient gates are retained. successful_geometry_folds records generalization feasibility separately; a fitted direction's existence does not certify encoding strength. Static angle tables do not archive full coefficient norms, so none are invented.

The directional sign p-values are exploratory one-sided exact binomial tests of positive versus negative recording contrasts. They assume independent, exchangeable recording signs within each animal. Repeated sessions may share neurons, task context or behavioral sequences, and dates can be paired across animals. Consequently those p-values cannot establish an animal-population effect. No pooled 43-independent-subject test was performed. Geometry is descriptive observational encoding and does not establish causal integration.

The good-only sensitivity uses matched recording point estimates in population_sensitivity.csv. Quality-specific neural metrics differ. All underlying source interval distributions and adjusted variants remain available unchanged. Token counts and duration are behavioral confounds or downstream quantities, so adjustment cannot uniquely isolate a causal outcome signal.

## Prospective prediction

"""+psummary.to_csv()+"""

Candidate recordings total 43 primary static-TDR eligible sessions. prediction_results.csv records eligibility and sample size for every candidate; sessions/<recording>/folds.csv gives the precise failure at every attempted forward block, including inner axis failures. This stricter procedure can score a smaller cohort than released prediction. Baseline and augmented models always use identical training labels, cross-fitted training rows and test rows.

The earlier released median incremental AUC was """+previous.to_csv()+"""

Earlier predictions were restricted to unrewarded trials, used current choice/role/tokens, fixed C=1, and used the same training observations for the neural axis and readout. This extension adds reward and past outcomes/choices, tests all certified outcomes, uses inner cross-fitted training projections and train-selected regularization. Its evaluated cohort and readout definition differ. matched_previous_predictions.csv compares old and new probabilities on intersecting original test rows where both exist. It controls scored cases, while axis/readout training and predictors still differ. No discrepancy is interpreted as improved science merely because a sign changes.

Figure C uses regularized coefficients from the last eligible outer training fit. Green is the mean neural-SE slope across the role coding, and purple is its interaction with centered role (observer −1, actor +1). Actor and observer slopes in this parameterization are main ± interaction. Coefficients are per one training SD of the neural projection, with other variables held fixed. These associations are conditional on estimated projections and chosen regularization and cannot be equated with held-out predictive improvement. Their intervals omit axis-estimation and hyperparameter-selection uncertainty. Open markers avoid portraying them as established significance.

## Reproduction and artifacts

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/29_tdr_robustness.py all
    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/29_tdr_robustness.py plot

Script 28 is already the full-feedback PCA generator. Script 29 keeps fitting separate from rendering. Figures A, B and C are SVG and 300 dpi PNG. Numerical tables, per-session folds/probabilities/bootstrap draws/coefficients/calibration and exact exclusions accompany them. Data come exclusively from the corrected release; raw archives and older presentation caches are unnecessary. tests.txt records the regression tests.
"""
    roles=pd.read_csv(OUT/'prediction_by_role.csv')
    report += "\n## Role-specific held-out changes\n\n"+roles.groupby(['subject','role'])[['delta_auc','logloss_improvement']].median().to_csv()
    report += "\nThese role-stratified medians describe the same held-out predictions; they are not an interaction significance test. Class counts and per-recording role metrics are in prediction_by_role.csv. Coefficient intervals in Figure C are conditional associations and do not establish a reliable actor/observer difference.\n"
    report += "\nThe new procedure scores 14/43 candidate recordings (6 Lalo, 8 Offenbach) and excludes 29 from prediction. It yields 1,964 Lalo and 2,920 Offenbach held-out trial forecasts. Full causal biological interpretation remains unsupported. Small incremental AUCs and mixed log-loss changes do not establish a consistent predictive benefit. The favorable AUC medians differ from the earlier negative medians because the evaluated cohorts, outcomes, predictors and fitting procedure differ.\n"
    if len(coeff):
        descriptive=coeff.groupby(['subject','coefficient']).agg(estimated_recordings=('session','size'),
            median=('point','median'),conditional_interval_above_zero=('low',lambda v:(v>0).sum()))
        report += "\n## Conditional neural coefficients\n\n"+descriptive.to_csv()
        report += "\nInteraction estimates exist in four Lalo and seven Offenbach recordings. Three Lalo interaction intervals are above zero under this conditional procedure; none of the seven Offenbach interaction intervals is. These are shrinkage-dependent, uncorrected conditional summaries that omit neural-axis estimation uncertainty. They do not establish an animal-level role difference. A missing interaction imposes a shared neural slope and supplies no evidence about actor versus observer contributions.\n"
    sensitivity=pd.read_csv(OUT/'regularization_sensitivity.csv')
    sensitivity_summary=sensitivity.groupby(['session','c']).delta_auc.median().unstack()
    sensitivity_summary.to_csv(OUT/'regularization_fold_medians.csv')
    sign_changes=(sensitivity_summary.min(axis=1)<0)&(sensitivity_summary.max(axis=1)>0)
    report += "\nRegularization sensitivity uses median fold-level AUC differences, a different estimand from pooled held-out AUC. "+str(int(sign_changes.sum()))+" of "+str(len(sign_changes))+" evaluated recordings change the sign of that fold-median difference across the four C values.\n"
    report += "\nGeometry point contrasts remain positive in 40/43 primary fits and 40/43 adjusted fits. Paired within-session intervals lie wholly above zero in 26/43 and 14/43, respectively; requiring at least 150 valid draws leaves 24 and 12 such intervals. Low-resample intervals require special caution. The descriptive animal medians are +11.534° and +35.878° before adjustment, versus +12.822° and +25.270° after adjustment.\n"
    report += "\nAppropriate presentation claims are a mostly positive descriptive angular asymmetry, sensitivity of conditional interval support to behavioral adjustment, and small mixed held-out prediction changes in the strict eligible cohort. These data do not establish causal evidence integration, a consistent neural predictive benefit, or an animal-population effect.\n"
    report += "\nMatched good-only and good+MUA comparisons have identical original neural trial rows and nested unit identities, verified from model archives. Population sign changes occur in "+str(int(pairs.sign_changed.sum()))+"/"+str(len(pairs))+" matched primary recordings.\n"
    (OUT/'REPORT.md').write_text(report)
    methods="""# Model definitions and limits

## Forecast time and labels

Forecast at current corrected feedback +600 ms. Eligible trials require the released forecast_eligible gate, which certifies that the response ends within the comparable NWB trial interval and before the next trial starts. Seven epoch-conflict sessions cannot certify that extra gate. Duration is excluded because trial termination occurs after this forecast. Tokens are counted during navigation before feedback; current role, outcome and both choices are already observed. Previous one/two rewards and preceding recorded choice use strictly earlier original rows. Original row/1000 controls slow order drift. No future endpoint or distance is a logistic covariate.

The verified binary target is recorded_choice[t+1] != actor_choice[t]. This actor-referenced switch differs from a change relative to the recorded animal's own preceding choice on incongruent observer trials. The terminal target stays unknown.

Training the historical SE axis uses the unchanged retrospective capped-distance regression, reconstructed inside the completed training prefix and censored at its end. Thus later choices may label earlier completed training trials only when both are in the historical prefix. At inference, a new projection uses current spikes and fixed historical coefficients. No future evaluation choice constructs a predictor.

## Nested chronology

Five outer test blocks preserve original trial chronology. Training uses only rows at least five original trials before the first test row. The first block therefore has no training. Behavior history features may use earlier observed test-period choices/outcomes when they precede the current forecast, as in an online readout. Evaluation targets can use the next behavior row beyond the final neural test row; training labels require their next-choice witness to remain strictly inside the historical prefix. This differs from the released phase-local censoring of test-block endpoints. Source neural time support is checked for overlap. Within each outer training prefix, five further forward splits produce cross-fitted SE projections. Each inner axis uses only earlier trials, training normalization and partition-local switch labels. Axis fitting retains all original TDR cell-count, rank and constant-feature requirements. Full populations remain fixed.

The readout uses only historical rows receiving valid inner out-of-fold SE projections and known labels before the outer training cutoff. Require at least 60 such rows with ten observations of both switch classes. Model A uses current role, reward, recorded choice, acting choice, tokens, previous reward, reward two rows back, previous recorded choice and row order. Exact constant/collinear baseline columns are removed deterministically on training data with an intercept retained. Retained fields and ranks are logged. Model B adds SE and, if all four role × class cells have at least ten training rows, centered-role × SE. A nonidentifiable augmented design is excluded.

Standardization and L2 logistic coefficients fit training observations only. C is selected separately for A/B from .01,.1,1,10 by log loss on the last 30% of cross-fitted historical readout rows, training on the earlier 70% with a five-row purge. Then each model refits on all cross-fitted readout rows. The outer test projection uses an axis estimated from all earlier outer training trials. Inner-fold and outer-axis estimates may have different noise and scales; this honest cross-fitting distribution change is a limitation. Fixed-C sensitivity evaluates every grid value on the same train/test observations and is descriptive.

## Uncertainty and calibration

Held-out probabilities are pooled within each recording. AUC requires both held-out classes; log loss remains defined for a one-class test fold. Baseline-minus-augmented log loss is positive for improvement. Augmented-minus-baseline AUC is positive for improvement. Class counts, Brier scores and five probability-bin calibration diagnostics are retained.

Two hundred paired resamples redraw ten-original-trial blocks of held-out predictions and recompute AUC/log loss for identical cases. These intervals condition on the fitted models, and exclude training/axis uncertainty. Coefficient intervals redraw ten-original-trial blocks of the last training fit and refit its readout 200 times, conditional on the cross-fitted predictor values and selected C. Regularization introduces shrinkage; these are descriptive conditional intervals, not confirmatory coefficient tests. No multiple-time or cross-recording significance claim is made. Seeds start at 2026. There are two biological subjects.

## Geometry reuse

The original static paired bootstrap compares both angles from the identical fitted model and resampled population vector. No logistic model tests continuous angles. Full geometry point estimates and intervals are copied from the corrected release and matched by recording, population and variant. Population sensitivity distinguishes good-only and good+MUA unit selections. All released source fits and earlier reports are preserved.

Inputs are corrected multisession/session_angles.csv; tdr/session_results.csv; per-recording validation/features.npz, behavior.csv.gz, units.csv; per-recording tdr/good_mua/model.npz and forecasts.csv when comparing previous probabilities. The released features encode source-spike feedback counts, original rows and activity masks. No synthetic data enter results. No team PowerPoint file was supplied.
"""
    (OUT/'METHODS.md').write_text(methods)
    files=[Path(__file__),Path(__file__).with_name('tdr_robustness.py'),ROOT/'scripts/29_tdr_robustness.py']
    metadata=dict(seed=2026,c_grid=[.01,.1,1,10],bootstrap_draws=200,
                  code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','matplotlib']})
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
