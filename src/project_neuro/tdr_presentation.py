"""Static TDR slides from released signed axes and paired bootstrap estimates."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/project-neuro-static-tdr-slides')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
import numpy as np
import pandas as pd

from .corrected_audit import ROOT,OUT as RELEASE
from .tdr import vector_angle,AXES,PAIRS

KEY='sub-Lalo_ses-20230120'
ACTOR='actor_outcome__switch_evidence'
OBSERVER='observer_outcome__switch_evidence'
BLUE='#2876b5'
ORANGE='#d87822'
GREEN='#22825a'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_summary(data):
    return data.groupby('subject',sort=True).agg(
        recordings=('session','size'),actor_closer=('delta_degrees',lambda v:int((v>0).sum())),
        median_paired_difference_deg=('delta_degrees','median')).reset_index()


def inputs():
    paths=[RELEASE/'tdr/session_results.csv',RELEASE/'session_eligibility.csv',
           RELEASE/'multisession/session_angles.csv']
    table=pd.read_csv(paths[0]).query("population=='good_mua'").sort_values(['subject','date']).reset_index(drop=True)
    eligibility=pd.read_csv(paths[1]).query("method=='tdr' and population=='good_mua' and status=='eligible'")
    assert set(table.session)==set(eligibility.session) and len(table)==43 and table.session.is_unique
    np.testing.assert_allclose(table.delta_degrees,table[OBSERVER]-table[ACTOR],atol=1e-12)
    intervals=pd.read_csv(paths[2]).query("population=='good_mua' and variant=='primary'")
    assert set(intervals.session)==set(table.session) and intervals.session.is_unique
    for item in table.itertuples():
        folder=RELEASE/'tdr'/item.session/'good_mua'
        paths.extend([folder/'model.npz',folder/'angles.csv',folder/'bootstrap.csv.gz'])
        with np.load(folder/'model.npz') as model:
            assert len(model['units'])==item.n_units and len(model['rows'])==item.n_trials
            for i,j in PAIRS:
                name=AXES[i]+'__'+AXES[j]
                np.testing.assert_allclose(vector_angle(model['axes'][:,i],model['axes'][:,j]),getattr(item,name),atol=1e-10)
        angles=pd.read_csv(folder/'angles.csv').query("variant=='primary'").iloc[0]
        np.testing.assert_allclose([angles[ACTOR],angles[OBSERVER],angles.delta_degrees],
                                  [getattr(item,ACTOR),getattr(item,OBSERVER),item.delta_degrees],atol=1e-12)
    return table,intervals,paths


def draw_pair(ax,angle,source,color):
    theta=np.radians(angle)
    ax.annotate('',(1,0),(0,0),arrowprops=dict(arrowstyle='-|>',color=color,lw=4,mutation_scale=28))
    tip=(np.cos(theta),np.sin(theta))
    ax.annotate('',tip,(0,0),arrowprops=dict(arrowstyle='-|>',color=GREEN,lw=4,mutation_scale=28))
    ax.add_patch(Arc((0,0),.72,.72,theta1=0,theta2=angle,color='.35',lw=1.7))
    ax.text(.49*np.cos(theta/2),.49*np.sin(theta/2),f'{angle:.6f}°',fontsize=23,ha='left',va='center')
    ax.text(.76,-.10,source+' outcome',color=color,ha='center',va='top',fontsize=20)
    ax.text(tip[0],tip[1]+.10,'Switch evidence',color=GREEN,ha='center',fontsize=20)
    ax.set(xlim=(-.12,1.25),ylim=(-.22,1.12),aspect='equal')
    ax.axis('off')


def save(fig,out,name,meta):
    for ext in ['svg','png']:
        fig.savefig(out/(name+'.'+ext),dpi=300,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)
    (out/(name+'.json')).write_text(json.dumps(meta,indent=2)+'\n')


def generate(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    protected=[p for folder in [RELEASE/'tdr',RELEASE/'presentation/tdr_static'] for p in folder.rglob('*') if p.is_file()]
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    data,intervals,paths=inputs()
    summary=paired_summary(data)
    data.to_csv(out/'paired_recording_angles.csv',index=False)
    intervals.to_csv(out/'recording_bootstrap_intervals.csv',index=False)
    summary.to_csv(out/'animal_summary.csv',index=False)
    example=data[data.session==KEY].iloc[0]
    example.to_frame().T.to_csv(out/'example_angles.csv',index=False)
    meta=dict(population='good_mua',response_window_s=[0,.6],axes_order=list(AXES),
        delta_definition='Observer–SE angle minus Actor–SE angle, computed within each recording',
        aggregation='Unweighted median of recording-level paired differences within each animal',
        geometry='Two independent Euclidean pair planes, each preserving its own original-space angle',
        displayed_angle_decimal_places=6,example=example.to_dict(),animal_summary=summary.to_dict('records'),
        inputs_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/26_tdr_static_presentation.py']},
        data_sha256={p.name:sha(p) for p in out.glob('*.csv')},
        packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','matplotlib']},
        resampling='No new fits or bootstrap samples. Supplement uses released 200-draw episode-cluster intervals.')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':17,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(16,9))
    draw_pair(axes[0],example[ACTOR],'Actor',BLUE)
    draw_pair(axes[1],example[OBSERVER],'Observer',ORANGE)
    fig.suptitle('Actor-outcome encoding is closer to switch evidence\nin this recording',fontsize=27,y=.96)
    fig.text(.5,.09,'Lalo · January 20, 2023 · 17 good + MUA units · 485 trials · 0–600 ms after feedback',ha='center',fontsize=16,color='.3')
    fig.subplots_adjust(left=.06,right=.94,bottom=.18,top=.80,wspace=.23)
    save(fig,out,'geometry_example',meta)
    fig,axes=plt.subplots(1,2,figsize=(16,9),sharey=True)
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        g=data[data.subject==sub]
        for item in g.itertuples():
            ax.plot([0,1],[getattr(item,ACTOR),getattr(item,OBSERVER)],color='#a5adb3',lw=1,alpha=.65,zorder=1)
        ax.scatter(np.zeros(len(g)),g[ACTOR],color=BLUE,s=45,zorder=2,label='Actor')
        ax.scatter(np.ones(len(g)),g[OBSERVER],color=ORANGE,s=45,zorder=2,label='Observer')
        s=summary[summary.subject==sub].iloc[0]
        ax.set(title=f'{sub} · {s.recordings} recordings',xticks=[0,1],xticklabels=['Actor','Observer'],
               xlim=(-.25,1.25),ylim=(0,180),yticks=np.arange(0,181,30))
        ax.set_xlabel('Outcome source',fontsize=21)
        ax.set_ylabel('Angle to switch evidence (degrees)',fontsize=21)
        ax.grid(axis='y',alpha=.13)
        ax.text(.5,1.08,f"{s.actor_closer}/{s.recordings} closer for Actor  ·  median paired difference +{s.median_paired_difference_deg:.1f}°",
                transform=ax.transAxes,ha='center',fontsize=16)
    total=int(summary.actor_closer.sum())
    fig.suptitle(f'Actor outcome is closer to switch evidence in {total} of {len(data)} recordings',fontsize=26,y=.96)
    fig.text(.5,.08,'Each line joins one recording’s two angles · repeated recordings from two animals · descriptive association',ha='center',fontsize=16,color='.3')
    fig.subplots_adjust(left=.09,right=.96,bottom=.20,top=.73,wspace=.25)
    save(fig,out,'paired_recordings',meta)
    # Intervals stay paired within recording; retain all numerical precision in the supplementary CSV.
    fig,axes=plt.subplots(1,2,figsize=(16,10),layout='constrained')
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        g=intervals[intervals.subject==sub].sort_values('date')
        y=np.arange(len(g))
        ax.hlines(y,g.delta_ci_low,g.delta_ci_high,color='#86939b',lw=1.3)
        ax.scatter(g.delta_degrees,y,color='#405966',s=32)
        ax.axvline(0,color='.5',ls=':')
        ax.set(yticks=y,yticklabels=g.session.str[-8:],title=sub,xlabel='Observer–SE minus Actor–SE angle (degrees)')
        ax.tick_params(axis='y',labelsize=11);ax.invert_yaxis()
    fig.suptitle('Recording-level paired differences and conditional 95% bootstrap intervals',fontsize=22)
    save(fig,out,'supplementary_bootstrap_intervals',meta)
    assert before=={str(p.relative_to(ROOT)):sha(p) for p in protected}
    (out/'preserved_artifacts.json').write_text(json.dumps(dict(unchanged=True,sha256=before),indent=2))
    notes(out,summary,example)


def notes(out,summary,example):
    text="""# Static TDR presentation

Regenerate all figures and source tables from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/26_tdr_static_presentation.py

## Reading the figures

geometry_example shows two separate pairwise planes for the released Lalo January 20, 2023 fit. Actor outcome is blue, Observer outcome orange, and switch evidence green. Each diagram preserves exactly its corresponding signed high-dimensional angle, with equal x/y scale and an explicit arc. Displayed angles are rounded to six decimal places, with full released precision in example_angles.csv. These digits reproduce stored point estimates and do not indicate statistical precision. The planes have independently chosen display orientations. They do not represent all three vectors in one common two-dimensional embedding.

paired_recordings includes all 43 primary good + MUA eligible recordings. Each gray line connects the Actor–SE and Observer–SE point from exactly the same session. Both animal panels use 0–180 degrees. A smaller angle means closer encoding directions under the released neural metric. Recording selection is verified against session_eligibility.csv, and point values are checked against all archived model axes and primary angle tables.

The descriptive within-animal summaries are recomputed from the recording table. Actor is closer in """+str(int(summary.actor_closer.sum()))+""" of 43 recordings. The headline and paired medians are summaries of repeated recordings in two animals. They do not treat 43 recordings as 43 independent biological subjects, establish causality, or measure an evidence accumulation rate.

## Released definitions

The response is an exact source-spike count over [0,0.6) seconds after corrected feedback. All regressions in a recording share the released per-neuron mean and SD of these counts. Actor and observer outcome directions come from separate role-specific OLS regressions on omission (0 reward, 1 no reward), acting-player choice (−1/+1) and intercept. Switch evidence pools roles and uses −min(observed actor-referenced distance to the next switch,3), with the same choice nuisance and intercept. It depends on later choices and is retrospective. Positive-diagonal QR is applied within each target/choice coefficient pair. The three final target axes are compared directly in their original neural space, with signed dot-product angles in [0,180] degrees.

The paired difference is Observer–SE minus Actor–SE in the same recording. Its median is computed after those within-recording subtractions, rather than by subtracting independently computed endpoint medians. Outcomes point toward omission, and SE increases toward a switch under the stored sign convention. No component orientation, regression, source count, scaling, fit or original figure was modified.

## Supplementary uncertainty

supplementary_bootstrap_intervals shows the full recording-level paired-difference 95% percentile intervals from the released episode-cluster bootstrap. recording_bootstrap_intervals.csv additionally preserves all three pairwise intervals, valid/attempted draw counts, base and resampling trial counts, fold counts and interval scope. Each underlying archive remains at results/full_dataset_corrected/tdr/<recording>/good_mua/bootstrap.csv.gz and is hashed in the metadata.

The original procedure attempted 200 draws of three-adjacent-switch-episode clusters with seeds 2026 through 2225, preserving whole trial population vectors and paired angles. Unobserved future endpoints cannot define bootstrap clusters, so the resampling cohort can be smaller than the full outcome-regression cohort. Intervals are conditional within recordings and selected populations. Failed fits and sparse cells can reduce successful resamples. They are neither across-animal confidence intervals nor multiple-recording significance tests. No bootstrap rerun was needed.

The example's positive paired point difference has a within-recording interval spanning zero. Its geometry illustrates a descriptive point estimate rather than a statistically established effect in that recording. Reliability and sensitivity limitations remain those of the released analysis.

## Inputs and provenance

The generator requires results/full_dataset_corrected/tdr/session_results.csv, session_eligibility.csv, multisession/session_angles.csv, and each included recording's good_mua model.npz, angles.csv and bootstrap.csv.gz. Raw NWB/HDF5 files and older presentation caches are unnecessary for these plots. Model unit/trial counts, all three original-space angles and primary angle summaries are checked. Source counts and original statistical definitions are documented in results/full_dataset_corrected/validation_report.md and FINAL_REPORT.md. To reconstruct upstream fits, the documented sequence is scripts/20_corrected_population.py audit, pilot, cohort, then report, using the required source archives and corrected HDF5 export.

Numerical CSVs accompany all plots. Per-figure JSON contains input/code/data hashes, software versions, example trial/unit counts, sign conventions and computed animal summaries. preserved_artifacts.json verifies the released TDR files and earlier static presentation images byte for byte. No new stochastic operation is used.

The actual source implementations are tdr.py, tdr_statistics.py and corrected_models.session_tdr. Earlier exact pairwise geometry is drawn by corrected_figures.geometry(); the earlier unpaired overview is in presentation_figures.publish(). This script changes only presentation. It uses white backgrounds and large fonts in 16:9 main figures. No team PowerPoint file was available for direct template matching.

## Tests

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_tdr_presentation.py tests/test_tdr.py

tests.txt records results. Missing older notebook artifacts may prevent legacy saved-output tests from running; assertions remain intact.
"""
    (out/'METHODS.md').write_text(text)
