"""A single slide with cohort-summary pair geometry and matched recording angles."""
import json
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/tdr-combined-slide-mpl")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

from .tdr_presentation import inputs,sha,ROOT,RELEASE,ACTOR,OBSERVER,BLUE,ORANGE,GREEN


def cohort_statistics(data):
    """Aggregate both angle columns over identical complete recording pairs."""
    assert data.session.is_unique
    assert np.isfinite(data[[ACTOR,OBSERVER]]).all().all()
    np.testing.assert_allclose(data.delta_degrees,data[OBSERVER]-data[ACTOR],atol=1e-12)
    records=[]
    for animal,g in data.groupby('subject',sort=True):
        actor=g[ACTOR].median();observer=g[OBSERVER].median()
        records.append(dict(subject=animal,recordings=len(g),actor_se_median_deg=actor,
            observer_se_median_deg=observer,difference_of_medians_deg=observer-actor,
            median_paired_contrast_deg=g.delta_degrees.median(),actor_closer=int((g.delta_degrees>0).sum()),
            sessions=g.session.tolist()))
    return records


def draw_pair(ax,angle,source,color):
    theta=np.radians(angle)
    ax.annotate('',(1,0),(0,0),arrowprops=dict(arrowstyle='-|>',color=color,lw=3.7,mutation_scale=25))
    tip=(np.cos(theta),np.sin(theta))
    ax.annotate('',tip,(0,0),arrowprops=dict(arrowstyle='-|>',color=GREEN,lw=3.7,mutation_scale=25))
    ax.add_patch(Arc((0,0),.70,.70,theta1=0,theta2=angle,color='.4',lw=1.5))
    ax.text(.48*np.cos(theta/2),.48*np.sin(theta/2),f'{angle:.1f}°',fontsize=27,ha='left',va='center')
    ax.text(.78,-.10,source+' outcome',color=color,ha='center',va='top',fontsize=19)
    ax.text(tip[0],tip[1]+.10,'Switch evidence',color=GREEN,ha='center',fontsize=19)
    ax.set(xlim=(-.1,1.3),ylim=(-.25,1.10),aspect='equal')
    ax.axis('off')


def generate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    # Preserve earlier static figures, metadata and source fits.
    protected=[p for folder in [RELEASE/'tdr',RELEASE/'presentation/tdr_static',output]
               for p in folder.rglob('*') if p.is_file() and not p.name.startswith('tdr_combined_slide')]
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    data,primary,paths=inputs()
    stats=cohort_statistics(data)
    lalo=next(s for s in stats if s['subject']=='Lalo')
    allangles=pd.read_csv(RELEASE/'multisession/session_angles.csv')
    adjusted=allangles.query("population=='good_mua' and variant=='tokens_duration_adjusted'")
    assert set(adjusted.session)==set(data.session) and adjusted.session.is_unique
    assert set(primary.session)==set(data.session) and primary.session.is_unique
    primary_count=int((primary.delta_ci_low>0).sum())
    adjusted_count=int((adjusted.delta_ci_low>0).sum())
    total=sum(s['actor_closer'] for s in stats)
    ymax=float(np.ceil((data[[ACTOR,OBSERVER]].to_numpy().max()+7)/10)*10)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':17,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(16,9),facecolor='white')
    fig.suptitle('Actor-outcome encoding is more closely aligned with switch evidence',fontsize=25,y=.965)
    fig.text(.5,.885,f'{total} of {len(data)} recordings show closer actor–SE alignment.',ha='center',fontsize=24,color='#243d4b')
    fig.text(.285,.795,f"Lalo — median angles across {lalo['recordings']} recordings",ha='center',fontsize=20)
    # Two independent pair planes occupy the left 53% of the slide.
    actor_ax=fig.add_axes([.035,.475,.495,.285])
    observer_ax=fig.add_axes([.035,.175,.495,.285])
    draw_pair(actor_ax,lalo['actor_se_median_deg'],'Actor',BLUE)
    draw_pair(observer_ax,lalo['observer_se_median_deg'],'Observer',ORANGE)
    fig.text(.285,.155,'Smaller angle = closer neural encoding directions',ha='center',fontsize=16)
    fig.text(.285,.125,'Cohort-summary angles; each diagram has its own pair plane',ha='center',fontsize=12,color='.4')
    for s,position in zip(stats,[[.635,.535,.33,.22],[.635,.18,.33,.22]]):
        ax=fig.add_axes(position)
        g=data[data.subject==s['subject']]
        for item in g.itertuples():
            ax.plot([0,1],[getattr(item,ACTOR),getattr(item,OBSERVER)],color='#adb3b8',lw=.9,alpha=.7,zorder=1)
        ax.scatter(np.zeros(len(g)),g[ACTOR],color=BLUE,s=30,zorder=2)
        ax.scatter(np.ones(len(g)),g[OBSERVER],color=ORANGE,s=30,zorder=2)
        ax.set(xlim=(-.22,1.22),ylim=(0,ymax),xticks=[0,1],xticklabels=['Actor','Observer'],
               yticks=np.arange(0,ymax+1,30))
        ax.tick_params(labelsize=16)
        for tick,color in zip(ax.get_xticklabels(),[BLUE,ORANGE]):tick.set_color(color)
        ax.grid(axis='y',alpha=.12)
        ax.set_title(f"{s['subject']} — {s['recordings']} recordings",fontsize=19,pad=30)
        ax.text(.5,1.015,f"{s['actor_closer']}/{s['recordings']} positive · median paired Δ +{s['median_paired_contrast_deg']:.1f}°",
                transform=ax.transAxes,ha='center',va='bottom',fontsize=13)
    fig.text(.565,.47,'Angle to switch evidence (degrees)',ha='center',va='center',rotation=90,fontsize=18)
    fig.text(.5,.065,f'95% CI above zero: {primary_count}/{len(data)} unadjusted | {adjusted_count}/{len(data)} adjusted',
             ha='center',fontsize=17)
    fig.text(.5,.027,'Adjustment = tokens + duration · conditional within-recording intervals · two monkeys',
             ha='center',fontsize=12,color='.4')
    for ext in ['png','svg']:
        fig.savefig(output/('tdr_combined_slide.'+ext),dpi=300,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)
    data.to_csv(output/'tdr_combined_slide_recordings.csv',index=False)
    flat=pd.DataFrame([{k:v for k,v in s.items() if k!='sessions'} for s in stats])
    flat.to_csv(output/'tdr_combined_slide_summary.csv',index=False)
    source=RELEASE/'multisession/session_angles.csv'
    metadata=dict(animal_summaries=stats,positive_recordings=total,total_recordings=len(data),
        population='good_mua',primary_ci_above_zero=primary_count,adjusted_ci_above_zero=adjusted_count,
        adjustment='Touched-token count and trial duration, not multiple-testing correction',
        intervals='Within-recording paired episode-bootstrap percentile 95%; no multiplicity correction',
        stars_used=False,star_reason='No calibrated recording-level null p-values in released bootstrap outputs',
        y_range_degrees=[0,ymax],displayed_angle_decimals=1,
        geometry='Separate pair planes for medians of angles; no cross-session vector averaging',
        inputs_sha256={str(p.relative_to(ROOT)):sha(p) for p in set(paths+[source])},
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/30_tdr_combined_slide.py']},
        numerical_sha256={p.name:sha(p) for p in output.glob('tdr_combined_slide_*.csv')})
    assert before=={str(p.relative_to(ROOT)):sha(p) for p in protected}
    metadata['previous_artifacts_unchanged']=True
    (output/'tdr_combined_slide.json').write_text(json.dumps(metadata,indent=2)+'\n')
    write_notes(output,metadata,lalo)


def write_notes(output,m,lalo):
    text=f"""# Final combined static TDR slide

Regenerate the single 16:9 slide from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/30_tdr_combined_slide.py

The left diagrams use Lalo's identical set of {lalo['recordings']} primary eligible good + MUA recordings. Median Actor–SE is {lalo['actor_se_median_deg']:.12f}°, and median Observer–SE is {lalo['observer_se_median_deg']:.12f}°. Their difference is {lalo['difference_of_medians_deg']:.12f}°. Separately, the median recording-paired contrast is {lalo['median_paired_contrast_deg']:.12f}°. The two statistics have different definitions. The diagrams show the former two medians rounded to one decimal. Each pair uses its own Euclidean plane with equal coordinate scale, a unit-length arrow per direction and an exact arc. They represent cohort-summary angle values rather than one jointly recorded population. No neuron vectors are combined across recordings.

The right graphs preserve all 43 matched recording pairs, grouped into Lalo and Offenbach, on a common [0,{m['y_range_degrees'][1]:g}] degree axis with zero retained. Every line joins two angles from the same original recording. The paired contrast is Observer–SE minus Actor–SE before computing its within-animal median. tdr_combined_slide_recordings.csv and summary.csv preserve every displayed value at source precision. tdr_combined_slide.json lists the exact cohorts, source files, model hashes, code hashes and rounding.

## Statistical annotation

There are {m['positive_recordings']}/{m['total_recordings']} positive point contrasts. The released original paired-bootstrap intervals lie wholly above zero in {m['primary_ci_above_zero']}/43 recordings; after token/duration adjustment, {m['adjusted_ci_above_zero']}/43 do so. “Unadjusted” and “adjusted” refer to behavioral covariates, not multiplicity correction. These are conditional within-recording percentile intervals from paired episode-cluster resamples. Neither interval set corrects for testing many recordings. Valid bootstrap draw counts vary, and some have fewer than 150 of 200 valid draws. The support count includes those intervals to reproduce the released descriptive count.

The released fraction_gt_zero is a bootstrap fraction, not a calibrated p-value against a null sampling distribution. Exploratory one-sided directional sign tests exist in tdr_robustness/geometry_summary.csv. They assume independent exchangeable session signs within an animal, an assumption repeated recordings cannot establish. They are aggregate tests, not per-recording p-values. They do not justify stars on individual pairs or an overall ***. Thus this slide uses no significance stars. There are two biological subjects. Angular alignment and positive point estimates do not demonstrate causal integration, an evidence-accumulation rate or generalization across animals.

## Inputs and preservation

The generator reuses tdr_presentation.inputs(), which checks the eligible cohort, all archived original-space axis angles, primary interval tables and saved unit/trial counts. It requires corrected tdr/session_results.csv, session_eligibility.csv, multisession/session_angles.csv and per-recording good_mua model.npz, angles.csv and bootstrap.csv.gz. No raw archive, PNG screenshot or refitting is needed. The default output directory is results/presentation_final/tdr_static/. Files with the tdr_combined_slide prefix are new; previous plots, fits and notes are preserved and hash-checked. The earlier cohort diagrams and inference source remain unchanged.

Tests are in tests/test_tdr_combined_slide.py. Results of the executed tests are in tdr_combined_slide_tests.txt. No screenshot or team PowerPoint file was attached, so the figure follows the supplied 53%-left / stacked-right layout and color specification directly.
"""
    (output/'tdr_combined_slide_methods.md').write_text(text)
