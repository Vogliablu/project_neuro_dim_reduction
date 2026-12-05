"""Equal-cell averages of released dPCA projections, without fitting or reorientation."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/project-neuro-dpca-slides')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .corrected_audit import ROOT,OUT as RELEASE
from .dpca import condition_tensor,marginalize

KEY='sub-Lalo_ses-20230120'
TIME_MS=np.arange(50,600,100)
SOURCE=RELEASE/'dpca'/KEY/'good_mua'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curves(model):
    tensor=model['tensor']-model['center']
    full={}
    for name in ['role','outcome','outcome_time']:
        decoded=(model['decoder_'+name]@tensor.reshape(len(tensor),-1)).reshape(model[name].shape)
        np.testing.assert_allclose(decoded,model[name],atol=1e-12)
        full[name]=decoded[0]
    # Axes are role (actor,observer), outcome (reward,no reward), time.
    role=full['role'].mean(axis=1)
    outcome=full['outcome'].mean(axis=0)
    for name,values in [('role',role),('outcome',outcome)]:
        averaged=tensor.mean(axis=2 if name=='role' else 1)
        direct=(model['decoder_'+name][0]@averaged.reshape(len(tensor),-1)).reshape(2,6)
        np.testing.assert_allclose(values,direct,atol=1e-12)
    return role,outcome,full


def save(fig,output,name,metadata):
    for ext in ['png','svg']:
        fig.savefig(output/(name+'.'+ext),dpi=300,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)
    (output/(name+'.json')).write_text(json.dumps(metadata,indent=2)+'\n')


def generate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protected=[p for folder in [RELEASE/'dpca',RELEASE/'presentation/dpca'] for p in folder.rglob('*') if p.is_file()]
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    inputs=[SOURCE/'model.npz',SOURCE/'summary.csv',RELEASE/'dpca/session_results.csv']
    base=RELEASE/'validation'/KEY
    inputs += [base/'features.npz',base/'units.csv',base/'behavior.csv.gz']
    with np.load(inputs[0]) as f:model={k:f[k] for k in f.files}
    summary=pd.read_csv(inputs[1]).iloc[0]
    behavior=pd.read_csv(base/'behavior.csv.gz')
    units=pd.read_csv(base/'units.csv')
    rows=model['rows'];cols=pd.Index(units.unit_id).get_indexer(model['units'])
    assert (cols>=0).all() and len(rows)==summary.n_trials and len(cols)==summary.n_units
    with np.load(base/'features.npz') as f:
        ix=pd.Index(f['feedback_rows']).get_indexer(rows)
        assert (ix>=0).all()
        rates=f['feedback_counts'][ix][:,:,cols]*10
    tensor,cells=condition_tensor((rates-model['mean'])/model['scale'],behavior.iloc[rows][['player','reward']].to_numpy())
    np.testing.assert_allclose(tensor,model['tensor'],atol=1e-12)
    np.testing.assert_array_equal(cells,model['cells'])
    role,outcome,full=curves(model)
    records=[]
    for panel,labels,values in [('social_role',['Actor','Observer'],role),('reward_outcome',['Reward','No reward'],outcome)]:
        for label,series in zip(labels,values):
            records.extend(dict(panel=panel,condition=label,center_ms=t,left_ms=t-50,right_ms=t+50,score=v)
                           for t,v in zip(TIME_MS,series))
    numerical=pd.DataFrame(records)
    numerical.to_csv(output/'main_scores.csv',index=False)
    projection_rows=[]
    for name,values in full.items():
        for r in range(2):
            for o in range(2):
                projection_rows.extend(dict(component=name,role=['Actor','Observer'][r],outcome=['Reward','No reward'][o],
                                            center_ms=t,score=v) for t,v in zip(TIME_MS,values[r,o]))
    pd.DataFrame(projection_rows).to_csv(output/'full_condition_scores.csv',index=False)
    # Quantify which factorial terms remain in the projected score after averaging.
    decomposition=[]
    for name in ['role','outcome']:
        effects=marginalize(full[name][None])
        total=sum((v*v).sum() for k,v in effects.items() if k!='grand')
        for term,v in effects.items():
            if term!='grand':
                decomposition.append(dict(component=name,term=term,score_variance_fraction=(v*v).sum()/total))
    pd.DataFrame(decomposition).to_csv(output/'projected_score_marginalizations.csv',index=False)
    signs={}
    for name in full:
        e=model['encoder_'+name][:,0]
        assert e[np.argmax(abs(e))]>=0
        signs[name]='Largest-absolute first-encoder coefficient is positive, as stored in released fit.'
    meta=dict(recording=KEY,population='good_mua',neurons=len(cols),trials=len(rows),condition_counts=cells.tolist(),
        role_order=['Actor','Observer'],outcome_order=['Reward','No reward'],centers_ms=TIME_MS.tolist(),
        width_ms=100,component=1,weighting='Equal condition means, independent of original trial counts',
        role_curve='mean over outcome axis of released role[0,role,outcome,time]',
        outcome_curve='mean over role axis of released outcome[0,role,outcome,time]',
        sign_convention=signs,uncertainty='No bands; descriptive fixed-model condition means',
        regularizer=float(summary.regularizer),example_heldout_template_r2=float(summary.template_r2),
        units=model['units'].tolist(),original_rows=rows.tolist(),
        inputs_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/25_dpca_presentation.py']},
        numerical_sha256={p.name:sha(p) for p in output.glob('*.csv')},
        packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','matplotlib']})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':17,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(16,9))
    for ax,values,labels,colors,styles,title,ylabel in [
        (axes[0],role,['Actor','Observer'],['#2876b5','#d87822'],['-','-'],'A  Social role','Role-related dPCA score (a.u.)'),
        (axes[1],outcome,['Reward','No reward'],['#287d6c','#784991'],['-','--'],'B  Reward outcome','Outcome-related dPCA score (a.u.)')]:
        for series,label,color,style in zip(values,labels,colors,styles):
            ax.plot(TIME_MS,series,color=color,ls=style,lw=3,marker='o',ms=6,label=label)
        ax.axvline(0,color='.6',lw=1,ls=':')
        ax.set(xlim=(0,600),xticks=np.arange(0,601,100),title=title)
        ax.set_xlabel('Time after feedback (ms)',fontsize=20)
        ax.set_ylabel(ylabel,fontsize=20)
        ax.legend(frameon=False,fontsize=18)
        ax.grid(axis='y',alpha=.12)
    fig.suptitle('Social role and reward in ACC population activity',fontsize=27,y=.95)
    fig.text(.5,.86,'Outcome-averaged role projection                                      Role-averaged outcome projection',
             ha='center',fontsize=16,color='.35')
    fig.text(.5,.08,'Lalo · January 20, 2023 · 17 good + MUA units · 485 trials · released dPCA components',
             ha='center',fontsize=16,color='.3')
    fig.subplots_adjust(left=.09,right=.97,bottom=.20,top=.75,wspace=.26)
    save(fig,output,'main_role_outcome',meta)
    fig,ax=plt.subplots(figsize=(16,9))
    for r in range(2):
        for o in range(2):
            ax.plot(TIME_MS,full['outcome_time'][r,o],color=['#2876b5','#d87822'][r],
                    ls='-' if o==0 else '--',lw=2.8,marker='o',
                    label=f"{['Actor','Observer'][r]} + {['reward','no reward'][o]}")
    ax.set(xlim=(0,600),xticks=np.arange(0,601,100),xlabel='Time after feedback (ms)',
           ylabel='Outcome × time-related dPCA score (a.u.)')
    ax.legend(frameon=False,ncol=2)
    fig.suptitle('Time-dependent outcome-related pattern',fontsize=26,y=.95)
    fig.text(.5,.08,'Lalo · January 20, 2023 · first released outcome × time component · full-condition projections',
             ha='center',fontsize=15)
    fig.subplots_adjust(left=.12,right=.95,bottom=.20,top=.80)
    save(fig,output,'supplementary_outcome_time',meta)
    assert before=={str(p.relative_to(ROOT)):sha(p) for p in protected}
    (output/'preserved_artifacts.json').write_text(json.dumps(dict(unchanged=True,sha256=before),indent=2))
    write_notes(output,meta)


def write_notes(output,meta):
    text="""# dPCA presentation figure

Regenerate from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/25_dpca_presentation.py

The main figure has two large panels. The left compares Actor and Observer after an equal average over rewarded and unrewarded condition means. The right compares Reward and No reward after an equal average over actor and observer condition means. Both use the first released component for the respective marginalization, with arbitrary units. The curves describe population projections rather than individual-neuron firing rates.

## Exact calculation and weighting

The released tensor is neuron × role × outcome × time, with actor then observer and reward then no reward. It contains condition means of single-trial rates standardized with the released per-neuron mean and SD across trials and time. The source model has 17 good + MUA units and 485 original feedback trials. Cell counts are [[173,77],[161,74]]. Means within cells use all eligible trials. Factorial averaging gives each cell equal weight regardless of its trial count.

DemixedPCA.transform applies each stored decoder to the FULL centered tensor. Its saved role and outcome arrays are therefore full-condition decoder projections. A component name describes its fitted target marginalization, and does not guarantee perfect demixing of its scores. We reconstruct those arrays from the decoder and centered tensor and check exact numerical agreement. Then role[0].mean(axis=1) gives two outcome-averaged role curves. outcome[0].mean(axis=0) gives two role-averaged outcome curves. By linearity these also match applying the original decoders to the corresponding factor-averaged centered tensors. The trial tensor is independently reconstructed from saved feedback counts, original labels, trial rows, unit IDs and the released normalization.

The repository's marginalize function is equal-cell functional ANOVA with seven main/interaction terms plus a grand mean. Averaging over outcomes cancels all outcome-containing contrasts in the role projection. Shared time effects and role × time terms can remain, as well as the role term and grand mean. Similarly, role averaging removes role-containing contrasts in the outcome projection, but shared time and outcome × time can remain. Thus the two-curve figure is an averaged view of the released projections, rather than a projection of only the isolated pure main-effect tensor. A pure role or outcome marginal alone would be time independent under this convention. projected_score_marginalizations.csv quantifies the factorial content of the original full scores. No extra centering or leakage subtraction was introduced for appearance.

All components retain their released signs. The existing solver makes the largest-absolute encoder coefficient positive and applies the same orientation to its decoder. The joint sign of encoder/decoder is mathematically arbitrary. Positive plotted score does not intrinsically mean more actor activity, more reward, or higher firing rate.

## Timing and interpretation

Six original disjoint 100 ms feedback bins are preserved, with centers 50, 150, 250, 350, 450 and 550 ms and support [0,600) ms. Dots show the exact six estimates. Straight connecting segments are visual guides. There is no resampling, smoothing, intermediate estimate or uncertainty band.

The example is descriptive. It shows role- and outcome-associated differences in this fixed recording. Its held-out template R² is """+f"{meta['example_heldout_template_r2']:.3f}"+""". The primary released cohort has nine eligible recordings, with median held-out template R² of 0.111 in Lalo and 0.078 in Offenbach. These modest generalization scores limit conclusions beyond the observed means. Neither apparent separation nor a demixed axis establishes causality.

Marginalization variance measures equal-cell condition-mean factorial energy. It has a different definition from PCA explained single-trial variance, fitted-component reconstruction energy, and held-out template R². No PCA variance percentages are attached to these component curves.

## Supplementary material

supplementary_outcome_time shows all four condition projections on the first released outcome × time decoder. Its target is a time-dependent outcome pattern. As with the main projections, the actual score can contain contributions from other terms. It retains source signs and all condition identities.

The existing full variance partition and validation figure remains available, unchanged, at results/full_dataset_corrected/presentation/dpca/variance_and_validation.svg and .png. It is supplementary context for this simpler main slide.

## Inputs, metadata and tests

Required repository-relative inputs are model.npz and summary.csv under results/full_dataset_corrected/dpca/sub-Lalo_ses-20230120/good_mua/, the cohort session_results.csv, and features.npz, units.csv and behavior.csv.gz under the matching corrected validation directory. Raw archives and older plotting caches are unnecessary. Existing numpy, pandas, matplotlib and the repository's dPCA code suffice.

Each SVG and 300 dpi 4800 × 2700 PNG has a matching JSON with input/code/data hashes, package versions, timing, labels, cell counts, trial rows, unit IDs and sign conventions. main_scores.csv supplies exactly the plotted values; full_condition_scores.csv preserves the contributing projections. The prior-artifact hash manifest verifies that released fits and older figures did not change. No fit, component reorientation or source-data modification occurs.

Run tests with:

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_dpca_presentation.py tests/test_dpca.py

The figure follows the requested white background and readable slide styling. No team PowerPoint file was available. tests.txt records the actual test outcome, including legacy artifact prerequisites when absent.
"""
    (output/'METHODS.md').write_text(text)
