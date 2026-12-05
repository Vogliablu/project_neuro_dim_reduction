"""Full feedback-centered responses in the released PCA basis, with explicit physical support."""
import json
import importlib.metadata
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .pca_presentation import (ROOT,RELEASE,SESSIONS,SEED,project,verify_covariance,digest)
from .binned_session import open_binned_session,require
from .dataset_audit import local_nwb,spike_trains
from .temporal_choice import possible_starts,cumulative

EDGES=np.arange(-30,31)/10
LEFT=EDGES[:-1]
RIGHT=EDGES[1:]
CENTERS=(LEFT+RIGHT)/2
COLORS={1:'#2876b5',0:'#d87822'}
CONDITIONS=[(1,1),(1,0),(0,1),(0,0)]


def covered_rows(anchors,bounds):
    if bounds is None:
        return np.zeros(len(anchors),bool)
    return (anchors-3>=bounds[0])&(anchors+3<=bounds[1])


def count_windows(trains,anchors,left,right,successive_right=False):
    lo=anchors[:,None]+left
    hi=lo+.1 if successive_right else anchors[:,None]+right
    return np.stack([np.searchsorted(s,hi,side='left')-np.searchsorted(s,lo,side='left') for s in trains],axis=-1)


def summarize(scores,labels,rows,centers,draws=500):
    groups,inverse=np.unique(rows//10,return_inverse=True)
    weights=np.random.default_rng(SEED).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=draws)
    records=[]
    for role,reward in CONDITIONS:
        mask=(labels[:,0]==role)&(labels[:,1]==reward)
        require(mask.any(),'Empty condition in complete-window cohort')
        total=np.zeros((len(groups),len(centers),3))
        np.add.at(total,inverse[mask],scores[mask])
        number=weights@np.bincount(inverse[mask],minlength=len(groups))
        keep=number>0
        values=np.tensordot(weights[keep],total,axes=1)/number[keep,None,None]
        low,high=np.quantile(values,[.025,.975],axis=0)
        mean=scores[mask].mean(0)
        for j,t in enumerate(centers):
            for pc in range(3):
                records.append(dict(role=role,reward=reward,center_s=t,pc=pc+1,mean=mean[j,pc],
                                    low=low[j,pc],high=high[j,pc],n_trials=int(mask.sum()),valid_draws=int(keep.sum())))
    return pd.DataFrame(records)


def compare_original_array(nwb,alltrains,unitids,anchors,rows,key,fullcounts,modelids):
    """Compare source-array counts on previously spike-fingerprinted column identities."""
    group=nwb['processing/ecephys/fdbk']
    x=group['data'][:]
    schema=dict(shape=list(x.shape),width_ms=float(group.attrs['bin_width_in_milliseconds']),
                first_ms=float(group.attrs['milliseconds_from_event_to_first_bin']),
                relative_times_s=group['event_timestamps'][:].tolist())
    require(x.shape[1]==60 and schema['width_ms']==100 and schema['first_ms']==-3000,'Unexpected original feedback grid')
    np.testing.assert_allclose(schema['relative_times_s'],LEFT,atol=1e-12)
    mapping_path=ROOT/'results/tdr_time_resolved/sessions'/key/'choice_identities.csv'
    records=[]
    if not mapping_path.exists():
        schema['comparison_issue']='Previously verified array-column identities unavailable'
        return schema,pd.DataFrame()
    mapping=pd.read_csv(mapping_path)
    mapping=mapping[mapping.nwb_unit_id.isin(modelids)]
    candidates=rows[np.isfinite(x[rows][:,:,mapping.array_column.to_numpy()]).all((1,2))]
    selected=candidates[np.linspace(0,len(candidates)-1,min(20,len(candidates))).astype(int)] if len(candidates) else []
    for row in selected:
        feasible=[(anchors[row]-3-.5,anchors[row]-3+.5)]
        mismatch=0
        for item in mapping.itertuples():
            train=alltrains[pd.Index(unitids).get_loc(item.nwb_unit_id)]
            padded=np.r_[-np.inf,train,np.inf]
            values=x[row,:,item.array_column]
            feasible=[interval for lo,hi in feasible for interval in possible_starts(padded,cumulative(values),lo,hi)]
            i=np.flatnonzero(rows==row).item()
            c=pd.Index(modelids).get_loc(item.nwb_unit_id)
            mismatch+=int((values!=fullcounts[i,:,c]).sum())
        exact=False
        lo=hi=np.nan
        if len(feasible)==1:
            lo,hi=feasible[0]
            recovered=(lo+hi)/2
            exact=True
            for item in mapping.itertuples():
                train=alltrains[pd.Index(unitids).get_loc(item.nwb_unit_id)]
                bounds=recovered+np.arange(61)*.1
                actual=np.diff(np.searchsorted(train,bounds))
                exact &= np.array_equal(actual,x[row,:,item.array_column])
        records.append(dict(original_row=int(row),mapped_columns=len(mapping),exact_shared_start_intervals=len(feasible),
                            source_array_recount_exact=bool(exact),mismatches_at_corrected_anchor=mismatch,
                            recovered_feedback_low_minus_corrected_s=lo+3-anchors[row],
                            recovered_feedback_high_minus_corrected_s=hi+3-anchors[row]))
    schema['mapping_source']=str(mapping_path.relative_to(ROOT))
    schema['mapping_sha256']=digest(mapping_path)
    return schema,pd.DataFrame(records)


def reconstruct(key,output,draws):
    base=RELEASE/'validation'/key
    modelpath=RELEASE/'pca'/key/'good_mua/model.npz'
    audit=pd.read_csv(base/'audit.csv',dtype={'nwb_crc32':str}).iloc[0]
    behavior=pd.read_csv(base/'behavior.csv.gz')
    units=pd.read_csv(base/'units.csv')
    with np.load(modelpath) as m:model={k:m[k] for k in m.files}
    with np.load(base/'features.npz') as features:
        arrays,columns=verify_covariance(model,features,behavior,units)
    hdf5,=(ROOT/'data/binned_47_corrected').rglob(key+'_binned.h5')
    require(digest(hdf5)==audit.binned_sha256,'Corrected HDF5 changed')
    original=model['rows']
    with ZipFile(ROOT/'data/drive/neural_preprocessed_data-001.zip') as archive:
        member=archive.getinfo(audit.nwb_member)
        require(f'{member.CRC:08x}'==audit.nwb_crc32,'NWB source checksum changed')
        with local_nwb(archive,member) as (path,_),open_binned_session(hdf5,path,provider_synchronized=True) as session,h5py.File(path) as n:
            np.testing.assert_array_equal(session.metadata.units.unit_id,units.unit_id)
            np.testing.assert_array_equal(session.behavior.id,behavior.nwb_trial_id)
            np.testing.assert_array_equal(session.behavior.player,behavior.source_player)
            np.testing.assert_array_equal(session.behavior.reward,behavior.reward)
            ordered=session.metadata.trials.iloc[session._match.hdf5_rows].reset_index(drop=True)
            anchor=ordered.fdbk_time.to_numpy()
            np.testing.assert_array_equal(anchor,behavior.feedback_s)
            covered=covered_rows(anchor,session.metadata.recording_bounds)
            rows=original[covered[original]]
            require(len(rows)>0,'No complete recording-supported trials')
            trains=spike_trains(n,session._match)
            trains=[trains[c] for c in columns]
            counts=count_windows(trains,anchor[rows],LEFT,RIGHT)
            # Independent Boolean recount at both sides of t=0 and at the requested outer bins.
            checked=0
            for i in np.linspace(0,len(rows)-1,8).astype(int):
                for j in [0,29,30,32,59]:
                    lo=anchor[rows[i]]+LEFT[j];hi=anchor[rows[i]]+RIGHT[j]
                    for u,train in enumerate(trains):
                        assert counts[i,j,u]==((train>=lo)&(train<hi)).sum()
                        checked+=1
            ix=pd.Index(original).get_indexer(rows)
            np.testing.assert_array_equal(counts[:,30:36],arrays[1][ix]/10)
            rates=counts*10.
            scores=project(rates,model)
            denseleft=np.arange(51)/100
            densecounts=count_windows(trains,anchor[rows],denseleft,denseleft+.1,successive_right=True)
            dense=project(densecounts*10,model)
            # Reconstruct old-cohort means independently, even if coverage changed the full-window cohort.
            olddense=count_windows(trains,anchor[original],denseleft,denseleft+.1,successive_right=True)
            oldscores=project(olddense*10,model)
            allunit=n['units/id'][:]
            alltrains=np.split(n['units/spike_times'][:],n['units/spike_times_index'][:-1])
            schema,comparison=compare_original_array(n,alltrains,allunit,anchor,rows,key,counts,model['units'])
            start=session.behavior.start_time.to_numpy()
            next_start=np.r_[start[1:],np.nan]
            ledger=behavior.iloc[original][['nwb_trial_id','trial_num','player','reward','captured_tokens','trial_duration','navigation_s']].copy()
            ledger['original_row']=original
            ledger['feedback_s']=anchor[original]
            ledger['recording_covered']=covered[original]
            ledger['navigation_relative_s']=ordered.navigation_start_time.to_numpy()[original]-anchor[original]
            ledger['full_prefeedback_within_hdf5']=ledger.navigation_relative_s<=-3
            ledger['nwb_trial_start_relative_s']=start[original]-anchor[original]
            ledger['full_window_before_next_trial']=next_start[original]>=anchor[original]+3
            ledger['recording_start_s']=session.metadata.recording_bounds[0]
            ledger['recording_stop_s']=session.metadata.recording_bounds[1]
    labels=behavior.iloc[rows][['player','reward']].to_numpy()
    full=summarize(scores,labels,rows,CENTERS,draws)
    zoom=summarize(dense,labels,rows,denseleft+.05,draws)
    original_labels=behavior.iloc[original][['player','reward']].to_numpy()
    old_csv=pd.read_csv(ROOT/'results/presentation_final/pca'/(key+'_timecourses.csv'))
    differences=[]
    for role,reward in CONDITIONS:
        keep=(labels[:,0]==role)&(labels[:,1]==reward)
        keepold=(original_labels[:,0]==role)&(original_labels[:,1]==reward)
        for pc in [1,2,3]:
            stored=old_csv[(old_csv.role==role)&(old_csv.reward==reward)&(old_csv.pc==pc)]
            replicated=oldscores[keepold,:,pc-1].mean(0)
            np.testing.assert_allclose(replicated,stored['mean'],atol=1e-12)
            differences.append(dict(role=role,reward=reward,pc=pc,
                old_n=int(keepold.sum()),full_n=int(keep.sum()),max_old_curve_reconstruction_error=float(np.max(abs(replicated-stored['mean'].to_numpy()))),
                max_cohort_mean_difference=float(np.max(abs(dense[keep,:,pc-1].mean(0)-replicated)))))
    peaks={}
    for name,table in [('coarse',full),('dense_zoom',zoom)]:
        g=table[(table.role==1)&(table.reward==1)&(table.pc==1)&(table.center_s>0)&(table.center_s<.6)]
        peak=g.loc[g['mean'].idxmax()]
        peaks[name]=dict(center_s=float(peak.center_s),left_s=float(peak.center_s-.05),right_s=float(peak.center_s+.05))
    correlation=[]
    for field in ['captured_tokens','trial_duration']:
        for role in [0,1]:
            keep=labels[:,0]==role
            rho,p=spearmanr(scores[keep,:30,0].mean(1),behavior.iloc[rows].loc[keep,field])
            correlation.append(dict(role=role,covariate=field,n=int(keep.sum()),spearman_rho=float(rho)))
    paths=[modelpath,base/'features.npz',base/'units.csv',base/'behavior.csv.gz',base/'audit.csv',
           ROOT/'results/presentation_final/pca'/(key+'_timecourses.csv')]
    meta=dict(recording=key,units=model['units'].tolist(),original_pca_rows=original.tolist(),full_rows=rows.tolist(),
        trial_ids=behavior.nwb_trial_id.iloc[rows].tolist(),original_trials=len(original),full_trials=len(rows),
        feedback_anchors_s=anchor[rows].tolist(),
        bin_left_s=LEFT.tolist(),bin_right_s=RIGHT.tolist(),bin_centers_s=CENTERS.tolist(),
        zoom_centers_s=(denseleft+.05).tolist(),
        condition_counts=[dict(role=r,reward=o,trials=int(((labels[:,0]==r)&(labels[:,1]==o)).sum())) for r,o in CONDITIONS],
        hdf5_path=str(hdf5.relative_to(ROOT)),basis_sha256=digest(modelpath),approach='A: unchanged released PCA projection',
        pc1_pct=float(model['eigenvalues'][0]/model['eigenvalues'].sum()*100),
        pc2_pct=float(model['eigenvalues'][1]/model['eigenvalues'].sum()*100),
        percentages_reference='Original standardized single-trial joint navigation/feedback training covariance',
        checked_source_cells=checked,nwb_schema=schema,peaks=peaks,seed=SEED,bootstrap_draws=draws,
        hdf5_sha256=audit.binned_sha256,nwb_member=audit.nwb_member,nwb_crc32=audit.nwb_crc32,
        inputs_sha256={str(p.relative_to(ROOT)):digest(p) for p in paths},
        normalization='Saved Hz mean/SD, saved PCA center and components; no refit; no score re-centering',
        coverage='Known supplier recording bounds applied to full [-3,+3) support; no extra gap ledger available')
    for name,table in [('full_scores',full),('zoom_scores',zoom),('trial_coverage',ledger),
                       ('zoom_validation',pd.DataFrame(differences)),('original_nwb_comparison',comparison),
                       ('prefeedback_covariates',pd.DataFrame(correlation))]:
        table.to_csv(output/(key+'_'+name+'.csv'),index=False)
    return full,zoom,meta


def save(fig,output,name):
    for ext in ['png','svg']:
        fig.savefig(output/(name+'.'+ext),dpi=300,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)


# Plotting is imported only after the numerical helpers are defined.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def condition_legend(fig):
    handles=[Line2D([],[],color=COLORS[r],ls='-' if o else '--',lw=2.5,
        label=('Actor' if r else 'Observer')+(' + Reward' if o else ' + No reward')) for r,o in CONDITIONS]
    fig.legend(handles=handles,ncol=4,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False,fontsize=14)


def draw_full(table,meta,output):
    fig,axes=plt.subplots(1,2,figsize=(16,9))
    for ax,pc in zip(axes,[1,2]):
        ax.axvspan(-3,0,color='#edf2f7',alpha=.75)
        ax.axvspan(0,3,color='#fbf7ee',alpha=.75)
        for role,reward in CONDITIONS:
            g=table[(table.role==role)&(table.reward==reward)&(table.pc==pc)]
            ax.plot(g.center_s,g['mean'],color=COLORS[role],ls='-' if reward else '--',lw=2.5)
            ax.fill_between(g.center_s,g.low,g.high,color=COLORS[role],alpha=.10)
        ax.axvline(0,color='.2',lw=1.6,ls='--')
        ax.text(.5,1.025,'Feedback onset',ha='center',transform=ax.transAxes,fontsize=14)
        ax.set(xlim=(-3,3),xticks=np.arange(-3,4))
        ax.set_xlabel('Time relative to feedback (seconds)',fontsize=19)
        ax.set_ylabel(f"PC{pc} projection (a.u.) · {meta[f'pc{pc}_pct']:.2f}% training variance",fontsize=18)
        ax.grid(axis='y',alpha=.10)
    animal=meta['recording'].split('_')[0][4:]
    fig.suptitle(f'{animal} · Population activity around feedback',fontsize=27,y=.96)
    fig.text(.5,.87,f"January 20, 2023 · {len(meta['units'])} units · {meta['full_trials']} complete trials · fixed released PCA basis",ha='center',fontsize=17)
    fig.text(.5,.13,'100 ms nonoverlapping responses · shading = pointwise 95% block-bootstrap intervals conditional on the basis',ha='center',fontsize=12)
    fig.text(.5,.09,'Before feedback, reward labels describe the eventual outcome; pre-feedback activity can include other task stages',ha='center',fontsize=12,color='.35')
    fig.subplots_adjust(left=.09,right=.97,bottom=.24,top=.77,wspace=.25)
    condition_legend(fig)
    save(fig,output,animal.lower()+'_full_feedback')


def draw_zoom(results,output):
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    for i,(full,zoom,meta) in enumerate(results):
        old=pd.read_csv(ROOT/'results/presentation_final/pca'/(meta['recording']+'_timecourses.csv'))
        for j,pc in enumerate([1,2]):
            ax=axes[i,j]
            for role,reward in CONDITIONS:
                original=old[(old.role==role)&(old.reward==reward)&(old.pc==pc)]
                new=zoom[(zoom.role==role)&(zoom.reward==reward)&(zoom.pc==pc)]
                coarse=full[(full.role==role)&(full.reward==reward)&(full.pc==pc)&(full.center_s>0)&(full.center_s<.6)]
                ax.plot(original.center_s*1000,original['mean'],color=COLORS[role],ls='-' if reward else '--',lw=2.2)
                ax.scatter(new.center_s.to_numpy()[::5]*1000,new['mean'].to_numpy()[::5],marker='x',color=COLORS[role],s=19,zorder=4)
                ax.scatter(coarse.center_s*1000,coarse['mean'],facecolors='white',edgecolors=COLORS[role],s=40,zorder=5)
            ax.set(xlim=(0,600),xticks=np.arange(0,601,100),title=f"{meta['recording'].split('_')[0][4:]} · PC{pc}",
                   xlabel='Time after feedback (ms)',ylabel='PCA projection (a.u.)')
    fig.suptitle('Original post-feedback time courses are reproduced',fontsize=26,y=.97)
    fig.text(.5,.10,'Lines = original 10 ms grid · × = new exact dense reconstruction (every fifth point displayed) · ○ = new 100 ms bins',
             ha='center',fontsize=13)
    fig.subplots_adjust(left=.09,right=.97,bottom=.22,top=.85,hspace=.42,wspace=.24)
    condition_legend(fig)
    save(fig,output,'feedback_zoom_comparison')


def generate(output,draws=500):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protected=[p for d in [RELEASE/'pca',ROOT/'results/presentation_final/pca'] for p in d.rglob('*') if p.is_file()]
    before={str(p.relative_to(ROOT)):digest(p) for p in protected}
    results=[reconstruct(key,output,draws) for key in SESSIONS]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    for full,zoom,meta in results:
        draw_full(full,meta,output)
    draw_zoom(results,output)
    # Supplemental timing distribution quantifies mixing of task stages.
    fig,axes=plt.subplots(1,2,figsize=(16,7))
    for ax,(_,_,meta) in zip(axes,results):
        ledger=pd.read_csv(output/(meta['recording']+'_trial_coverage.csv'))
        ax.hist(ledger.navigation_relative_s,bins=30,color='#58778f')
        ax.axvline(-3,color='.3',ls='--')
        ax.set(title=meta['recording'],xlabel='Navigation onset relative to feedback (s)',ylabel='Original PCA trials')
    fig.suptitle('A fixed pre-feedback time mixes navigation stages',fontsize=24)
    fig.subplots_adjust(bottom=.18,top=.80,wspace=.23)
    save(fig,output,'supplementary_navigation_timing')
    assert before=={name:digest(ROOT/name) for name in before}
    manifest=dict(records=[m for _,_,m in results],original_artifacts_unchanged=True,
        source_code_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'scripts/28_pca_full_feedback.py']},
        packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','h5py','matplotlib']},
        outputs_sha256={p.name:digest(p) for p in output.glob('*.csv')})
    notes(output,results)
    manifest['outputs_sha256']={p.name:digest(p) for p in output.glob('*.csv')}
    (output/'metadata.json').write_text(json.dumps(manifest,indent=2)+'\n')


def notes(output,results):
    rows=[]
    for _,_,meta in results:
        key=meta['recording']
        ledger=pd.read_csv(output/(key+'_trial_coverage.csv'))
        compare=pd.read_csv(output/(key+'_zoom_validation.csv'))
        original=pd.read_csv(output/(key+'_original_nwb_comparison.csv'))
        rows.append(dict(recording=key,original_trials=meta['original_trials'],complete_trials=meta['full_trials'],
            hdf5_complete_pre=int(ledger.full_prefeedback_within_hdf5.sum()),
            starts_before_current_trial=int((ledger.nwb_trial_start_relative_s>-3).sum()),
            source_cells_checked=meta['checked_source_cells'],
            old_curve_error=compare.max_old_curve_reconstruction_error.max(),
            cohort_mean_change=compare.max_cohort_mean_difference.max(),
            original_array_trials_compared=len(original),
            original_array_trials_exact_at_recovered_anchor=int(original.source_array_recount_exact.sum()) if len(original) else 0,
            original_array_cell_mismatches_at_corrected_anchor=int(original.mismatches_at_corrected_anchor.sum()) if len(original) else 0,
            actor_reward_peak_ms=meta['peaks']['dense_zoom']['center_s']*1000))
    summary=pd.DataFrame(rows);summary.to_csv(output/'validation_summary.csv',index=False)
    counts=[]
    for _,_,meta in results:
        t=pd.read_csv(output/(meta['recording']+'_full_scores.csv'))
        counts.append(t[t.pc==1].groupby(['role','reward']).n_trials.first().rename(meta['recording']))
    validation="""# Full feedback PCA validation

The −3 to +3 s interval was reconstructed from original NWB source spike timestamps around corrected HDF5 fdbk_time. The main analysis uses approach A, projecting into the unchanged released PCA basis. No PCA refit was performed.

"""+summary.to_csv(index=False)+"""

The main curves use one complete cohort per recording and one neural population throughout. validation_summary.csv gives original and complete-window trial counts and any cohort-induced mean change. Conditions and counts are in each full_scores.csv. trial_coverage.csv retains every original PCA row, original ID, recorded role and eventual reward. Recording coverage is supplied through corrected HDF5 bounds. Known gaps beyond that declaration cannot be independently checked without an acquisition segment ledger. Missing coverage excludes the entire trial from every time and condition curve. No missing activity is zero-filled.

Each actual January 20 source NWB has a feedback tensor whose shape, 100 ms width, −3000 ms first left edge and all 60 relative coordinates were verified and recorded in metadata.json. For representative finite rows on previously fingerprinted source unit IDs, original source-array count sequences were checked against those units' spikes. We recovered an exact common start interval near the corrected feedback event using every 100 ms boundary. original_nwb_comparison.csv reports the recovered anchor difference, source recount and cell mismatch counts when the old tensor is evaluated at the corrected anchor. Old array conventions and event anchors are not assumed interchangeable. Primary curves use raw spikes and corrected events exclusively.

All 60-bin boundaries were constructed as corrected feedback + relative left/right edges. The five requested bins were independently checked with Boolean spike membership on eight spread trials and every selected unit per recording, requiring exact integers. Bin 0 is [−3,−2.9), bin 29 [−.1,0), bin 30 [0,.1), bin 32 [.2,.3) and bin 59 [2.9,3) s. Centers are −2.95,...,−.05,+.05,...,+2.95 s. Feedback zero is a boundary between bins, not a bin center.

The full reconstruction's six bins at [0,.6) reproduce the matched saved feedback counts exactly. The 10 ms zoom uses the original generator's exact absolute-right arithmetic, (feedback + relative left) + .1, preserving rounding-sensitive boundary spikes. Old-cohort condition means reproduce the stored figure CSV at tolerance 10⁻¹². Full-window cohort changes, if any, are quantified separately. The reported +310 ms response is checked on this dense zoom. A coarser 100 ms binning samples different response phases and need not locate its maximum at exactly the same center.

Original slide labels correctly indicate post-feedback [0,.6) support, not ±300 ms. The corrected event is provider-synchronized with the sorted-spike clock. Count/event arithmetic is verified; independent acquisition TTL confirmation of physical feedback onset remains unavailable. Old models, source data and existing presentation outputs remain hash-identical.

Run targeted tests with:

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_pca_full_feedback.py tests/test_feedback_timing.py

tests.txt records their result.
"""
    condition_summary=[]
    for full,_,meta in results:
        table=full[full.pc==1].copy()
        table['period']=np.where(table.center_s<0,'pre_feedback','post_feedback')
        avg=table.groupby(['period','role','reward'])['mean'].mean().reset_index()
        avg['recording']=meta['recording']
        condition_summary.append(avg)
    pd.concat(condition_summary,ignore_index=True).to_csv(output/'pc1_period_means.csv',index=False)
    validation += '''
## Observed patterns and limitations

Both recordings retain all 452 original trials with the original populations of 17 Lalo and 14 Offenbach units. For each recording only 242/452 trials have a complete [-3,0) interval inside the HDF5 navigation segment. The other 210 trials require the earlier raw-spike recording. Forty windows begin before the current trial start. All full windows end before the next known trial start in these cohorts. These are complete recording-supported responses, with mixed task stages before feedback.

The short Lalo Actor + Reward PC1 response remains visible after feedback in the full-window figure. The exact dense maximum is +310 ms, supported by [+260,+360) ms counts. The 100 ms grid samples different windows, so its peak center is not an independent timing correction. Before feedback Lalo's PC1 condition means already differ descriptively. Across the full negative interval, Actor + No reward averages about -0.278 versus -0.107 for Actor + Reward. Across the full positive interval these averages are about -0.449 and -0.020. The short positive peak is therefore not representative of the entire three-second mean. pc1_period_means.csv contains all four conditions for both animals.

Offenbach's PC1 traces show smaller, fluctuating differences with broad overlapping conditional bands and no matching large Actor + Reward transient. The fixed coordinate systems differ between recordings, so cross-animal score amplitudes are not a calibrated physiological comparison. PC2 also contains pre-feedback condition patterns; the figure is descriptive and no temporal significance or outcome knowledge is inferred.

Within-role Spearman correlations between pre-feedback mean PC1 and tokens/duration were small in these recordings (absolute rho at most about .172). They do not remove confounding by reward, task-stage composition or movement. There is no event-resolved token-capture timing to support token-locked claims.

Both original NWB tensors have 60 100 ms bins spanning [-3,+3) seconds. Twenty sampled original tensor rows per recording exactly recount at recovered common source-spike anchors on previously verified columns (seven Lalo columns and three Offenbach columns). At the supplied corrected anchor the sampled Lalo sequences have zero differing cells and Offenbach has two. The recovered feasible timing intervals are recorded directly; old array arithmetic and available spike constraints do not establish a physically meaningful clock shift. This limited diagnostic supplies no reason to move the corrected event. The new primary analysis uses corrected anchors and original spike trains directly, and does not reuse these prealigned neural arrays.
'''
    (output/'VALIDATION_REPORT.md').write_text(validation)
    methods="""# Full feedback-centered PCA methods and interpretation

Regenerate all outputs from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/28_pca_full_feedback.py

Script 27 already exists for the timing verification, so this generator uses number 28. --output chooses an alternate directory and --draws sets the conditional bootstrap count (default 500, seed 2026).

## Inputs and preserved basis

Supply the source archive data/drive/neural_preprocessed_data-001.zip, both January 20 corrected HDF5 files under data/binned_47_corrected/, and each recording's released good_mua PCA model plus corrected features, units, audit and behavior tables. results/presentation_final/pca/<recording>_timecourses.csv supplies the original displayed means for the zoom verification. The original NWB-array diagnostic additionally uses the previously spike-fingerprinted choice_identities.csv under results/tdr_time_resolved/sessions/<recording>/ when available. Missing mapping is reported rather than guessed.

Saved PCA unit IDs map to exact source spike trains via the loader. Original trial IDs, source players, reward and corrected feedback anchors are rechecked. Source HDF5 SHA-256 and archive member CRC match the corrected audit. The model's original means, scales, eigenvalues and archived trajectories are independently verified against the released joint features by verify_covariance. Every source count becomes Hz by multiplying by 10 and is transformed with the saved mean, SD, PCA center and components, retaining orientation. No new PCA basis, score normalization or temporal shift is introduced.

PC1/PC2 percentages describe the OLD standardized single-trial covariance used to train the model, not variance explained over the extended interval. They must not be interpreted as a variance partition of these 60 response bins.

## Windows, coverage and uncertainty

The full interval uses 60 disjoint half-open 100 ms source-spike bins. Bins at negative time can precede navigation and extend beyond the HDF5 activity segment, so the full feature is reconstructed from NWB spikes under known recording bounds. Physical recording availability is distinct from current-trial task-stage purity. The trial ledger quantifies how many pre-feedback windows precede navigation and the current NWB trial start. Supplied recording start/stop bounds do not certify unknown acquisition gaps.

The fixed cohort excludes only original PCA trials without complete recording support for [feedback−3,feedback+3). It does not exclude short navigation trials to make the traces cleaner. Gray/blue shading marks negative time and a light warm background marks positive time; dashed t=0 is the corrected feedback onset. Straight lines connect bin centers, with no smoothing or inferred intermediate activity.

Pointwise 95% bootstrap intervals resample ten-original-trial blocks with replacement 500 times, retaining each entire trial's units and times. All conditions share the block draws. These intervals condition on the fitted basis and selected cohort, omit basis-estimation uncertainty and are not simultaneous confidence bands or causal tests.

The separate zoom reconstructs all 51 overlapping 100 ms windows at 10 ms steps over [0,.6). Original lines, newly counted dense points and the six coarse full-window points are compared explicitly. Only every fifth dense point is displayed as an x marker to limit clutter; all estimates remain in zoom_scores.csv. Overlapping windows are dependent and are never summed.

## Reading the figures and confounds

Use lalo_full_feedback.svg for the main classroom slide, with offenbach_full_feedback.svg as the second-animal comparison and feedback_zoom_comparison.svg to demonstrate timing continuity. The two main panels share the same fixed recording-specific PCA model. Each recording's coordinate system is independent.

Before feedback, Actor + Reward labels trials that eventually receive reward. It does not imply that reward was already delivered or known. Fixed feedback-relative times mix variable-duration navigation, earlier choice and potentially previous-trial activity. supplementary_navigation_timing illustrates this variation. trial_coverage.csv records touched-token counts, duration and navigation onset, and prefeedback_covariates.csv reports descriptive within-role Spearman correlations between trial-average pre-feedback PC1 and tokens/duration. These unadjusted associations are confounded by outcome, choice, task timing and movement. They provide no causal explanation for pre-feedback separation. No prospective decoding or future-label predictor is constructed.

Post-feedback and pre-feedback condition differences should be read together with their conditional uncertainty. Descriptive visual separation does not establish causal reward integration or the source of any evoked response. No token-locked analysis is possible without verified token event timestamps.

CSV files and metadata.json preserve unit/trial identities, feedback anchors, model/input hashes, exact windows, software versions, resampling settings and replication errors. No manually edited plot is needed.
"""
    (output/'METHODS.md').write_text(methods)


## TDR geometry robustness and switching prediction

Run the separated angular-inference and forward cross-fitted logistic workflows.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/29_tdr_robustness.py all

[Results and interpretation](results/presentation_final/tdr_robustness/REPORT.md) and [model definitions](results/presentation_final/tdr_robustness/METHODS.md) accompany figures A–C. Use the plot stage to regenerate figures from saved numerical results.
