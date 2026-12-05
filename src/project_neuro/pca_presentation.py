"""Fixed-basis PCA slides regenerated from released fits and exact source spikes."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault('MPLCONFIGDIR','/tmp/project-neuro-pca-slides')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import h5py
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .binned_session import open_binned_session, require
from .corrected_audit import ROOT, OUT as RELEASE
from .dataset_audit import local_nwb, spike_trains
from .pca import participation_ratio

SESSIONS=('sub-Lalo_ses-20230120','sub-Offenbach_ses-20230120')
LEFT=np.arange(51)/100
WIDTH=.1
SEED=2026
DRAWS=500
COLORS={1:'#bd343c',0:'#236bb0'}
CONDITIONS=[(1,1),(1,0),(0,1),(0,0)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project(rates,model):
    """The released training mean, SD, PCA center and components are fixed."""
    return ((rates-model['mean'])/model['scale']-model['center'])@model['components'][:3].T


def verify_covariance(model,features,behavior,units):
    rows=model['rows']
    columns=pd.Index(units.unit_id).get_indexer(model['units'])
    require((columns>=0).all(),'Missing PCA unit IDs')
    arrays=[]
    for epoch in ['navigation','feedback']:
        index=pd.Index(features[epoch+'_rows']).get_indexer(rows)
        require((index>=0).all(),'Missing PCA trial IDs')
        arrays.append(features[epoch+'_counts'][index][:,:,columns]*10.)
    rates=np.concatenate(arrays,axis=1)
    flat=rates.reshape(-1,len(columns))
    np.testing.assert_allclose(flat.mean(0),model['mean'],atol=1e-10)
    np.testing.assert_allclose(flat.std(0),model['scale'],atol=1e-10)
    normalized=(flat-model['mean'])/model['scale']
    covariance=np.cov(normalized,rowvar=False)
    eigen=np.linalg.eigvalsh(covariance)[::-1]
    np.testing.assert_allclose(eigen,model['eigenvalues'],atol=1e-10)
    for r in range(2):
        for o in range(2):
            selected=(behavior.player.to_numpy()[rows]==1-r)&(behavior.reward.to_numpy()[rows]==1-o)
            expected=project(rates[selected].mean(0),model)
            np.testing.assert_allclose(expected,model['trajectories'][r,o,:,:3],atol=1e-10)
    return arrays,columns


def block_bands(scores,labels,rows,draws=DRAWS):
    """Resample ten-original-trial blocks, retaining all time points and conditions."""
    groups,inverse=np.unique(rows//10,return_inverse=True)
    rng=np.random.default_rng(SEED)
    weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=draws)
    result=[]
    for role,reward in CONDITIONS:
        keep=(labels[:,0]==role)&(labels[:,1]==reward)
        sums=np.zeros((len(groups),scores.shape[1],3))
        counts=np.bincount(inverse[keep],minlength=len(groups))
        np.add.at(sums,inverse[keep],scores[keep])
        denominators=weights@counts
        valid=denominators>0
        sample=np.tensordot(weights[valid],sums,axes=1)/denominators[valid,None,None]
        low,high=np.quantile(sample,[.025,.975],axis=0)
        mean=scores[keep].mean(0)
        for time in range(scores.shape[1]):
            for pc in range(3):
                result.append(dict(role=role,reward=reward,left_s=LEFT[time],right_s=LEFT[time]+WIDTH,
                    center_s=LEFT[time]+WIDTH/2,pc=pc+1,mean=mean[time,pc],low=low[time,pc],
                    high=high[time,pc],trials=int(keep.sum()),valid_draws=int(valid.sum())))
    return pd.DataFrame(result)


def prepare(key,draws=DRAWS):
    base=RELEASE/'validation'/key
    model_path=RELEASE/'pca'/key/'good_mua/model.npz'
    inputs=[model_path,base/'features.npz',base/'behavior.csv.gz',base/'units.csv',base/'audit.csv',
            RELEASE/'pca'/key/'good_mua/spectrum.csv']
    checksums={str(p.relative_to(ROOT)):digest(p) for p in inputs}
    behavior=pd.read_csv(base/'behavior.csv.gz')
    units=pd.read_csv(base/'units.csv')
    audit=pd.read_csv(base/'audit.csv',dtype={'nwb_crc32':str}).iloc[0]
    with np.load(model_path) as source:
        model={k:source[k] for k in source.files}
    with np.load(base/'features.npz') as f:
        arrays,columns=verify_covariance(model,f,behavior,units)
    hdf5,=(ROOT/'data/binned_47_corrected').rglob(key+'_binned.h5')
    require(digest(hdf5)==audit.binned_sha256,'Corrected input hash changed')
    rows=model['rows']
    with ZipFile(ROOT/'data/drive/neural_preprocessed_data-001.zip') as archive:
        member=archive.getinfo(audit.nwb_member)
        require(f'{member.CRC:08x}'==audit.nwb_crc32,'NWB member checksum changed')
        with local_nwb(archive,member) as (path,_),open_binned_session(hdf5,path,provider_synchronized=True) as session:
            np.testing.assert_array_equal(session.metadata.units.unit_id,units.unit_id)
            np.testing.assert_array_equal(session.behavior.id,behavior.nwb_trial_id)
            np.testing.assert_array_equal(session.behavior.reward,behavior.reward)
            np.testing.assert_array_equal(session.behavior.player,behavior.source_player)
            anchors=session.metadata.trials.iloc[session._match.hdf5_rows].fdbk_time.to_numpy()[rows]
            np.testing.assert_array_equal(anchors,behavior.feedback_s.to_numpy()[rows])
            absolute_left=anchors[:,None]+LEFT
            absolute_right=absolute_left+WIDTH
            require((session.metadata.expected_coverage(anchors,anchors+.6)==1).all(),'Window coverage unavailable')
            with h5py.File(path,'r') as handle:
                trains=spike_trains(handle,session._match)
            counts=np.stack([np.searchsorted(trains[c],absolute_right)-np.searchsorted(trains[c],absolute_left)
                             for c in columns],axis=-1)
    np.testing.assert_array_equal(counts[:,::10],arrays[1]/10.)
    scores=project(counts*10.,model)
    labels=behavior.iloc[rows][['player','reward']].to_numpy()
    table=block_bands(scores,labels,rows,draws).assign(session=key)
    eigen=model['eigenvalues'];fraction=eigen/eigen.sum()
    spectrum=pd.DataFrame(dict(pc=np.arange(len(eigen))+1,eigenvalue=eigen,variance_pct=100*fraction,
                               cumulative_pct=100*fraction.cumsum()))
    old=pd.read_csv(inputs[-1])
    np.testing.assert_allclose(fraction,old.variance_fraction,atol=1e-12)
    summary=dict(session=key,population='good_mua',neurons=len(columns),trials=len(rows),
        pc1_pct=100*fraction[0],pc2_pct=100*fraction[1],pc3_pct=100*fraction[2],
        pc12_pct=100*fraction[:2].sum(),pc123_pct=100*fraction[:3].sum(),
        participation_ratio=participation_ratio(eigen))
    metadata=dict(**summary,bin_width_s=WIDTH,step_s=.01,response_support_s=[0,.6],
        center_range_s=[.05,.55],seed=SEED,bootstrap_draws=draws,bootstrap_block_original_trials=10,
        interval='pointwise 95% percentile; conditional on fixed released basis and selected cohort',
        normalization='released joint five navigation and six feedback single-trial bins; unit zscore ddof=0; PCA covariance ddof=1',
        selection='January 20 pair prespecified for continuity; full released good+MUA PCA cohort',
        unit_ids=model['units'].tolist(),original_rows=rows.tolist(),trial_ids=behavior.nwb_trial_id.iloc[rows].tolist(),
        feedback_anchors_s=anchors.tolist(),inputs_sha256=checksums,hdf5_sha256=audit.binned_sha256,
        nwb_archive='data/drive/neural_preprocessed_data-001.zip',nwb_member=audit.nwb_member,nwb_crc32=audit.nwb_crc32,
        timing='provider-synchronized HDF5 feedback unchanged; exact source spikes; event-phase grid',
        source_data_unchanged=all(digest(ROOT/p)==checksum for p,checksum in checksums.items()))
    return table,spectrum,summary,metadata


def label(role,reward):
    return ('Actor' if role else 'Observer')+(' + reward' if reward else ' + no reward')


def legend(fig):
    handles=[Line2D([],[],color=COLORS[r],ls='-' if o else '--',lw=2.5,label=label(r,o)) for r,o in CONDITIONS]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False,fontsize=14)


def save(fig,output,stem,metadata):
    for extension in ['png','svg']:
        fig.savefig(output/(stem+'.'+extension),dpi=300,
                    metadata={'Date':None} if extension=='svg' else {})
    plt.close(fig)
    numerical={name:digest(output/name) for name in
        [metadata['session']+'_spectrum.csv',metadata['session']+'_timecourses.csv']}
    metadata=dict(metadata,numerical_csv_sha256=numerical)
    (output/(stem+'.json')).write_text(json.dumps(metadata,indent=2)+'\n')


def figure_a(spectrum,summary,metadata,output):
    fig,axes=plt.subplots(1,2,figsize=(16,9))
    color='#314f65'
    axes[0].plot(spectrum.pc,spectrum.variance_pct,'o-',color=color,lw=2.5)
    axes[1].plot(spectrum.pc,spectrum.cumulative_pct,'o-',color=color,lw=2.5)
    for pc in [2,3]:
        item=spectrum.iloc[pc-1]
        axes[0].scatter(pc,item.variance_pct,s=95,color='#d07938',zorder=4)
        axes[0].annotate(f'PC{pc}  {item.variance_pct:.1f}%',(pc,item.variance_pct),
                        xytext=(30,40) if pc==2 else (10,-65),
                        textcoords='offset points',fontsize=15,
                        ha='left',va='bottom' if pc==2 else 'top',
                        arrowprops=dict(arrowstyle='-',color='.6',lw=.8,shrinkA=5,shrinkB=7))
    for threshold in [80,90]:
        axes[1].axhline(threshold,color='.65',ls='--',lw=1)
        axes[1].text(spectrum.pc.iloc[-1],threshold+1,f'{threshold}%',ha='right',fontsize=13)
    for ax in axes:
        ax.set_xlabel('Number of principal components',fontsize=19)
        ax.set_xlim(.7,spectrum.pc.iloc[-1]+.4)
        ax.set_xticks([1,2,3,*range(5,len(spectrum)+1,5)])
        ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Single-trial variance (%)',fontsize=19)
    axes[1].set_ylabel('Cumulative single-trial variance (%)',fontsize=19)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(0,105)
    fig.suptitle('ACC population variability spans many neural dimensions',fontsize=25,y=.95)
    fig.text(.5,.87,f"{summary['session']}  ·  {summary['neurons']} good + MUA units  ·  {summary['trials']} trials  ·  participation ratio {summary['participation_ratio']:.1f}",ha='center',fontsize=17)
    fig.text(.5,.045,'Released standardized single-trial covariance · condition averaging used only for the time plots',ha='center',fontsize=14,color='.35')
    fig.subplots_adjust(left=.08,right=.97,bottom=.16,top=.78,wspace=.25)
    save(fig,output,'A_variance_'+summary['session'],dict(metadata,figure='A',spectrum_csv=summary['session']+'_spectrum.csv'))


def figure_b(table,summary,metadata,output,pcs=(1,2)):
    fig,axes=plt.subplots(1,len(pcs),figsize=(16,9),squeeze=False)
    for ax,pc in zip(axes.flat,pcs):
        for role,reward in CONDITIONS:
            g=table[(table.role==role)&(table.reward==reward)&(table.pc==pc)]
            t=g.center_s*1000
            ax.plot(t,g['mean'],color=COLORS[role],ls='-' if reward else '--',lw=2.5)
            ax.fill_between(t,g.low,g.high,color=COLORS[role],alpha=.09)
        ax.axvline(0,color='.35',ls=':',lw=1.2)
        ax.axhline(0,color='.8',lw=.8)
        ax.set(xlim=(0,600),xticks=np.arange(0,601,100))
        ax.set_xlabel('Time after feedback (ms)',fontsize=19)
        ax.set_ylabel(f"PC{pc} score  ·  {summary[f'pc{pc}_pct']:.2f}% single-trial variance",fontsize=18)
        ax.grid(axis='y',alpha=.12)
    fig.suptitle('Feedback activity follows condition-dependent time courses',fontsize=25,y=.95)
    counts=table[table.pc.eq(1)].groupby(['role','reward']).trials.first()
    description='  ·  '.join(f"{label(r,o)} n={counts[r,o]}" for r,o in CONDITIONS)
    fig.text(.5,.875,f"{summary['session']}  ·  {summary['neurons']} units  ·  {summary['trials']} trials",ha='center',fontsize=18)
    fig.text(.5,.815,description,ha='center',fontsize=13)
    fig.text(.5,.12,'100 ms responses, sampled every 10 ms · bin centers shown (50–550 ms); full support 0–600 ms',ha='center',fontsize=13)
    fig.text(.5,.085,'Shading = pointwise 95% block-bootstrap intervals, conditional on the fixed PCA basis · no smoothing',ha='center',fontsize=12,color='.35')
    fig.subplots_adjust(left=.09,right=.97,bottom=.24,top=.73,wspace=.25)
    legend(fig)
    name=('B_timecourses_' if pcs==(1,2) else 'S_PC3_')+summary['session']
    save(fig,output,name,dict(metadata,figure='B' if pcs==(1,2) else 'supplementary PC3',components=list(pcs),
                             trajectories_csv=summary['session']+'_timecourses.csv'))


def figure_c(table,summary,metadata,output):
    fig,ax=plt.subplots(figsize=(16,9))
    for role,reward in CONDITIONS:
        selected=table[(table.role==role)&(table.reward==reward)]
        xy=selected.pivot(index='center_s',columns='pc',values='mean')
        ax.plot(xy[1],xy[2],color=COLORS[role],ls='-' if reward else '--',lw=2.3)
        for index,mark in [(0,'o'),(25,'s'),(50,'>')]:
            ax.scatter(xy[1].iloc[index],xy[2].iloc[index],marker=mark,s=100,
                       facecolors=COLORS[role] if index==50 else 'white',edgecolors=COLORS[role],zorder=5)
    ax.set_xlabel(f"PC1 score · {summary['pc1_pct']:.2f}% variance",fontsize=19)
    ax.set_ylabel(f"PC2 score · {summary['pc2_pct']:.2f}% variance",fontsize=19)
    ax.set_aspect('equal',adjustable='box');ax.margins(.18)
    fig.suptitle(f"Feedback population trajectory · {summary['session']}",fontsize=24,y=.95)
    fig.text(.5,.87,f"{summary['neurons']} units · {summary['trials']} trials · PC1 + PC2 capture {summary['pc12_pct']:.2f}% of single-trial variance",ha='center',fontsize=17)
    fig.text(.5,.13,'○ start 50 ms    □ midpoint 300 ms    ▶ end 550 ms · independent PCA coordinates in each recording',ha='center',fontsize=14)
    fig.subplots_adjust(left=.12,right=.95,bottom=.22,top=.78)
    legend(fig)
    save(fig,output,'C_trajectory_'+summary['session'],dict(metadata,figure='C',components=[1,2],markers_ms=[50,300,550]))


def generate(output,draws=DRAWS,tables_only=False):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    protected=[p for folder in [RELEASE/'pca',RELEASE/'presentation/pca'] for p in folder.rglob('*') if p.is_file()]
    before={str(p.relative_to(ROOT)):digest(p) for p in protected}
    summaries=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white'})
    for key in SESSIONS:
        table,spectrum,summary,meta=prepare(key,draws)
        meta['code_sha256']={str(p.relative_to(ROOT)):digest(p) for p in
            [Path(__file__),ROOT/'scripts/24_pca_presentation.py']}
        meta['packages']={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','matplotlib','h5py']}
        table.to_csv(output/(key+'_timecourses.csv'),index=False)
        spectrum.to_csv(output/(key+'_spectrum.csv'),index=False)
        (output/(key+'_metadata.json')).write_text(json.dumps(meta,indent=2)+'\n')
        summaries.append(summary)
        if not tables_only:
            figure_a(spectrum,summary,meta,output)
            figure_b(table,summary,meta,output)
            figure_b(table,summary,meta,output,pcs=(3,))
            figure_c(table,summary,meta,output)
    after={str(p.relative_to(ROOT)):digest(p) for p in protected}
    require(before==after,'A protected PCA artifact changed')
    pd.DataFrame(summaries).to_csv(output/'explained_variance.csv',index=False)
    (output/'prior_artifacts_verified.json').write_text(json.dumps(dict(unchanged=True,sha256=before),indent=2)+'\n')
    write_report(output,summaries,draws)


def write_report(output,summaries,draws):
    lines=['| Recording | Units | Trials | PC1 (%) | PC2 (%) | PC3 (%) | PC1+2 (%) | PC1+2+3 (%) | PR |',
           '|---|---|---|---|---|---|---|---|---|']
    for s in summaries:
        lines.append('| '+' | '.join(str(s[k]) if k in ['session','neurons','trials'] else f'{s[k]:.3f}'
            for k in ['session','neurons','trials','pc1_pct','pc2_pct','pc3_pct','pc12_pct','pc123_pct','participation_ratio'])+' |')
    text="""# PCA presentation figures and reproducibility

## Regeneration

Run from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/24_pca_presentation.py

Outputs are in results/presentation_final/pca/. Each A, B, C and supplementary PC3 figure has an SVG, a 4800 × 2700 PNG at 300 dpi, and a JSON metadata file. Per-recording spectrum and timecourse CSVs contain the numerical figure inputs. No exported image enters the analysis. --output selects a separate directory. --tables-only exercises reconstruction and numerical checks without rendering.

## Explained variance

"""+'\n'.join(lines)+"""

These percentages describe standardized single-trial covariance from the released joint navigation/feedback fit. Across-recording median PC1 values of about 6.5% and 14.5% are different summaries. Each displayed recording has one fixed PCA basis. Covariance eigenvalues, mean and SD are independently reconstructed from released features and compared with the saved model and spectrum. Every released condition-mean trajectory is checked against the same transform. There is no PCA refit or change of normalization, sign, population or cohort.

Figure A shows each recording's full eigenvalue spectrum and cumulative variance. PC2 and PC3 contributions are annotated. The supported message is that ACC population variability spans many dimensions. Participation ratio describes standardized single-trial covariance including counting noise. It differs from dimensionality of four condition-averaged trajectories.

## Feedback time courses

Figure B shows PC1 and PC2 in large panels on a 16:9 canvas. Red denotes actor, blue observer, solid reward and dashed no reward. Each panel reports its explained single-trial variance. The supplementary PC3 figure uses the same data and basis. Each animal retains the released 452-trial joint PCA cohort and its own independently fitted neural space.

The earlier figure uses six disjoint 100 ms responses, with centers from 50 to 550 ms. The new projection grid uses 100 ms width and 10 ms step, with 51 centers from 50 through 550 ms and total response support [0,600) ms. Counts are reconstructed directly from identified NWB spikes because the HDF5 grid is navigation-aligned and feedback has a different phase per trial. Every tenth new response reproduces the released disjoint feedback count exactly. The original five-navigation/six-feedback-bin training fit is applied unchanged to all 51 positions. Overlapping windows are dependent. They are neither summed nor smoothed. No display downsampling is used.

Shading gives pointwise 95% percentile intervals from """+str(draws)+""" resamples of ten-original-trial blocks with seed 2026. A draw retains whole trials and all times and PCs. Resampling occurs over the complete cohort before condition means are computed. Intervals condition on the selected population, cohort and fixed PCA basis. They omit uncertainty in fitting PCA and do not establish significant condition separation or correct for scanning time. Neural exclusions retain their original behavioral row positions.

The supported message is that feedback-aligned condition means exhibit condition-dependent temporal profiles. Read the actual magnitudes and intervals rather than inferring separation from the descriptive title.

Figure C optionally displays these same means in PC1–PC2 space. Circle, square and arrowhead mark 50, 300 and 550 ms. Axis labels state the exact variance percentages. Equal coordinate scale preserves within-recording geometry. Axis limits are independent across recordings. The first two PCs capture only the fraction stated on each figure.

## Exact dependencies

For each sub-Lalo_ses-20230120 and sub-Offenbach_ses-20230120, supply these repository-relative paths.

- results/full_dataset_corrected/pca/<recording>/good_mua/model.npz and spectrum.csv.
- results/full_dataset_corrected/validation/<recording>/features.npz, behavior.csv.gz, units.csv and audit.csv.
- The uniquely named <recording>_binned.h5 under data/binned_47_corrected/.
- The behavioral NWB member declared in audit.csv within data/drive/neural_preprocessed_data-001.zip.

Model fields are rows, units, eigenvalues, mean, scale, center, components and trajectories. Features supply navigation and feedback counts keyed by original row. Behavioral tables supply original ID, recorded role, source player, reward and feedback time. The NWB supplies source unit spike_times and spike_times_index. The archive reader extracts one member to temporary scratch and cleans up afterward. A manually extracted NWB is unnecessary.

HDF5 SHA-256 and source NWB member CRC are verified against the corrected audit. Label correspondence, event times, original IDs, unit IDs and known recording coverage are rechecked. Feedback is used unchanged under the provider synchronization statement. Independent acquisition TTL evidence remains unavailable. Use the existing .venv or requirements.txt, with pytest for tests. Existing NumPy, pandas, SciPy, matplotlib, h5py and scikit-learn dependencies suffice. Metadata records package versions, input/code hashes, unit/trial IDs, absolute feedback anchors, timing and seeds.

## Earlier figure audit

The exact generator of results/full_dataset_corrected/pca/january20_trajectories.png is corrected_figures.trajectories(), called by corrected_report.publish() through scripts/20_corrected_population.py report. It reads the saved trajectories array and slices five navigation and six feedback positions. It does not display explained variance on its axes.

The images under results/full_dataset_corrected/presentation/pca/ are generated by presentation_figures.pca_figures(), called by scripts/22_presentation.py plot. It reads released per-recording spectra and summaries. Its subspace panel also requires pca/subspace_comparisons.csv, reproducibly calculated by presentation_analysis.pca_subspaces() from released model, feature, unit and behavioral files.

Both entry-point scripts and their plotting modules are tracked. The original plotting functions were independently executed with temporary save destinations, regenerating january20_trajectories, spectra, dimensionality and subspaces without touching the originals. legacy_reproduction.json records that audit. Their documented broad report commands additionally invoke non-PCA workflows, potentially requiring legacy results and temporal caches. To regenerate only the old PCA images, use these repository-root commands.

    PYTHONPATH=src .venv/bin/python -c 'from project_neuro.corrected_figures import trajectories; trajectories()'
    PYTHONPATH=src .venv/bin/python -c 'from project_neuro.presentation_analysis import pca_subspaces; from project_neuro.presentation_figures import pca_figures; pca_subspaces(); pca_figures()'

Those commands write to the old paths. This generator instead checks the existing PCA artifacts byte for byte and preserves them. prior_artifacts_verified.json records the comparison. Actual exported PNG pixels and manual PowerPoint edits cannot be certified without regenerating into those original paths. No PowerPoint file was supplied. Styling follows the requested white background, large typography, red/blue roles and solid/dashed outcomes.

Paths resolve from module locations, with explicit prespecified recording IDs. Raw input files are git-ignored external prerequisites. New script 24 and pca_presentation.py must be versioned with the repository for sharing; no commit or push was made. The generator depends on validated numerical inputs rather than stale plotting caches.

## Verification

Run the new tests and relevant existing regression tests.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_pca_presentation.py tests/test_corrected_population.py tests/test_presentation_analysis.py tests/test_temporal_tdr.py

The new tests check explained variance, unchanged fixed-basis trajectories, original IDs/labels, exact time-grid/count correspondence, figure metadata, deterministic resampling and fresh-directory reconstruction. tests.txt records the executed combined test result. new_tests.txt records the standalone redesign tests. In this checkout the combined run has two missing-legacy-artifact failures, one for each January 20 archived extraction in results/full_dataset_event_validation/. The new workflow reconstructs directly from the corrected release and raw spikes, so these legacy archives are not dependencies of script 24. Their assertions were preserved. No manual export editing is required.
"""
    (output/'REPORT.md').write_text(text)
