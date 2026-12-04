"""Figures and scientific report derived from cached experimental estimates."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
import numpy as np
import pandas as pd

from .presentation_analysis import OUT,RELEASE,ROOT,windows
from .temporal_inputs import OUT as TEMPORAL
from .dpca_validation import block_bootstrap_indices
from .tdr import vector_angle

ANIMAL={'Lalo':'#784623','Offenbach':'#6654a2'}
AXISC=['#bc333b','#286ab1','#198254']


def save(fig,folder,name):
    for ext in ['png','svg','pdf']:
        fig.savefig(OUT/folder/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def combine(name):
    files=[p for p in (OUT/'tdr_temporal').glob('*/'+name+'.csv') if p.stat().st_size>2]
    t=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    t.to_csv(OUT/'tdr_temporal'/f'{name}.csv',index=False)
    return t


def fixed_basis(axes):
    x=axes.transpose(1,0,2).reshape(axes.shape[1],-1)
    basis=np.linalg.svd(x,full_matrices=False)[0][:,:3]
    projected=np.einsum('uk,wua->wka',basis,axes)
    return basis,projected,float((projected**2).sum()/(axes**2).sum())


def pca_figures():
    frames=[];dims=[]
    for p in (RELEASE/'pca').glob('*/good_mua/summary.csv'):
        item=pd.read_csv(p).iloc[0]; s=pd.read_csv(p.parent/'spectrum.csv')
        frames.append(s.assign(session=item.session,subject=item.subject))
        dims.append(dict(session=item.session,subject=item.subject,units=item.n_units,participation_ratio=item.participation_ratio,
                         normalized_pr=item.participation_ratio/item.n_units,k80=np.searchsorted(s.cumulative,.8)+1,k90=np.searchsorted(s.cumulative,.9)+1))
    spectra=pd.concat(frames);d=pd.DataFrame(dims)
    d.to_csv(OUT/'pca/dimensionality.csv',index=False)
    agg=spectra.groupby(['subject','pc']).agg(n=('session','size'),fraction=('variance_fraction','median'),
        low=('variance_fraction',lambda v:v.quantile(.25)),high=('variance_fraction',lambda v:v.quantile(.75)),
        cumulative=('cumulative','median'),c_low=('cumulative',lambda v:v.quantile(.25)),c_high=('cumulative',lambda v:v.quantile(.75))).reset_index()
    agg.to_csv(OUT/'pca/spectra_summary.csv',index=False)
    fig,axes=plt.subplots(3,2,figsize=(11,9),sharex='col',layout='constrained')
    for k,(sub,g) in enumerate(agg.groupby('subject')):
        col=ANIMAL[sub]
        axes[0,k].plot(g.pc,g.fraction,color=col);axes[0,k].fill_between(g.pc,g.low,g.high,color=col,alpha=.2)
        axes[1,k].plot(g.pc,g.cumulative,color=col);axes[1,k].fill_between(g.pc,g.c_low,g.c_high,color=col,alpha=.2)
        for v in [.8,.9]:axes[1,k].axhline(v,color='.6',ls='--',lw=.8)
        axes[2,k].step(g.pc,g.n,color=col)
        axes[0,k].set(title=sub,ylabel='Normalized eigenvalue')
        axes[1,k].set_ylabel('Cumulative variance fraction')
        axes[2,k].set(xlabel='Component index',ylabel='Contributing recordings')
    fig.suptitle('PCA spectra · single-trial population activity\nMedians and session quartiles at each supported component index')
    save(fig,'pca','spectra')
    fig,axes=plt.subplots(1,4,figsize=(13,4.4),layout='constrained')
    for ax,field,title in zip(axes,['participation_ratio','normalized_pr','k80','k90'],['Participation ratio','PR / unit count','Components for 80%','Components for 90%']):
        for k,(sub,g) in enumerate(d.groupby('subject')):
            ax.scatter(k+np.linspace(-.13,.13,len(g)),g[field],color=ANIMAL[sub],s=21,alpha=.7)
            ax.hlines(g[field].median(),k-.25,k+.25,color='black')
        ax.set(xticks=[0,1],xticklabels=[f'{sub} (n={len(d[d.subject==sub])})' for sub in ['Lalo','Offenbach']],title=title)
    save(fig,'pca','dimensionality')
    sub=pd.read_csv(OUT/'pca/subspace_comparisons.csv').query("population=='good_mua'")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,(comparison,g) in zip(axes,sub.groupby('comparison')):
        for k,(animal,t) in enumerate(g.groupby('subject')):
            ax.scatter(np.full(len(t),k)+np.linspace(-.12,.12,len(t)),t.mean_principal_angle_deg,color=ANIMAL[animal],s=25)
        ax.set(title='Navigation / feedback' if comparison=='epoch' else 'Actor / observer',ylabel='Mean principal angle of top 3 PCs (°)',xticks=[0,1],xticklabels=[f'{sub} (n={len(g[g.subject==sub])})' for sub in ['Lalo','Offenbach']],ylim=(0,90))
    save(fig,'pca','subspaces')
    return d


def dpca_figures():
    summary=pd.read_csv(RELEASE/'dpca/session_results.csv').query("population=='good_mua'")
    marginal=['time','role','outcome','role_outcome','role_time','outcome_time','role_outcome_time']
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    for ax,(sub,g) in zip(axes,summary.groupby('subject')):
        for i,name in enumerate(marginal):
            ax.scatter(np.full(len(g),i)+np.linspace(-.1,.1,len(g)),100*g[name],color=ANIMAL[sub],s=22)
            ax.hlines(100*g[name].mean(),i-.25,i+.25,color='black')
        ax.set(title=f'{sub} · n={len(g)}',ylabel='Marginalization variance (%)',xticks=range(7),xticklabels=[s.replace('_',' × ') for s in marginal])
        ax.tick_params(axis='x',rotation=65)
    for i,(sub,g) in enumerate(summary.groupby('subject')):
        axes[2].scatter(np.full(len(g),i)+np.linspace(-.1,.1,len(g)),g.template_r2,color=ANIMAL[sub])
        axes[2].hlines(g.template_r2.median(),i-.25,i+.25,color='black')
    axes[2].axhline(0,color='.5',ls='--');axes[2].set(title='Held-out template performance',ylabel='Template R²',xticks=[0,1],xticklabels=['Lalo','Offenbach'])
    save(fig,'dpca','variance_and_validation')
    summary.to_csv(OUT/'dpca/session_results.csv',index=False)
    # Representative components are drawn from the released tensor and decoder.
    p=RELEASE/'dpca/sub-Lalo_ses-20230120/good_mua'
    with np.load(p/'model.npz') as m:
        fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
        for ax,name in zip(axes,['role','outcome','outcome_time']):
            for role in range(2):
                for reward in range(2):
                    ax.plot(np.arange(50,600,100),m[name][0,role,reward],color=AXISC[role],ls='--' if reward else '-')
            ax.set(title=name.replace('_',' × '),xlabel='Feedback time (ms)',ylabel='First dPC score')
        fig.suptitle('Lalo 20230120 · released dPCA · red actor, blue observer')
        save(fig,'dpca','representative_components')


def temporal_figures(a,r):
    primary=a.query("population=='good_mua'")
    rows=[]
    for (epoch,sub,t),g in primary.groupby(['epoch','subject','left_s']):
        rec=dict(epoch=epoch,subject=sub,left_s=t,right_s=g.right_s.iloc[0],recordings=g.session.nunique())
        for name in ['actor_observer','actor_se','observer_se','delta']:
            rec[name]=g[name].median();rec[name+'_q25']=g[name].quantile(.25);rec[name+'_q75']=g[name].quantile(.75)
        rows.append(rec)
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/'tdr_temporal/animal_summary.csv',index=False)
    epochs=summary.epoch.unique()
    for epoch in epochs:
        fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained',sharex='col')
        for k,sub in enumerate(['Lalo','Offenbach']):
            g=summary[(summary.epoch==epoch)&(summary.subject==sub)]
            if not len(g):
                for ax in axes[:,k]:
                    ax.text(.5,.5,f'{sub} · no eligible recordings',ha='center',va='center',transform=ax.transAxes)
                    ax.set_axis_off()
                continue
            time=(g.left_s+g.right_s)/2
            for j,name in enumerate(['actor_observer','actor_se','observer_se']):
                axes[0,k].plot(time,g[name],color=AXISC[j],label=['Actor / observer','Actor / SE','Observer / SE'][j])
                axes[0,k].fill_between(time,g[name+'_q25'],g[name+'_q75'],color=AXISC[j],alpha=.10)
            axes[0,k].axhline(90,color='.6',ls='--')
            axes[0,k].set(title=sub,ylabel='Angle (°)',ylim=(0,180));axes[0,k].legend(fontsize=8)
            axes[1,k].plot(time,g.delta,color=ANIMAL[sub]);axes[1,k].fill_between(time,g.delta_q25,g.delta_q75,color=ANIMAL[sub],alpha=.18)
            axes[1,k].axhline(0,color='.5',ls=':');axes[1,k].set(ylabel='Δ angle (°)',xlabel=f'Window center relative to {epoch} (s)')
            for ax in axes[:,k]:ax.axvline(0,color='black',lw=.7)
            ax2=axes[1,k].twinx();ax2.plot(time,g.recordings,color='.65',ls=':',lw=1);ax2.set_ylabel('Recordings',color='.5')
        fig.suptitle(f'{epoch} · descriptive dense fits · session medians and quartiles; held-out support unverified at added times')
        save(fig,'tdr_temporal',epoch+'_angles')
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        for key,g in primary[(primary.epoch=='feedback')&(primary.subject==sub)].groupby('session'):
            ax.plot((g.left_s+g.right_s)/2,g.delta,color=ANIMAL[sub],alpha=.3,lw=.8)
        ax.axhline(0,color='.5',ls=':');ax.set(title=sub,xlabel='Feedback window center (s)',ylabel='Δ angle (°)')
    save(fig,'supplementary','individual_delta')
    rel=r.query("population=='good_mua' and epoch=='feedback'")
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for k,sub in enumerate(['Lalo','Offenbach']):
        for j,axis in enumerate(['actor_outcome','observer_outcome','switch_evidence']):
            g=rel[(rel.subject==sub)&(rel.axis==axis)].groupby('window').agg(cos=('reference_cosine','median'),reliable=('split_half_cosine','median'))
            time=.3+g.index*.1
            axes[0,k].plot(time,np.degrees(np.arccos(g.cos.clip(-1,1))),color=AXISC[j],label=axis.replace('_',' '))
            axes[1,k].plot(time,g.reliable,color=AXISC[j])
        axes[0,k].set(title=sub,ylabel='Angle to initial direction (°)');axes[0,k].legend(fontsize=8)
        axes[1,k].set(xlabel='Feedback window center (s)',ylabel='Chronological split-half cosine',ylim=(-1,1));axes[1,k].axhline(0,color='.5',ls=':')
    save(fig,'tdr_temporal','direction_stability')
    return summary


def geometry_figures(a):
    selected=[]
    for sub in ['Lalo','Offenbach']:
        g=a.query("population=='good_mua' and epoch=='feedback' and subject==@sub")
        sizes=g.groupby('session').size()
        complete=sizes[sizes==sizes.max()].index
        med=g[g.session.isin(complete)].groupby('session').delta.mean()
        key=(med-med.median()).abs().idxmin()
        selected.append(key)
        p=OUT/'tdr_temporal'/key
        with np.load(p/'feedback_good_mua.npz') as m:
            valid=np.isfinite(m['axes']).all((1,2))
            b,project,energy=fixed_basis(m['axes'][valid])
            np.savez_compressed(OUT/'tdr_temporal'/f'{key}_display.npz',basis=b,projected=project,energy=energy)
            left=m['left'][valid];right=m['right'][valid];axes=m['axes'][valid]
            labels=[f'Feedback [{lo:.1f}, {hi:.1f}) s' for lo,hi in zip(left,right)]
            picks=[0,len(left)-1]
            for epoch in ['prefeedback','nextchoice']:
                source=p/f'{epoch}_good_mua.npz'
                if source.exists():
                    with np.load(source) as other:
                        valid_indices=np.flatnonzero(np.isfinite(other['axes']).all((1,2)))
                        for j in valid_indices:
                            # Re-express directions in the feedback metric before a common display SVD.
                            v=other['axes'][j]*other['scale'][:,None]/m['scale'][:,None]
                            v/=np.linalg.norm(v,axis=0)
                            if j==(valid_indices[-1] if epoch=='prefeedback' else valid_indices[0]):picks.append(len(axes))
                            axes=np.concatenate([axes,v[None]])
                            left=np.r_[left,other['left'][j]];right=np.r_[right,other['right'][j]]
                            labels.append(f'{epoch} [{left[-1]:.1f}, {right[-1]:.1f}) s')
            b,project,energy=fixed_basis(axes)
            np.savez_compressed(OUT/'tdr_temporal'/f'{key}_display.npz',basis=b,projected=project,energy=energy,labels=labels)
            chosen=([picks[2]]+picks[:2]+picks[3:4]) if len(picks)>2 else picks
            fig=plt.figure(figsize=(5*len(chosen),5.5))
            def draw(ax,j):
                ax.clear()
                for k in range(3):
                    v=project[j,:,k];ax.quiver(0,0,0,*v,color=AXISC[k],arrow_length_ratio=.12)
                vals=[vector_angle(axes[j,:,i],axes[j,:,k]) for i,k in [(0,1),(0,2),(1,2)]]
                ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),title=f'{labels[j]}\nAO {vals[0]:.0f}° · AS {vals[1]:.0f}° · OS {vals[2]:.0f}°\nΔ {vals[2]-vals[1]:+.0f}°')
                ax.title.set_fontsize(10)
                ax.view_init(22,35);ax.set_box_aspect((1,1,1));ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
            for i,j in enumerate(chosen):draw(fig.add_subplot(1,len(chosen),i+1,projection='3d'),j)
            fig.suptitle(f'{key} · SVD projection retains {energy:.1%} of vector energy\nArrow angles are approximate · numerical angles use the full neural space')
            fig.subplots_adjust(top=.68,bottom=.04,wspace=.10)
            save(fig,'tdr_temporal',key+'_geometry')
            fig=plt.figure(figsize=(6,6));ax=fig.add_subplot(projection='3d')
            def update(j):
                draw(ax,j);fig.suptitle(f'{sub} · {key[-8:]}\nRed actor · blue observer · green SE')
            sequence=sorted(range(len(labels)),key=lambda j: (0 if labels[j].startswith('prefeedback') else 2 if labels[j].startswith('nextchoice') else 1,j))
            anim=FuncAnimation(fig,update,frames=sequence,interval=180)
            anim.save(OUT/'tdr_temporal'/f'{key}.gif',writer=PillowWriter(fps=5))
            if FFMpegWriter.isAvailable():anim.save(OUT/'tdr_temporal'/f'{key}.mp4',writer=FFMpegWriter(fps=5))
            plt.close(fig)
    return selected


def evidence_analysis():
    records=[];trajectories=[];strata=[];failures=[]
    for path in (OUT/'tdr_temporal').glob('*/evidence.csv.gz'):
        if path.stat().st_size<100:continue
        try:t=pd.read_csv(path)
        except pd.errors.EmptyDataError:continue
        t=t[t.population=='good_mua']
        if not len(t):continue
        bins=pd.qcut(t.drop_duplicates('original_row').set_index('original_row').tokens,3,labels=False,duplicates='drop')
        t['token_tertile']=t.original_row.map(bins)
        for field in ['history','token_tertile']:
            groups=t.groupby([field,'time_s']).score.mean().reset_index()
            strata.append(groups.rename(columns={field:'level'}).assign(stratum=field,session=path.parent.name,subject=t.subject.iloc[0]))
        for (role,reward,history),g in t.groupby(['player','reward','history']):
            mean=g.groupby('time_s').score.agg(['mean','count','std']).reset_index()
            trajectories.append(mean.assign(session=path.parent.name,subject=t.subject.iloc[0],player=role,reward=reward,history=history))
        # One slope per held-out trial. Trial vectors remain intact in block resampling.
        trial=[]
        for row,g in t.groupby('original_row'):
            if g.time_s.nunique()<2:continue
            v=g.iloc[0].to_dict();v['slope']=np.polyfit(g.time_s,g.score,1)[0];trial.append(v)
        q=pd.DataFrame(trial)
        if len(q)<30:continue
        x=np.c_[q.player,q.reward,q.history.eq('2NR'),q.tokens,q.choice,q.duration,np.ones(len(q))]
        if np.linalg.matrix_rank(x)<x.shape[1]:
            failures.append(dict(session=path.parent.name,reason='Accumulation confound design rank deficient'));continue
        beta=np.linalg.lstsq(x,q.slope,rcond=None)[0]
        draws=[];rng=np.random.default_rng(2026)
        for _ in range(200):
            ix=block_bootstrap_indices(q.original_row.to_numpy(),rng)
            if np.linalg.matrix_rank(x[ix])==x.shape[1]:draws.append(np.linalg.lstsq(x[ix],q.slope.to_numpy()[ix],rcond=None)[0][0])
        lo,hi=np.quantile(draws,[.025,.975]) if draws else [np.nan,np.nan]
        records.append(dict(session=path.parent.name,subject=q.subject.iloc[0],n_trials=len(q),folds=q.fold.nunique(),actor_minus_observer_slope=beta[0],
                            low=lo,high=hi,valid_draws=len(draws),actor_raw_slope=q[q.player==1].slope.mean(),observer_raw_slope=q[q.player==0].slope.mean()))
    strat=pd.concat(strata,ignore_index=True)
    strat.to_csv(OUT/'evidence_accumulation/history_token_trajectories.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for i,field in enumerate(['history','token_tertile']):
        for j,sub in enumerate(['Lalo','Offenbach']):
            ax=axes[i,j]
            for level,g in strat[(strat.stratum==field)&(strat.subject==sub)].groupby('level'):
                mean=g.groupby('time_s').score.median()
                ax.plot(mean.index,mean,label=str(level))
            ax.set(title=f'{sub} · {field} · n={strat[strat.subject==sub].session.nunique()}',xlabel='Feedback window center (s)',ylabel='Median fixed SE projection')
            ax.legend(fontsize=8)
    save(fig,'evidence_accumulation','history_and_tokens')
    result=pd.DataFrame(records);result.to_csv(OUT/'evidence_accumulation/slope_comparison.csv',index=False)
    pd.DataFrame(failures).to_csv(OUT/'evidence_accumulation/exclusions.csv',index=False)
    tr=pd.concat(trajectories,ignore_index=True);tr.to_csv(OUT/'evidence_accumulation/trajectories.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,(sub,g) in zip(axes,result.groupby('subject')):
        y=np.arange(len(g));ax.hlines(y,g.low,g.high,color='.6');ax.scatter(g.actor_minus_observer_slope,y,color=ANIMAL[sub])
        ax.axvline(0,color='.5',ls=':');ax.set(yticks=y,yticklabels=g.session.str[-8:],title=f'{sub} (n={len(g)})',xlabel='Actor minus observer SE trajectory slope (standardized counts / s)')
    save(fig,'evidence_accumulation','accumulation_slopes')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,sub in zip(axes,['Lalo','Offenbach']):
        for role in [1,0]:
            for rew in [1,0]:
                g=tr[(tr.subject==sub)&(tr.player==role)&(tr.reward==rew)].groupby(['session','time_s'])['mean'].mean().groupby('time_s')
                m=g.median();lo=g.quantile(.25);hi=g.quantile(.75)
                ax.plot(m.index,m,color=AXISC[1-role],ls='-' if rew else '--')
                ax.fill_between(m.index,lo,hi,color=AXISC[1-role],alpha=.09)
        ax.set(title=f'{sub} (n={tr[tr.subject==sub].session.nunique()} recordings)',xlabel='Feedback window center (s)',ylabel='Held-out fixed SE projection')
    fig.suptitle('Red actor · blue observer · solid reward · dashed omission\nSession medians and quartiles; history groups weighted equally')
    save(fig,'evidence_accumulation','heldout_trajectories')
    return result


def report(d,summary,evidence,selected,e,r,rep):
    def table(df):return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'---|'*len(df.columns)]+['| '+' | '.join(f'{v:.3f}' if isinstance(v,float) else str(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])
    median=d.groupby('subject')[['participation_ratio','normalized_pr','k80','k90']].median().reset_index()
    eligibility=e.query("population=='good_mua'").groupby(['epoch','subject']).agg(fitted_windows=('eligible','sum'),recordings=('session','nunique')).reset_index()
    fitted=pd.read_csv(OUT/'tdr_temporal/angles.csv').query("population=='good_mua'").groupby(['epoch','subject']).session.nunique().rename('with_any_fit').reset_index()
    eligibility=eligibility.merge(fitted,how='left')
    dp=pd.read_csv(OUT/'dpca/session_results.csv').groupby('subject')[['template_r2','balanced_r2']].median().reset_index()
    ev=evidence.groupby('subject').agg(recordings=('session','size'),median_role_slope=('actor_minus_observer_slope','median'),
        nominal_positive_intervals=('low',lambda v:(v>0).sum()),nominal_negative_intervals=('high',lambda v:(v<0).sum())).reset_index()
    fb=summary.query("epoch=='feedback'")
    endpoints=fb.groupby('subject').agg(initial_delta=('delta','first'),late_delta=('delta','last')).reset_index()
    static=pd.read_csv(RELEASE/'tdr/session_results.csv').query("population=='good_mua'").groupby('subject').delta_degrees.median()
    nmatch=int(rep.matched.sum())
    summary.to_csv(OUT/'tdr_temporal/animal_summary.csv',index=False)
    text=f"""# ACC population analysis presentation

## Scientific scope and data

PCA describes dominant covariance and dimensionality. dPCA partitions condition-mean variance. Static and time-resolved TDR compare oriented outcome and retrospective switch-distance coefficients. Held-out fixed-SE projections assess temporal modulation after feedback. All numerical results use the corrected release, with recording populations kept separate. There are two animals.

The corrected HDF5 files, raw NWB spike archive and released features are present. The pre-existing 300 ms-step temporal analysis supplies exact choice-contact fingerprint ledgers. Several superseded result folders and raw pilot NWBs were already deleted from the working tree at the start of this task. Legacy artifact tests depending on those folders therefore cannot complete. New outputs reside only in this presentation directory.

{table(eligibility)}

The recording inventory column includes excluded candidates. The last column counts recordings with at least one valid window. Offenbach December 23 remains excluded for unknown recording bounds. Full per-window reasons, trial counts, unit counts and regression design checks accompany the models.

## PCA structure

{table(median)}

The eigenvalues come from the released joint navigation/feedback PCA of single-trial 100 ms observations. They contain trial variability and counting noise, so participation ratio describes this standardized covariance and does not estimate noise-free intrinsic dimensionality. It is distinct from dimensionality of four condition means. The spectrum panel uses only recordings supporting each component index. Its median curves and 25–75% bands change contributors at higher indices. Every index's sample size is published in pca/spectra_summary.csv. No padding or truncation entered the summaries.

Epoch subspace comparisons use the same units and released scaling, with five randomly selected feedback bins to match five navigation bins. Role comparisons match trial counts separately within each reward level with seed 2026. Each covariance is centered within its group. Top-three principal angles and reciprocal captured variance are descriptive within recording. They are in-sample and include finite-sample effects. No covariance matrix is compared across different recording populations.

## dPCA decomposition

{table(dp)}

The variance panels show equal-cell factorial marginalization variance from the existing corrected fits. Black bars are arithmetic means across recordings, whose seven shares sum to 100%. The decoder component trajectories illustrate fitted demixed axes and have their own score units. Held-out template R² evaluates training templates on unseen trials under nested regularization. These quantities have distinct definitions. Only the nine primary recordings passing the original nested QC enter the figure, so selection and sparse units limit generalization.

## Static geometry and temporal analysis

The primary static median Δ is {static['Lalo']:.2f}° in Lalo and {static['Offenbach']:.2f}° in Offenbach. Δ is observer–SE minus actor–SE, with positive values indicating the actor-outcome direction is closer to SE. The switch regressor is negative capped distance to the next recorded-animal switch relative to preceding actor choice. It is a retrospective future-choice label. It has a different definition from captured tokens or past outcome history.

The new default windows are 600 ms long, advanced by 100 ms. Direct source spikes are counted with half-open physical endpoints. The existing 300 ms schedule is an exact subset of the new schedule and is saved as sensitivity_300ms.csv. Each epoch uses common trials and units, and one 0–600 ms feedback scale on those trials at every time. Because the epoch-specific trial intersections differ, scaling can differ between disconnected epochs. The geometry displays re-express their axes in the representative recording's common feedback metric. All per-epoch values retain their native documented metric in the numerical tables.

Prefeedback windows span the final 3 s before feedback, requiring every response on the common trial set to fall after navigation onset. This selects longer navigation trials. Its current reward and future-distance labels are retrospective. Next-choice windows range from [-1.2,-.6) to [-.9,-.3), anchored on the following trial's independently fingerprinted contact. Labels refer to the completed preceding trial. Guarded contact windows and reaction-time gates preserve the pre-choice interpretation, select slow choices and can leave sparse cells. Curves for the three epochs are plotted separately. Token-level capture timestamps were unavailable.

At matched first-window trial and unit identities, {nmatch} session/population fits reproduce the corrected static axes to numerical precision. The remaining decisions appear explicitly in replication.csv and eligibility.csv.

{table(endpoints)}

These endpoint rows are medians of available recording estimates at each time, whose contributors can change when an intermediate window fails QC. The individual curves and per-time sample counts expose that variation. The previous fixed-complete-cohort 300 ms-step analysis remains available under results/tdr_time_resolved. Overlapping windows share spikes and cannot serve as independent observations.

Two hundred episode-cluster bootstrap resamples preserve all units, windows and attached history labels. Failure codes and valid-draw counts are archived. Instantaneous axes are fitted independently per window with the legacy OLS outcome and SE definitions, acting-choice nuisance term and positive-diagonal QR separately per regression. All three target axes retain their mutual angles. Regression vector norms, condition numbers, ranks and chronological split-half agreement are reported separately. Reliability uses the first versus second chronological half, with SE labels rebuilt within each half and endpoints censored at the boundary. Axes are compared in the common session metric. Sparse cells may make reliability unavailable. Unsupported late coefficients can generate noisy apparent rotations. No temporal significance tests or animal-population p-values are claimed.

## Fixed-subspace evidence analysis

{table(ev)}

The initial SE direction is fitted only on purged training trial blocks. Held-out feedback responses are projected in that training metric at every time. Test outcome-history chains must stay within their held-out phase. The plots compare actor/observer and rewarded/omission conditions, with machine-readable 1R, 1NR and 2NR groups and token-count tertiles in history_and_tokens. History strata receive equal weight in the display.

For each held-out trial, a linear slope is fitted across window-center times spanning 0.3–2.7 s. Across those trial slopes, the regression contains recorded role, current reward, a 2NR indicator, captured-token count, acting choice, duration and intercept. Reward plus 2NR spans the three retained history categories without redundant dummies. The role coefficient compares actor minus observer temporal slope, conditional on these variables. It describes post-feedback time evolution and may reflect decay or sensory/motor activity. Tokens and duration can be downstream of task outcomes. It cannot by itself establish within-navigation token accumulation, causal integration, across-trial belief updating, or a line attractor.

The 200 ten-original-trial-block resamples give within-session intervals conditional on the out-of-fold projections. They do not refit the neural axis. Each whole trial's time course stays together. Session variability and two-animal biological replication are separate limitations. Nominal interval counts are descriptive, with no multiple-comparison claim.

## Recommended presentation order

| File stem (SVG, PDF and 300 dpi PNG) | Scientific question and suggested slide title | Method and observed interpretation | Main limitation |
|---|---|---|---|
| pca/spectra | How distributed is ACC activity? | Released eigenvalues, cumulative variance, median and quartile curves with contributor counts | Higher PCs have fewer sessions |
| pca/dimensionality | Dimensionality depends on recorded population size | PR, PR/N and 80/90% component counts | Includes single-trial counting noise |
| pca/subspaces | Do epochs and roles share dominant directions? | Matched-unit top-three principal angles | Descriptive in-sample covariances |
| dpca/variance_and_validation | Time, role and outcome contribute distinct variance | Factorial variance shares and nested held-out template R² | Nine primary recordings |
| dpca/representative_components | Condition structure in demixed components | Released Lalo January 20 condition trajectories | Illustrative recording |
| tdr_static/angles | Outcome and switch-distance directions overlap | Released three angles and Δ by animal | Angular association |
| tdr_temporal/feedback_angles | Geometry changes across the post-outcome interval | 100 ms-step fits, medians and quartiles | Weak late directions and shared spikes |
| tdr_temporal/prefeedback_angles | Retrospective geometry before feedback | Navigation-supported prefeedback counts | Outcome unavailable at that time |
| tdr_temporal/nextchoice_angles | Previous-trial geometry before the next contact | Independently verified contact and preceding-trial labels | Slow-choice cohort and sparse cells |
| tdr_temporal/direction_stability | Separate direction change from reliability | Reference angles and chronological split-half cosines | Some folds lack identifiable axes |
| tdr_temporal/*_geometry | A common view of changing encoding directions | Fixed SVD basis across available epochs, original-space angle labels | Three dimensions lose vector energy |
| evidence_accumulation/heldout_trajectories | Held-out activity along initial SE | Training-only axes, session quartiles and history strata | Descriptive temporal modulation |
| evidence_accumulation/accumulation_slopes | Is actor temporal modulation steeper? | Within-recording controlled slope contrast and conditional block intervals | Does not isolate evidence accumulation |

Representative geometry recordings are {', '.join(selected)}. Within each animal, selection first maximizes complete feedback temporal coverage and then minimizes distance to the median mean Δ among those candidates. Their basis-energy fractions are stored in *_display.npz. Animations use observed windows with fixed camera and limits. Transitions between disconnected event epochs are explicit frame cuts. GIF and MP4 exports accompany snapshots.

## Main limitations and verification status

The new instantaneous curves describe retrospective encoding. Prefeedback reward labels can expose correlates of an upcoming outcome without establishing a reward representation available to the animal. Next-choice estimates describe previous-trial variables in three Offenbach recordings, with no eligible Lalo model under the same gates. The next-choice endpoint therefore remains inconclusive for a general claim of preferential actor alignment. Token-locked changes are blocked by absent validated capture timestamps. Late-axis instability and low split-half agreement limit claims of representational reorganization.

The held-out role-slope coefficients have medians of {ev.set_index('subject').loc['Lalo','median_role_slope']:+.3f} standardized counts/s in Lalo and {ev.set_index('subject').loc['Offenbach','median_role_slope']:+.3f} in Offenbach, conditional on the specified confounds. These are observed post-feedback trajectory slopes and cannot establish stronger experiential evidence accumulation. Their conditional intervals omit uncertainty from estimating the training projection axis. Both animals show generally positive Δ in the available feedback recording medians, with variation across time and recordings.

The focused suite passed 21 tests with one artifact-dependent skip and three saved-artifact tests deselected. The full suite passed 79 tests, skipped six and failed 18 due to pre-existing missing legacy outputs or NWBs. The failure log is retained rather than changing old test expectations.

## Execution and verification

Full fitting and figure regeneration are separate commands.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/22_presentation.py pilot
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/22_presentation.py fit --workers 4
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/22_presentation.py plot
.venv/bin/python -m pytest -q
```

The plot command regenerates all figures from cached numerical results and released PCA/dPCA features, including subspace covariance calculations. The smoke stage uses one recording and ten bootstrap draws and writes into presentation/smoke/. Width, step and bootstrap count are configurable through --width, --step and --draws. configuration.json records the fitting configuration. Tests use synthetic inputs only for known-value regressions. Experimental outputs contain actual recordings exclusively. regression_tests.txt records passed and unavailable-legacy-artifact failures.

Completed work includes PCA spectra and dimensionality, within-recording subspaces, dPCA summaries, static TDR, 100 ms-step and 300 ms-step temporal geometry, fixed-basis snapshots and animation, and held-out trial-level SE modulation. Token-locked accumulation is blocked by missing capture timestamps. Fully continuous activity through every task stage remains unavailable under the validated event and trial-support rules.
"""
    import hashlib,importlib.metadata
    provenance=dict(seed=2026,packages={p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','matplotlib','h5py']},
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('presentation_analysis.py'),ROOT/'scripts/22_presentation.py']})
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    (OUT/'PRESENTATION_REPORT.md').write_text(text)


def publish():
    d=pca_figures();dpca_figures()
    e=combine('eligibility');a=combine('angles');r=combine('reliability');rep=combine('replication')
    config=json.loads((OUT/'configuration.json').read_text())
    missing=[]
    for key in pd.read_csv(RELEASE/'validation/session_audit.csv').session:
        if not ((e.session==key)&(e.epoch=='nextchoice')).any():
            left,right=windows(-1.2,-.3,config['width'],config['step'])
            for population in ['good_mua','good']:
                units=pd.read_csv(RELEASE/'validation'/key/'units.csv')
                for j,(lo,hi) in enumerate(zip(left,right)):
                    missing.append(dict(session=key,subject=key.split('_')[0][4:],population=population,epoch='nextchoice',
                        n_trials=0,n_units=len(units) if population=='good_mua' else units.quality.eq('good').sum(),
                        window=j,left_s=lo,right_s=hi,eligible=False,reason='No validated next-choice event ledger'))
    e=pd.concat([e,pd.DataFrame(missing)],ignore_index=True)
    e.to_csv(OUT/'tdr_temporal/eligibility.csv',index=False)
    a.query("epoch=='feedback'").loc[lambda t:np.isclose((t.left_s*10)%3,0)].to_csv(OUT/'tdr_temporal/sensitivity_300ms.csv',index=False)
    for field in ['actor_observer','actor_se','observer_se']:
        a['cosine_'+field]=np.cos(np.radians(a[field]))
    a.to_csv(OUT/'tdr_temporal/angles.csv',index=False)
    summary=temporal_figures(a,r)
    static=pd.read_csv(RELEASE/'tdr/session_results.csv').query("population=='good_mua'")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,(sub,g) in zip(axes,static.groupby('subject')):
        for j,field in enumerate(['actor_outcome__observer_outcome','actor_outcome__switch_evidence','observer_outcome__switch_evidence']):
            ax.scatter(np.full(len(g),j)+np.linspace(-.13,.13,len(g)),g[field],color=AXISC[j],s=20)
        ax.axhline(90,color='.6',ls='--');ax.set(title=f'{sub} · n={len(g)}',xticks=[0,1,2],xticklabels=['Actor/observer','Actor/SE','Observer/SE'],ylabel='Angle (°)',ylim=(0,180))
    save(fig,'tdr_static','angles')
    selected=geometry_figures(a);evidence=evidence_analysis()
    report(d,summary,evidence,selected,e,r,rep)
