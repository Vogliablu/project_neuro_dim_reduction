"""Presentation analyses with cached numerical results and independently regenerated figures."""
from pathlib import Path
from zipfile import ZipFile
import json

import h5py
import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from .corrected_audit import ROOT, OUT as RELEASE
from .dataset_audit import local_nwb, spike_trains
from .binned_session import open_binned_session, require
from .temporal_tdr import normalized_fit, geometry, bootstrap_axes, episode_weights, designs, AXES, METRICS
from .temporal_inputs import OUT as TEMPORAL
from .tdr_behavior import blocked_partitions, phase_behavior
from .event_windows import raw_window_counts, check_split

OUT=RELEASE/'presentation'


def windows(start,stop,width=.6,step=.1):
    require(width>0 and step>0 and stop-start>=width,'Invalid window configuration')
    left=start+np.arange(int(np.floor((stop-start-width+1e-9)/step))+1)*step
    return np.round(left,9),np.round(left+width,9)


def counts_at(trains,anchors,left,right):
    return np.stack([raw_window_counts(trains,anchors,[lo,hi])[:,0] for lo,hi in zip(left,right)],axis=1)


def pca_subspaces():
    summaries=pd.read_csv(RELEASE/'pca/session_results.csv')
    records=[]
    for item in summaries.itertuples():
        folder=RELEASE/'pca'/item.session/item.population
        with np.load(folder/'model.npz') as model,np.load(RELEASE/'validation'/item.session/'features.npz') as f:
            ids=pd.read_csv(RELEASE/'validation'/item.session/'units.csv').unit_id
            cols=pd.Index(ids).get_indexer(model['units'])
            rows=model['rows']
            arrays=[f[e+'_counts'][pd.Index(f[e+'_rows']).get_indexer(rows)][:,:,cols]*10 for e in ['navigation','feedback']]
            x=(np.concatenate(arrays,axis=1)-model['mean'])/model['scale']
            labels=pd.read_csv(RELEASE/'validation'/item.session/'behavior.csv.gz').iloc[rows]
            rng=np.random.default_rng(2026)
            for comparison in ['epoch','role']:
                if comparison=='epoch':
                    a,b=x[:,:5],x[:,5:]
                    b=b[:,rng.choice(6,5,replace=False)]  # Equal observations in each epoch.
                else:
                    balanced={1:[],0:[]}
                    for reward in [0,1]:
                        cell={role:np.flatnonzero((labels.player.to_numpy()==role)&(labels.reward.to_numpy()==reward)) for role in [0,1]}
                        n=min(map(len,cell.values()))
                        for role in [0,1]:
                            balanced[role].extend(rng.choice(cell[role],n,replace=False))
                    a=x[balanced[1]];b=x[balanced[0]]
                a=a.reshape(-1,len(cols)).copy();b=b.reshape(-1,len(cols)).copy()
                a-=a.mean(0);b-=b.mean(0)
                _,_,va=np.linalg.svd(a,full_matrices=False);_,_,vb=np.linalg.svd(b,full_matrices=False)
                rank=min(3,len(cols),len(a)-1,len(b)-1)
                aa,bb=va[:rank].T,vb[:rank].T
                records.append(dict(session=item.session,subject=item.subject,population=item.population,comparison=comparison,
                    units=len(cols),observations=len(a),rank=rank,mean_principal_angle_deg=np.degrees(subspace_angles(aa,bb)).mean(),
                    variance_a_in_b=((a@bb)**2).sum()/(a*a).sum(),variance_b_in_a=((b@aa)**2).sum()/(b*b).sum()))
    pd.DataFrame(records).to_csv(OUT/'pca/subspace_comparisons.csv',index=False)


def choice_activity_validated(status_path):
    """A row-level event ledger can exist before the session audit finishes."""
    if not status_path.exists():
        return False
    return bool(pd.read_csv(status_path).activity_validated.iloc[0])


def fit_recording(task):
    key,width,step,draws,pre_start=task
    dest=OUT/'tdr_temporal'/key
    dest.mkdir(parents=True,exist_ok=True)
    prior=RELEASE/'validation'/key
    audit=pd.read_csv(prior/'audit.csv',dtype={'nwb_crc32':str}).iloc[0]
    b=pd.read_csv(prior/'behavior.csv.gz')
    path,=(ROOT/'data/binned_47_corrected').rglob(key+'_binned.h5')
    ledger,stats,reliability,replication,evidence=[],[],[],[],[]
    with ZipFile(ROOT/'data/drive/neural_preprocessed_data-001.zip') as z:
        member=z.getinfo(audit.nwb_member)
        require(f'{member.CRC:08x}'==audit.nwb_crc32,'NWB checksum changed')
        with local_nwb(z,member) as (nwb,_),open_binned_session(path,nwb,provider_synchronized=True) as session,h5py.File(nwb) as h:
            meta=session.metadata
            trains=spike_trains(h,session._match)
            units=meta.units
            ordered=meta.trials.iloc[session._match.hdf5_rows].reset_index(drop=True)
            base_rows=np.load(TEMPORAL/'sessions'/key/'responses.npz')['rows']
            epochs=[]
            for name,lo,hi in [('feedback',0.,3.),('prefeedback',pre_start,0.)]:
                left,right=windows(lo,hi,width,step)
                anchor=b.feedback_s.to_numpy()
                keep=(meta.expected_coverage(anchor+lo,anchor+hi)==1)&(anchor+lo>=b.navigation_s.to_numpy())
                next_nav=b.navigation_s.shift(-1).to_numpy()
                keep&=anchor+hi<=next_nav
                rows=np.intersect1d(base_rows,np.flatnonzero(keep))
                epochs.append((name,rows,anchor[rows],left,right))
            choice=TEMPORAL/'sessions'/key/'choice_event_audit.csv.gz'
            status_path=TEMPORAL/'sessions'/key/'choice_status.csv'
            choice_validated=choice_activity_validated(status_path)
            if choice.exists() and choice_validated:
                c=pd.read_csv(choice)
                valid=c[c.eligible].copy()
                rows=valid.original_row.to_numpy(int)-1
                anchor=valid[['contact_low','contact_high']].mean(1).to_numpy()
                keep=(rows>=0)&(anchor-1.2>b.feedback_s.to_numpy()[np.maximum(rows,0)])
                rows,anchor=rows[keep],anchor[keep]
                left,right=windows(-1.2,-.3,width,step)
                epochs.append(('nextchoice',rows,anchor,left,right))
            else:
                left,right=windows(-1.2,-.3,width,step)
                epochs.append(('nextchoice',np.array([],dtype=int),np.array([]),left,right))
            for epoch,rows,anchors,left,right in epochs:
                response=counts_at(trains,anchors,left,right) if len(rows) else np.empty((0,len(left),len(units)))
                baseline=counts_at(trains,b.feedback_s.to_numpy()[rows],[0],[.6])[:,0] if len(rows) else np.empty((0,len(units)))
                for pop in ['good_mua','good']:
                    cols=np.flatnonzero((units.quality=='good')|(pop=='good_mua'))
                    ids=units.unit_id.to_numpy()[cols]
                    x=response[:,:,cols].astype(float);first=baseline[:,cols].astype(float)
                    selected=b.iloc[rows]
                    common=dict(session=key,subject=audit.subject,population=pop,epoch=epoch,n_trials=len(rows),n_units=len(cols))
                    mu=first.mean(0) if len(rows) else np.zeros(len(cols))
                    sd=first.std(0) if len(rows) else np.zeros(len(cols))
                    models={};axes=np.full((len(left),len(cols),3),np.nan)
                    for j in range(len(left)):
                        reason=''
                        try:
                            require(meta.recording_bounds is not None,'Unknown recording coverage')
                            require(len(cols)>=3 and len(rows)>=48,'Insufficient units or trials')
                            cells=selected.groupby(['player','reward']).size().reindex(pd.MultiIndex.from_product([[0,1],[0,1]]),fill_value=0)
                            require(cells.min()>=12,'Fewer than 12 trials per role/outcome cell')
                            m=normalized_fit(x[:,j],selected,mu,sd)
                            require(all(np.linalg.norm(r['coefficients'][:,0])/np.sqrt(len(cols))>1e-8 for r in m.regressions.values()),'Near-zero target')
                            models[j]=m;axes[j]=m.axes
                        except ValueError as exc: reason=str(exc)
                        ledger.append(dict(**common,window=j,left_s=left[j],right_s=right[j],eligible=not reason,reason=reason))
                    if not models:
                        stale=dest/f'{epoch}_{pop}.npz'
                        if stale.exists():
                            stale.unlink()
                        continue
                    weights=episode_weights(selected,draws)
                    allx=np.concatenate([first[:,None],x],axis=1)
                    boot,failed=bootstrap_axes(allx,selected,weights)
                    geom=geometry(boot[:,1:]);geom[np.any(failed[:,1:]!=0,axis=2)]=np.nan
                    # Chronological halves retain complete sequences except for the split boundary.
                    # Rebuild future targets inside each half and compare in the common session metric.
                    halves=[]
                    boundary=int(rows[len(rows)//2])
                    for take in [rows<boundary,rows>=boundary]:
                        allow=np.arange(len(b))<boundary
                        if take[0]==False:
                            allow=~allow
                        halves.append((np.flatnonzero(take),phase_behavior(b,allow).iloc[rows[take]]))
                    try:
                        reference=normalized_fit(first,selected,mu,sd)
                    except ValueError:
                        reference=None
                    for j,m in models.items():
                        vals=geometry(m.axes)
                        rec=dict(**common,window=j,left_s=left[j],right_s=right[j],valid_draws=np.isfinite(geom[:,j,3]).sum(),attempted=draws)
                        for k,name in enumerate(METRICS):
                            sample=geom[:,j,k];sample=sample[np.isfinite(sample)]
                            rec[name]=vals[k];rec[name+'_low'],rec[name+'_high']=np.quantile(sample,[.025,.975]) if len(sample) else [np.nan,np.nan]
                        stats.append(rec)
                        for k,(axis,mask,design,_,_) in enumerate(designs(selected)):
                            sh=np.nan;why=''
                            try:
                                half=[normalized_fit(x[ix,j],bb,mu,sd).axes[:,k] for ix,bb in halves]
                                sh=float(half[0]@half[1])
                            except ValueError as exc: why=str(exc)
                            ref=reference
                            reliability.append(dict(**common,window=j,axis=axis,coefficient_norm=np.linalg.norm(m.regressions[axis]['coefficients'][:,0]),
                                design_rank=np.linalg.matrix_rank(design),condition_number=np.linalg.cond(design),split_half_cosine=sh,split_half_reason=why,
                                reference_cosine=float(m.axes[:,k]@ref.axes[:,k]) if ref else np.nan,
                                baseline_reference='0–600 ms feedback on matched epoch trials'))
                    if epoch=='feedback' and 0 in models and np.isclose(width,.6):
                        old=RELEASE/'tdr'/key/pop/'model.npz'
                        if old.exists():
                            with np.load(old) as ref:
                                matched=np.array_equal(ref['rows'],rows) and np.array_equal(ref['units'],ids)
                                error=np.max(abs(ref['axes']-axes[0])) if matched else np.nan
                                if matched:np.testing.assert_allclose(ref['axes'],axes[0],atol=1e-10)
                                replication.append(dict(**common,matched=matched,maximum_axis_error=error))
                        # Axis fitted on train feedback. Only strictly isolated endpoint episodes enter target training.
                        for fold,tr,te,allow,test_allow in blocked_partitions(rows,len(b)):
                            bt=phase_behavior(b,allow).iloc[rows[tr]]
                            bv=phase_behavior(b,test_allow).iloc[rows[te]]
                            try:
                                check_split(rows[tr],rows[te],b.navigation_s.to_numpy(),b.feedback_s.to_numpy()+3)
                                model=normalized_fit(first[tr],bt,first[tr].mean(0),first[tr].std(0))
                            except ValueError:continue
                            projection=((x[te]-first[tr].mean(0))/first[tr].std(0))@model.axes[:,2]
                            for i,index in enumerate(te):
                                bb=bv.iloc[i]
                                if bb.history_anchor<0 or not test_allow[int(bb.history_anchor):rows[index]+1].all():continue
                                for j,t in enumerate((left+right)/2):
                                    evidence.append(dict(**common,original_row=rows[index],fold=fold,time_s=t,score=projection[i,j],
                                        player=bb.player,reward=bb.reward,history=bb.paper_history,tokens=bb.captured_tokens,choice=bb.choice_actor,duration=bb.trial_duration))
                    np.savez_compressed(dest/f'{epoch}_{pop}.npz',rows=rows,unit_ids=ids,left=left,right=right,mean=mu,scale=sd,axes=axes,
                                        bootstrap_geometry=geom,failure_codes=failed[:,1:])
    for name,records in [('eligibility',ledger),('angles',stats),('reliability',reliability),('replication',replication)]:
        pd.DataFrame(records).to_csv(dest/(name+'.csv'),index=False)
    pd.DataFrame(evidence).to_csv(dest/'evidence.csv.gz',index=False)
    return key
