"""Choice-contact feasibility and a separately gated, prior-trial encoding analysis."""
import ast
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd

from .binned_session import AGENT, file_identity, require
from .corrected_audit import ROOT
from .dataset_audit import archive_index, local_nwb
from .dpca_validation import block_bootstrap_indices
from .event_windows import check_split
from .nwb_qc import select_complete
from .tdr import cell_counts, fit_tdr, vector_angle, weighted_regression
from .tdr_behavior import blocked_partitions, phase_behavior
from .temporal_inputs import OUT, RELEASE, PILOTS

PRE_START=np.array([-1.2,-.9])
PRE_STOP=np.array([-.6,-.3])
BOUND=.2


def possible_starts(padded, cumulative, lo, hi, dt=.1):
    """Exact (open lower, closed upper) common-edge constraints with a bounded trial search.

    padded is [-inf, sorted spikes, inf]. Enumerate all possible initial spike indices
    and intersect inequalities at every bin boundary. No rounding or bin tolerance.
    """
    s=padded[1:-1]
    first=np.arange(np.searchsorted(s,lo,'right'),np.searchsorted(s,hi,'left')+1)
    first=first[first+cumulative[-1]<=len(s)]
    idx=first[:,None]+cumulative
    edges=np.arange(len(cumulative))*dt
    low=np.maximum(lo,(padded[idx]-edges).max(axis=1))
    high=np.minimum(hi,(padded[idx+1]-edges).min(axis=1))
    return list(zip(low[low<high],high[low<high]))


def cumulative(x):
    if not np.isfinite(x).all() or (x<0).any() or not np.array_equal(x,np.rint(x)):
        raise ValueError('Noninteger or missing choice array fingerprint')
    return np.r_[0,np.cumsum(x,dtype=int)]


def previous_variables(behavior):
    """Every predictor at row t comes from the completed trial t-1."""
    return behavior[['player','I_unrewarded','choice_actor']].shift(1).rename(
        columns={'player':'previous_actor','I_unrewarded':'previous_omission','choice_actor':'previous_choice'})


def history_axes(counts,b,scale):
    if (scale<=1e-12).any() or (counts.std(0)<=1e-12).any():
        raise ValueError('Constant pre-choice unit')
    axes=[]
    for role in (1,0):
        mask=b.previous_actor==role
        t=b.previous_omission[mask].to_numpy()
        c=b.previous_choice[mask].to_numpy()
        require(min(cell_counts(t,c,[0,1]).values())>5,'Insufficient previous omission × previous choice cells')
        fit=weighted_regression(counts[mask]/scale,t,c)
        require(np.linalg.norm(fit['coefficients'][:,0])/np.sqrt(len(scale))>1e-8,'Near-zero history coefficient')
        axes.append(fit['axis'])
    return vector_angle(*axes)


def prior_model(dest, key, rows, cols, unit_ids, counts):
    b=pd.read_csv(RELEASE/'validation'/key/'behavior.csv.gz')
    history=previous_variables(b)
    prior=history.iloc[rows]
    min_cell=prior.groupby(['previous_actor','previous_omission']).size().reindex(
        pd.MultiIndex.from_product([[0,1],[0,1]]),fill_value=0).min()
    require(min_cell>=12,'Fewer than 12 trials in previous role × outcome cell')
    scale=counts[:,0].std(0)
    point=[history_axes(counts[:,j],prior,scale) for j in (0,1)]
    draws=[]
    rng=np.random.default_rng(2026)
    for _ in range(200):
        ix=block_bootstrap_indices(rows,rng)
        try:
            draws.append([history_axes(counts[ix,j],prior.iloc[ix],counts[ix,0].std(0)) for j in (0,1)])
        except ValueError:
            continue
    intervals=np.quantile(draws,[.025,.975],axis=0) if len(draws) else np.full((2,2),np.nan)
    pd.DataFrame(dict(session=key,start_s=PRE_START,stop_s=PRE_STOP,previous_actor_observer_angle=point,
                      low=intervals[0],high=intervals[1],bootstrap_valid=len(draws),n_trials=len(rows),n_units=len(cols))).to_csv(dest/'prechoice_angles.csv',index=False)
    # Feedback axes from other trials use exactly the same identified unit IDs.
    with np.load(dest/'responses.npz') as z:
        feedback_rows=z['rows']
        mapping=pd.Index(z['unit_ids']).get_indexer(unit_ids)
        require((mapping>=0).all(),'Pre-choice/feedback unit mapping failed')
        feedback=z['counts'][:,0,mapping]
    event_ledger=pd.read_csv(dest/'choice_event_audit.csv.gz').set_index('original_row')
    physical_start=b.feedback_s.to_numpy().copy()
    physical_start[rows]=event_ledger.loc[rows,'contact_low'].to_numpy()-1.2
    physical_end=b.feedback_s.to_numpy()+.6
    projections=[]
    for fold,_,test,allow,test_allow in blocked_partitions(rows,len(b)):
        fit_rows=allow[feedback_rows]
        check_split(feedback_rows[fit_rows],rows[test],physical_start,physical_end)
        try:
            tr_behavior=phase_behavior(b,allow).iloc[feedback_rows[fit_rows]]
            fit=fit_tdr(feedback[fit_rows],tr_behavior)
        except ValueError as exc:
            projections.append(dict(fold=fold,status=str(exc)))
            continue
        for j in range(2):
            for i in test:
                r=rows[i]
                if not test_allow[r-1]:
                    continue
                score=fit.project(counts[i:i+1,j])[0,2]
                projections.append(dict(fold=fold,status='ok',original_row=r,window=j,
                                        previous_actor=prior.iloc[i].previous_actor,
                                        previous_omission=prior.iloc[i].previous_omission,
                                        previous_choice=prior.iloc[i].previous_choice,score=score))
    pd.DataFrame(projections).to_csv(dest/'prechoice_fixed_axis.csv.gz',index=False)
    np.savez_compressed(dest/'prechoice_model_inputs.npz',rows=rows,unit_ids=unit_ids,array_columns=cols,
                        counts=counts,baseline_scale=scale)


def audited_choice(key, dest, info):
    prior=RELEASE/'validation'/key
    a=pd.read_csv(prior/'audit.csv',dtype={'csv_crc32':str,'nwb_crc32':str}).iloc[0]
    require(pd.notna(a.recording_start_s),'Unknown recording coverage')
    behavior=pd.read_csv(prior/'behavior.csv.gz')
    ids=pd.read_csv(prior/'units.csv').unit_id.to_numpy()
    with ZipFile(ROOT/'data/drive/neural_preprocessed_data-001.zip') as z, ZipFile(ROOT/'data/drive/behavior_data.zip') as csv:
        entry=z.getinfo(a.nwb_member)
        require(f'{entry.CRC:08x}'==a.nwb_crc32,'NWB provenance changed')
        require(f'{csv.getinfo(a.csv_member).CRC:08x}'==a.csv_crc32,'Behavior member changed')
        src=pd.read_csv(csv.open(a.csv_member)).set_index('trial_num').loc[behavior.trial_num]
        np.testing.assert_array_equal(src.trial_idx,behavior.nwb_trial_id)
        rt=np.array([ast.literal_eval(v)[AGENT[a.subject]] for v in src.reaction_time])
        # This behavioral elapsed-time prediction defines a search interval only.
        # The original corrected feedback and navigation timestamps are never adjusted.
        nav=behavior.navigation_s.to_numpy()
        prediction=nav-(src.navigation_init_time.to_numpy()-src.trial_start_time.to_numpy()-rt)
        with local_nwb(z,entry) as (path,_),h5py.File(path,'r') as h:
            require('processing/ecephys/choice' in h and 'processing/ecephys/fdbk' in h,'Missing NWB aligned arrays')
            g=h['processing/ecephys/choice']
            require(g.attrs['bin_width_in_milliseconds']==100 and g.attrs['milliseconds_from_event_to_first_bin']==-3000
                    and np.allclose(g['event_timestamps'][:],np.arange(-30,30)/10), 'Choice grid unverified')
            x=g['data'][:]
            rows,cols=select_complete({'choice':x,'feedback':h['processing/ecephys/fdbk/data'][:]},.90)
            info.update(candidate_rows=len(rows),candidate_columns=len(cols))
            require(len(cols)>=3 and len(rows)>0,'Fewer than three 90%-coverage columns or no complete trials')
            all_ids=h['units/id'][:]
            trains=np.split(h['units/spike_times'][:],h['units/spike_times_index'][:-1])
            require(all(np.all(np.diff(t)>=0) and np.isfinite(t).all() for t in trains),'Invalid spike times')
            padded=[np.r_[-np.inf,t,np.inf] for t in trains]
    mapped=[]
    fingerprints=[]
    for col in cols:
        top=rows[np.argsort(-x[rows,:,col].sum(1),kind='stable')[:3]]
        hits=[]
        for r in top:
            cum=cumulative(x[r,:,col])
            mid=prediction[r]-3
            matches=[u for u,t in enumerate(padded) if possible_starts(t,cum,mid-BOUND,mid+BOUND)]
            fingerprints.append(dict(array_column=col,original_row=r,candidate_nwb_ids=' '.join(str(all_ids[u]) for u in matches)))
            hits.append(matches[0] if len(matches)==1 else -1)
        mapped.append(hits[0] if len(set(hits))==1 else -1)
    pd.DataFrame(fingerprints).to_csv(dest/'choice_fingerprints.csv',index=False)
    mapped=np.array(mapped)
    verified=mapped>=0
    info['fingerprinted_columns']=int(verified.sum())
    require(verified.all(),'Ambiguous or inconsistent 90%-column choice fingerprint')
    require(len(set(mapped))==len(mapped),'Duplicate mapped source unit')
    unit_ids=all_ids[mapped]
    use=np.isin(unit_ids,ids)
    pd.DataFrame(dict(array_column=cols,nwb_unit_id=unit_ids,corrected_population=use)).to_csv(dest/'choice_identities.csv',index=False)
    cols,mapped,unit_ids=cols[use],mapped[use],unit_ids[use]
    info['common_units']=len(cols)
    require(len(cols)>=3,'Fewer than three mapped corrected units')
    ledger=[]
    for r in rows:
        mid=prediction[r]-3
        candidate=[(mid-BOUND,mid+BOUND)]
        counts=x[r][:,cols]
        order=np.argsort(-counts.sum(0))
        for k in order:
            cum=cumulative(counts[:,k])
            candidate=[bound for lo,hi in candidate for bound in possible_starts(padded[mapped[k]],cum,lo,hi)]
            if not candidate:
                break
        item=dict(original_row=r,trial_id=behavior.nwb_trial_id.iloc[r],intervals=len(candidate),eligible=False)
        if len(candidate)==1:
            lo,hi=candidate[0]
            # Check count identity using direct source spikes as a separate verification.
            edges=(lo+hi)/2+np.arange(61)*.1
            exact=np.stack([np.diff(np.searchsorted(trains[k],edges)) for k in mapped],axis=1)
            if np.array_equal(exact,counts):
                event_lo,event_hi=lo+3,hi+3
                item.update(contact_low=event_lo,contact_high=event_hi,
                            prediction_difference_s=(event_lo+event_hi)/2-prediction[r],
                            eligible=bool(r>0 and rt[r]>=1.2+BOUND and event_lo-1.2>=a.recording_start_s
                                          and event_hi<=min(nav[r],a.recording_stop_s)))
            else:
                item['intervals']=0
        ledger.append(item)
    led=pd.DataFrame(ledger)
    led.to_csv(dest/'choice_event_audit.csv.gz',index=False)
    bad=int((led.intervals!=1).sum())
    info.update(exact_conflicts=bad,verified_rows=len(rows)-bad,prechoice_trials=int(led.eligible.sum()))
    require(bad<=.01*len(rows),'More than 1% of candidate trials lack a unique common exact choice start')
    rows=led.loc[led.eligible,'original_row'].to_numpy(int)
    require(len(rows)>0,'No covered in-trial pre-choice support')
    counts=np.stack([x[rows,begin:begin+6][:,:,cols].sum(1) for begin in [18,21]],axis=1)
    info['activity_validated']=True
    prior_model(dest,key,rows,cols,unit_ids,counts)


def assess_choice(key):
    dest=OUT/'sessions'/key
    info=dict(session=key,subject=key.split('_')[0][4:],activity_validated=False)
    try:
        audited_choice(key,dest,info)
        info.update(status='validated',reason='')
    except ValueError as exc:
        info.update(status='excluded',reason=str(exc))
    pd.DataFrame([info]).to_csv(dest/'choice_status.csv',index=False)
    return key
