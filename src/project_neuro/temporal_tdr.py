"""Window-specific TDR in a common initial-feedback neural metric."""
from collections import Counter

import numpy as np
import pandas as pd

from .event_windows import raw_window_counts, check_split
from .tdr import AXES, PAIRS, fit_tdr
from .tdr_behavior import blocked_partitions, phase_behavior
from .tdr_workflow import episode_block_draw

START = np.arange(0, 25, 3)/10
STOP = np.arange(6, 31, 3)/10
METRICS = ('actor_observer','actor_se','observer_se','delta')
SEED = 2026
DRAWS = 200
MIN_SUCCESS = 150
EPS = 1e-12


def sliding_counts(trains, anchors):
    disjoint = raw_window_counts(trains, anchors, np.arange(31)/10)
    direct = np.stack([raw_window_counts(trains, anchors, [lo,hi])[:,0]
                       for lo,hi in zip(START,STOP)], axis=1)
    expected = np.stack([disjoint[:,i:i+6].sum(1) for i in range(0,25,3)], axis=1)
    np.testing.assert_array_equal(direct, expected)
    return direct


def normalized_fit(counts, behavior, mean, scale, nuisance=()):
    if np.any(scale <= EPS):
        raise ValueError('Constant initial-window neural feature')
    # Center-only TDR adds a common intercept shift at this window. Slopes and QR are invariant.
    return fit_tdr((counts-mean)/scale, behavior, scaling='center_only', nuisance_columns=nuisance)


def geometry(axes):
    """Input (..., unit, axis) with signed unit-length axes."""
    pairs = [np.degrees(np.arccos(np.clip((axes[...,i]*axes[...,j]).sum(-1),-1,1)))
             for i,j in PAIRS]
    return np.stack([*pairs,pairs[2]-pairs[1]], axis=-1)


def designs(behavior):
    choice = behavior.choice_actor.to_numpy()
    for i,name in enumerate(AXES):
        if i < 2:
            target = behavior.I_unrewarded.to_numpy()
            keep = behavior.player.to_numpy() == 1-i
            levels, threshold = (0,1), 5
        else:
            target = behavior.N_preswitch.to_numpy()
            keep = np.isfinite(target)
            levels, threshold = (-3,-2,-1), 10
        yield name, keep, np.c_[target[keep], choice[keep], np.ones(keep.sum())], levels, threshold


def episode_weights(behavior, draws=DRAWS):
    known = np.flatnonzero(behavior.switch_endpoint.to_numpy() >= 0)
    if not len(known):
        raise ValueError('No observed episode endpoints')
    weights = np.zeros((draws,len(behavior)),dtype=float)
    for j in range(draws):
        ix = known[episode_block_draw(behavior.iloc[known],np.random.default_rng(SEED+j))]
        weights[j] = np.bincount(ix,minlength=len(behavior))
    return weights


def bootstrap_axes(counts, behavior, weights):
    """OLS sufficient statistics for integer multiplicities, with per-draw baseline scales.

    All windows share the same original trial draw. Each window and regression has its own
    coefficient pair and reduced QR. Code 1 = constant feature, 2 = cell counts, 3 = rank,
    4 = near-zero target or unidentifiable coefficient pair. Validate against literal refits.
    """
    y = np.asarray(counts,float)
    n,w,u = y.shape
    flat = y.reshape(n,-1)
    freq = weights.sum(1)[:,None]
    var = ((weights @ (flat**2))/freq - ((weights @ flat)/freq)**2).reshape(-1,w,u)
    sd = np.sqrt(np.maximum(var[:,0],0))
    failed = np.zeros((len(weights),w,3), np.int8)
    constant = (var <= EPS**2).any(2) | (sd <= EPS).any(1)[:,None]
    axes = np.full((len(weights),w,u,3),np.nan)
    for k,(_, mask, x, levels, minimum) in enumerate(designs(behavior)):
        weight = weights[:,mask]
        gram = (weight @ (x[:,:,None]*x[:,None,:]).reshape(len(x),9)).reshape(-1,3,3)
        cells = np.column_stack([(x[:,0]==level)&(x[:,1]==side) for level in levels for side in (-1,1)])
        bad_cells = (weight @ cells).min(1)<=minimum
        bad_rank = np.linalg.matrix_rank(gram)<3
        yz = flat[mask]
        cross = np.stack([weight @ (yz*x[:,p,None]) for p in range(3)],axis=1)
        beta = (np.linalg.pinv(gram,hermitian=True) @ cross)[:,:2].reshape(-1,2,w,u)
        coef = beta.transpose(0,2,3,1)/np.where(sd>EPS,sd,1)[:,None,:,None]
        q,r = np.linalg.qr(coef,mode='reduced')
        axis = q[:,:,:,0]*np.where(r[:,:,0,0]>=0,1.,-1.)[:,:,None]
        near_zero = np.abs(r[:,:,0,0])/np.sqrt(u) <= 1e-8
        bad_qr = np.linalg.matrix_rank(r)<2
        code = np.where(constant,1,np.where(bad_cells[:,None],2,np.where(bad_rank[:,None],3,
                        np.where(near_zero|bad_qr,4,0))))
        failed[:,:,k] = code
        axes[:,:,:,k] = np.where(code[:,:,None]==0,axis,np.nan)
    return axes, failed


def interval(a):
    a = np.asarray(a)
    valid = a[np.isfinite(a)]
    return (np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan))


def validation_folds(counts, behavior, rows):
    """Test target contribution over a refitted choice-only baseline on disjoint trials."""
    records = []
    starts, ends = behavior.feedback_s.to_numpy(), behavior.feedback_s.to_numpy()+3.
    for fold,tr,te,allowed_train,allowed_test in blocked_partitions(rows,len(behavior)):
        check_split(rows[tr],rows[te],starts,ends)
        bt=phase_behavior(behavior,allowed_train).iloc[rows[tr]]
        bv=phase_behavior(behavior,allowed_test).iloc[rows[te]]
        mu,sd=counts[tr,0].mean(0),counts[tr,0].std(0)
        fixed=None
        for j in range(len(START)):
            base=dict(fold=fold,window=j,n_train=len(tr),n_test=len(te))
            try:
                fit=normalized_fit(counts[tr,j],bt,mu,sd)
            except ValueError as exc:
                records.extend(dict(**base,axis=a,status=str(exc)) for a in AXES)
                continue
            if j==0:
                fixed=fit.axes[:,2]
            train=(counts[tr,j]-mu)/sd
            test=(counts[te,j]-mu)/sd
            for k,(training,testing) in enumerate(zip(designs(bt),designs(bv))):
                name,keep,x,_,_=training
                _,use,v,_,_=testing
                rec=dict(**base,axis=name)
                if np.linalg.matrix_rank(v)<3:
                    records.append(dict(**rec,status='held-out design rank <3'))
                    continue
                y,yv=train[keep],test[use]
                coef=np.linalg.lstsq(x,y,rcond=None)[0]
                reduced=np.linalg.lstsq(x[:,1:],y,rcond=None)[0]
                full_sse=((yv-v@coef)**2).sum()
                reduced_sse=((yv-v[:,1:]@reduced)**2).sum()
                slope=np.nan
                if k==2 and fixed is not None:
                    slope=np.linalg.lstsq(v,yv@fixed,rcond=None)[0][0]
                records.append(dict(**rec,status='ok',full_sse=full_sse,reduced_sse=reduced_sse,
                                    target_gain=1-full_sse/reduced_sse if reduced_sse else np.nan,
                                    heldout_fixed_se_slope=slope))
    return pd.DataFrame(records)
