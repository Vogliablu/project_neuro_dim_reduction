#!/usr/bin/env python3
"""Session-level descriptive PCA, reduced-rank demixing, and targeted regression.

Input format is the EXISTING group pipeline format: feedback.npy [trial,time,neuron]
with trials.csv neural_index mapping. This is not a replication of the authors'
full preprocessing. 'Demixed' below is an exploratory regularized reduced-rank
ANOVA demixing; for an exact paper-standard dPCA replication compare against
Kobak et al.'s official dPCA package.
"""
import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from importlib.util import spec_from_file_location, module_from_spec
_loader_path = Path(__file__).with_name('03_import_group_arrays.py')
_spec = spec_from_file_location('group_import', _loader_path)
_mod = module_from_spec(_spec)
_spec.loader.exec_module(_mod)
load_inputs = _mod.load_inputs


def role_clean(s):
    return s.astype(str).str.strip().str.lower().replace({'0': 'actor', '1': 'observer', 'act': 'actor', 'obs': 'observer'})


def parse_choice(s):
    txt = s.astype(str).str.lower().str.strip()
    codes = {'left': -1., 'l': -1., '-1': -1., 'right': 1., 'r': 1., '1': 1., '0': -1.}
    vals = txt.map(codes).to_numpy(float)
    if not np.isfinite(vals).all():
        raise ValueError('Choice values must be left/right, -1/+1 or 0/1 (check coding).')
    return vals


def preswitch(choice):
    """N_preswitch = -1, -2, -3, capped distance to the next choice change.

    A switch between trials i and i+1 makes position i -1 and i-1 -2.
    If the session ends with no observed switch, this has uncertain forward label;
    those trailing trials are returned as NaN and excluded from SE fitting.
    """
    n = len(choice)
    out = np.full(n, np.nan)
    switches = np.where(choice[1:] != choice[:-1])[0]
    for i in range(n):
        future = switches[switches >= i]
        if len(future):
            out[i] = -min(int(future[0] - i + 1), 3)
    return out


def compute_anova_marginals(m):
    """ANOVA-style exact tensor decomposition: m shape [neurons, role, outcome, time]."""
    if m.ndim != 4:
        raise ValueError('Expected [neurons,role,outcome,time]')
    # Each effect holds the selected factors and averages over the others.
    # For a subset S of factors, effect(S)=mean_over_others - sum(effect(proper_subsets)).
    effects = {}
    for length in range(4):
        import itertools
        for subset in itertools.combinations(range(3), length):
            axes = tuple(a + 1 for a in range(3) if a not in subset)
            target = m.mean(axis=axes, keepdims=True) if axes else m.copy()
            for sub, e in effects.items():
                if set(sub).issubset(subset):
                    target = target - e
            effects[subset] = target
    return effects


def reduced_rank_demix(m, ridge_fraction=1e-3, ncomp=2):
    """Reduced-rank regression of marginal activity onto full activity.

    Not identical to published regularized dPCA's full hyperparameter procedure.
    Xphi =~ F @ D.T @ X; F are neurons-by-component axes. No nested CV here.
    """
    marg = compute_anova_marginals(m)
    grand = marg[()]
    X = (m-grand).reshape(m.shape[0], -1)
    XX = X @ X.T
    scale = np.trace(XX)/max(len(XX),1)
    alpha = ridge_fraction*scale
    results = {}
    for subset, effect in marg.items():
        if not subset:
            continue
        Y = np.broadcast_to(effect, m.shape).reshape(m.shape[0], -1)
        B = np.linalg.solve(XX + (alpha+1e-9)*np.eye(len(XX)), X @ Y.T).T
        projected = B @ X
        F, s, _ = np.linalg.svd(projected, full_matrices=False)
        F = F[:, :min(ncomp, len(F.T))]
        D = B.T @ F
        Z = D.T @ X
        results[subset] = {'axes': F, 'decoder': D, 'scores': Z,
                           'target_power': float(np.sum(Y**2)),
                           'captured_power': float(np.sum((F @ Z)**2))}
    return results


def angle(u, v):
    if not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
        return np.nan
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v)/(nu*nv), -1., 1.))))


def regression_axis(Z, y, choice):
    good = np.isfinite(y) & np.isfinite(choice) & np.isfinite(Z).all(axis=1)
    if good.sum() < 12 or len(np.unique(y[good])) < 2:
        return None
    A = np.column_stack((y[good], choice[good], np.ones(good.sum())))
    b = np.linalg.lstsq(A, Z[good], rcond=None)[0][0]
    bnorm = np.linalg.norm(b)
    return b / bnorm if bnorm > 1e-12 else None


def tdr_axes(Z, role, reward, choice, n_preswitch):
    axes = {}
    for name in ('actor', 'observer'):
        sel = role == name
        if sel.sum() < 12 or min((reward[sel] == 0).sum(), (reward[sel] == 1).sum()) < 5:
            return None
        axes[name] = regression_axis(Z[sel], (reward[sel] == 0).astype(float), choice[sel])
        if axes[name] is None:
            return None
    axes['se'] = regression_axis(Z, n_preswitch, choice)
    return axes


def balanced_half_split(role, reward, rng):
    chosen = []
    for r in ('actor', 'observer'):
        for o in (0, 1):
            ii = np.flatnonzero((role == r) & (reward == o))
            if len(ii) < 10:
                return None
            chosen.extend(rng.choice(ii, size=max(5, len(ii)//2), replace=False))
    return np.array(chosen, dtype=int)


def get_session(tr, arr, subject, session, tstart, fps, before, after, keep_fraction):
    tr = tr.copy()
    tr['_role'] = role_clean(tr['role'])
    tr['_reward'] = pd.to_numeric(tr.reward, errors='coerce')
    mask = tr.subject.astype(str).str.lower().eq(str(subject).lower()) & tr.session_id.astype(str).eq(str(session))
    g = tr.loc[mask].copy()
    if g.empty:
        raise ValueError('No matching subject+session; run 03_import_group_arrays.py to see available IDs')
    if 'trial' in g:
        g = g.sort_values('trial', kind='stable')
    elif 'trial_num' in g:
        g = g.sort_values('trial_num', kind='stable')
    if not g['_role'].isin(['actor','observer']).all():
        raise ValueError('Unknown role codes; inspect CSV')
    if not g['_reward'].isin([0, 1]).all():
        raise ValueError('Missing or unknown reward codes. Require 0/1 for this first-pass pipeline.')
    clock = tstart + np.arange(arr.shape[1])/fps
    keep_time = (clock >= before) & (clock < after)
    if keep_time.sum() < 4:
        raise ValueError('Insufficient time bins; verify --time-start, --fps, --before, --after')
    ids = g.neural_index.to_numpy(int)
    X = np.asarray(arr[ids][:, keep_time, :], float)
    coverage = np.isfinite(X).mean(axis=(0,1))
    neuron_sd = np.nanstd(X, axis=(0,1))
    keep_neuron = (coverage >= keep_fraction) & (neuron_sd > 1e-8)
    if keep_neuron.sum() < 3:
        raise ValueError(f'Fewer than 3 well-recorded neurons in this session. Coverage top: {np.sort(coverage)[-10:]}')
    X = X[:, :, keep_neuron]
    rows_good = np.isfinite(X).all(axis=(1,2))
    X = X[rows_good]
    g = g.loc[rows_good].copy().reset_index(drop=True)
    if len(g) < 30:
        raise ValueError('Fewer than 30 complete trials after QC')
    return g, X, clock[keep_time], int(keep_neuron.sum()), int((~rows_good).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trials', required=True)
    ap.add_argument('--feedback', required=True)
    ap.add_argument('--subject', required=True)
    ap.add_argument('--session', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--time-start', type=float, default=-2.95)
    ap.add_argument('--fps', type=float, default=10.)
    ap.add_argument('--before', type=float, default=-0.6)
    ap.add_argument('--after', type=float, default=1.0)
    ap.add_argument('--tdr-start', type=float, default=0.0)
    ap.add_argument('--tdr-stop', type=float, default=0.6)
    ap.add_argument('--min-neuron-coverage', type=float, default=0.98)
    ap.add_argument('--choice-column', default='choice', help='Choice is mandatory for paper-matched TDR')
    ap.add_argument('--num-splits', type=int, default=100)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--synthetic', action='store_true', help='Mark all figures as SYNTHETIC (test data only)')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, arr = load_inputs(args.trials, args.feedback)
    g, X, times, n_neurons, n_bad = get_session(tr, arr, args.subject, args.session,
                                              args.time_start, args.fps,
                                              args.before, args.after,
                                              args.min_neuron_coverage)
    role = g['_role'].to_numpy()
    reward = g['_reward'].to_numpy(int)
    cells = {(r,o): np.where((role == r) & (reward == o))[0] for r in ('actor','observer') for o in (0,1)}
    counts = {f'{r}_{o}': len(ids) for (r,o), ids in cells.items()}
    if min(counts.values()) < 5:
        raise ValueError(f'Need at least 5 trials in each role×reward cell, got {counts}')

    # [trial,time,neuron] -> normalized [trial,neuron,time]
    neuron_mean = X.mean(axis=(0,1), keepdims=True)
    neuron_sd = X.std(axis=(0,1), keepdims=True)
    normalized = ((X - neuron_mean) / np.maximum(neuron_sd, 1e-8)).transpose(0,2,1)
    mean_pop = np.stack([np.stack([normalized[cells[(r,o)]].mean(axis=0) for o in (0,1)],axis=1)
                         for r in ('actor','observer')],axis=1)
    # mean_pop: [neurons,role,outcome,time]. Across each cell, equal weighting by design.
    flattened = mean_pop.reshape(n_neurons,-1).T
    pca = PCA(n_components=min(n_neurons, flattened.shape[0]))
    coords = pca.fit_transform(flattened).reshape(2,2,len(times),-1)
    label = 'SYNTHETIC DEMO — ' if args.synthetic else ''
    colors = {(0,0): 'tab:orange', (0,1): 'tab:green', (1,0): 'tab:red', (1,1): 'tab:blue'}

    fig, ax = plt.subplots(figsize=(6.6,5.3))
    for r, rn in enumerate(('actor','observer')):
        for o, on in enumerate(('no reward','reward')):
            cc = coords[r,o]
            ax.plot(cc[:,0], cc[:,1], '-', color=colors[(r,o)], label=f'{rn} / {on}')
            ax.scatter(cc[0,0],cc[0,1],color=colors[(r,o)],marker='o',s=30)
            ax.scatter(cc[-1,0],cc[-1,1],color=colors[(r,o)],marker='x',s=45)
    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',
           title=label+'PCA: outcome-aligned population trajectories')
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/'pca_trajectories.png',dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6,4.2))
    ax.plot(np.arange(1,len(pca.explained_variance_ratio_)+1),
            np.cumsum(pca.explained_variance_ratio_), 'o-')
    ax.axhline(.8,color='gray',linestyle='--',label='80%')
    ax.axhline(.5,color='lightgray',linestyle='--',label='50%')
    ax.set(xlabel='Number of PCs',ylabel='Cumulative explained variance',ylim=(0,1.02),
           title=label+'PCA: condition-mean variance')
    ax.legend();fig.tight_layout();fig.savefig(out/'pca_scree.png',dpi=160);plt.close(fig)

    dm = reduced_rank_demix(mean_pop)
    pretty = {'0':'role','1':'outcome','2':'time'}
    power = { '+'.join(pretty[str(i)] for i in key): float(v['target_power'])
             for key,v in dm.items() }
    grand = compute_anova_marginals(mean_pop)[()]
    total = float(np.sum((mean_pop-grand)**2))
    fig,ax=plt.subplots(figsize=(8,4.3))
    ax.bar(range(len(power)),[v/total for v in power.values()])
    ax.set_xticks(range(len(power)),list(power.keys()),rotation=35,ha='right')
    ax.set(ylabel='Fraction of condition-mean sum of squares',
           title=label+'ANOVA marginals (exploratory demixing)')
    fig.tight_layout();fig.savefig(out/'demixed_marginals.png',dpi=160);plt.close(fig)
    # Display demixed (regularized reduced-rank) component dynamics, not only ANOVA energy.
    fig, axes_grid = plt.subplots(2,2,figsize=(10,6),sharex=True)
    for ax,(subset,title) in zip(axes_grid.flat,
                                  [((2,),'time'),((0,2),'role × time'),
                                   ((1,2),'outcome × time'),((0,1,2),'role × outcome × time')]):
        if subset not in dm:continue
        axis = dm[subset]['decoder'][:,0]
        traces = np.einsum('n,nrot->rot',axis,mean_pop)
        for r,rn in enumerate(('actor','observer')):
            for o,on in enumerate(('NR','R')):
                ax.plot(times,traces[r,o],color=colors[(r,o)],
                        label=f'{rn}/{on}',lw=1.6)
        ax.set_title(title); ax.axvline(0,ls='--',c='gray',lw=.7)
        ax.set_ylabel('Demixed component 1 (a.u.)')
    for ax in axes_grid[-1,:]:ax.set_xlabel('Time from feedback (s)')
    axes_grid[0,0].legend(fontsize=7)
    fig.suptitle(label+'Exploratory reduced-rank demixed axes',y=1.01)
    fig.tight_layout();fig.savefig(out/'demixed_timecourses.png',dpi=160,bbox_inches='tight');plt.close(fig)
    np.savez_compressed(out/'demixing_axes.npz',
                        **{'axes_'+'_'.join(str(i) for i in k):v['axes'] for k,v in dm.items()})

    results = {'analysis_note':'Descriptive PCA and exploratory reduced-rank demixing; TDR using paper regression variables if available.',
               'source':'synthetic demo' if args.synthetic else 'group preprocessed CSV and NumPy',
               'subject':str(args.subject), 'session':str(args.session), 'n_trials':len(g),
               'n_neurons':n_neurons, 'excluded_incomplete_trials':n_bad,
               'role_outcome_counts':counts,'time_range_seconds':[float(times[0]),float(times[-1])],
               'pca_explained_variance_ratio':pca.explained_variance_ratio_.tolist(),
               'anova_marginal_variance_fraction':{k: v/total for k,v in power.items()},
               'timebin_warning':'Check sampling rate and alignment against source data.'}

    tdr_mask = (times >= args.tdr_start)&(times < args.tdr_stop)
    if tdr_mask.sum() < 2:
        results['tdr_status']='SKIPPED: insufficient outcome bins'
    elif args.choice_column not in g:
        results['tdr_status']=f'SKIPPED: missing {args.choice_column}; paper-matched TDR requires left/right choice covariate.'
    else:
        choice = parse_choice(g[args.choice_column])
        # Require consecutive trials; otherwise finding future switch from a filtered subset is unsafe.
        trial_key = 'trial' if 'trial' in g else ('trial_num' if 'trial_num' in g else None)
        sequential = trial_key is not None and np.all(np.diff(pd.to_numeric(g[trial_key]).to_numpy(float)) == 1)
        n_pre = preswitch(choice) if sequential else np.full(len(g),np.nan)
        # same set of units, standardized responses, 600 ms post-outcome
        Z = normalized[:,:,tdr_mask].mean(axis=2)
        axes = tdr_axes(Z, role, reward, choice, n_pre)
        if axes is None:
            results['tdr_status']='SKIPPED: not enough condition counts or coefficient variation'
        else:
            dims = {k: v.tolist() if v is not None else None for k,v in axes.items()}
            results['tdr_dimensions']=dims
            if axes['se'] is None:
                results['tdr_status']='PARTIAL: outcome axes only; SE requires continuous trial indices and observed future switch.'
                angs={'actor_vs_observer':angle(axes['actor'],axes['observer'])}
            else:
                results['tdr_status']='COMPUTED: outcome and switch-evidence axes'
                angs={'actor_vs_observer':angle(axes['actor'],axes['observer']),
                      'actor_vs_se':angle(axes['actor'],axes['se']),
                      'observer_vs_se':angle(axes['observer'],axes['se'])}
            results['tdr_angles_degrees']=angs
            if sequential and axes['se'] is not None:
                rng=np.random.default_rng(args.seed)
                samples=[]
                for _ in range(args.num_splits):
                    ix=balanced_half_split(role,reward,rng)
                    if ix is None:break
                    aa=tdr_axes(Z[ix],role[ix],reward[ix],choice[ix],n_pre[ix])
                    if aa is not None and aa['se'] is not None:
                        samples.append([angle(aa['actor'],aa['observer']),
                                        angle(aa['actor'],aa['se']),angle(aa['observer'],aa['se'])])
                if len(samples):
                    samp=np.asarray(samples)
                    results['split_half_angles_degrees_2p5_50_97p5'] = {
                        k:np.percentile(samp[:,j],[2.5,50,97.5]).tolist()
                        for j,k in enumerate(('actor_vs_observer','actor_vs_se','observer_vs_se'))}
            fig,ax=plt.subplots(figsize=(6,4))
            ax.bar(list(angs),list(angs.values()))
            ax.axhline(90,color='gray',linestyle='--',alpha=.6)
            ax.set(ylabel='Angle (degrees)',ylim=(0,180),title=label+'TDR regression-axis angles')
            ax.tick_params(axis='x',labelrotation=20)
            fig.tight_layout();fig.savefig(out/'tdr_angles.png',dpi=160);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(results,indent=2))
    print(json.dumps({k: results[k] for k in ('n_trials','n_neurons','role_outcome_counts','tdr_status')},indent=2))
    print('Results:',out.resolve())


if __name__ == '__main__':
    main()
