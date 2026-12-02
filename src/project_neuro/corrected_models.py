"""Session-local fits for disjoint physical navigation/feedback windows."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .binned_session import require
from .corrected_audit import OUT
from .dpca import TrialNormalizer, condition_tensor, marginalize
from .dpca_validation import nested_cv, select_regularizer, fit_trials, trial_splits, block_bootstrap_indices, balance_indices
from .event_windows import check_split
from .pca import PopulationPCA, participation_ratio
from .population_data import MIN_CONDITION, MIN_UNITS
from .tdr import fit_tdr, gram_embedding
from .tdr_behavior import phase_behavior, blocked_partitions
from .tdr_statistics import contrast_bootstrap, angular_contrast

SEED = 2026


def training_qc(x, labels, rows, units, method, *, balanced=False):
    """Identify the exact constant feature and training partition before fitting."""
    def check(ix, name):
        constant = np.ptp(x[ix], axis=(0, 1)) == 0
        require(not constant.any(), f'Constant training unit IDs {units[constant].tolist()} in {name}')
    indices = np.arange(len(rows))
    check(indices, 'full fit')
    if method == 'dpca':
        for inner, (tr, _) in enumerate(trial_splits(labels,rows,3)):
            check(tr, f'full tuning fold {inner}')
    for fold, (tr, te) in enumerate(trial_splits(labels,rows)):
        if balanced:
            rng = np.random.default_rng(SEED+fold)
            tr = balance_indices(labels,tr,rng)
        check(tr, f'outer fold {fold}')
        if method == 'dpca':
            for inner, (sub, _) in enumerate(trial_splits(labels[tr],rows[tr],3)):
                check(tr[sub], f'outer fold {fold}, inner fold {inner}')


def session_pca(x, labels, rows, units, dest):
    # x is trial x (5 navigation + 6 feedback bins) x unit; equal weight per bin.
    n = x.shape[-1]
    model = PopulationPCA.fit(x.reshape(-1, n))
    eig = model.model.explained_variance_
    ratio = model.model.explained_variance_ratio_
    pd.DataFrame({'pc': np.arange(n)+1, 'eigenvalue': eig, 'variance_fraction': ratio,
                  'cumulative': ratio.cumsum()}).to_csv(dest/'spectrum.csv', index=False)
    trajectories = np.stack([[model.transform(x[(labels == [r, o]).all(1)].mean(0))
                              for o in (1, 0)] for r in (1, 0)])
    np.savez_compressed(dest/'model.npz', rows=rows, units=units, eigenvalues=eig,
                        mean=model.mean_hz, scale=model.scale_hz, center=model.model.mean_,
                        components=model.model.components_, trajectories=trajectories)
    folds = []
    for fold, (train, test) in enumerate(trial_splits(labels, rows)):
        fit = PopulationPCA.fit(x[train].reshape(-1, n))
        scores = fit.transform(x[test])
        energy = (scores**2).sum(axis=(0, 1))
        folds.append(dict(fold=fold, n_train=len(train), n_test=len(test),
                          heldout_pc1_fraction=energy[0]/energy.sum(),
                          heldout_pc12_fraction=energy[:2].sum()/energy.sum()))
    pd.DataFrame(folds).to_csv(dest/'folds.csv', index=False)
    # Sufficient statistics per contiguous block give exactly the resampled covariance.
    groups = np.unique(rows // 10)
    blocks = [x[rows // 10 == g].reshape(-1, n) for g in groups]
    sizes = np.array([len(b) for b in blocks])
    sums = np.array([b.sum(0) for b in blocks])
    grams = np.array([b.T @ b for b in blocks])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(200):
        w = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)))
        cov = np.tensordot(w, grams, axes=1) - np.outer(w @ sums, w @ sums) / (w @ sizes)
        sd = np.sqrt(cov.diagonal())
        if np.all(sd > 0):
            ev = np.linalg.eigvalsh(cov / np.outer(sd, sd))
            draws.append([ev[-1]/ev.sum(), participation_ratio(ev.clip(0))])
    require(len(draws) > 0, 'All PCA bootstrap populations contain a constant unit')
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return dict(pc1=ratio[0], pc2=ratio[1], participation_ratio=participation_ratio(eig),
                pc1_low=lo[0], pc1_high=hi[0], pr_low=lo[1], pr_high=hi[1], valid_draws=len(draws))


def session_dpca(x, labels, rows, units, dest):
    lam, _, _ = select_regularizer(x, labels, rows)
    norm, model, tensor, cells = fit_trials(x, labels, lam)
    variance, components = model.diagnostics(tensor)
    require(np.isclose(sum(r['target_variance_fraction'] for r in variance), 1), 'dPCA variance partition failed')
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(100):
        ix = block_bootstrap_indices(rows, rng)
        try:
            sample = x[ix]
            normalized = TrialNormalizer.fit(sample).transform(sample)
            means, _ = condition_tensor(normalized, labels[ix])
        except ValueError:
            continue
        effects = marginalize(means)
        energy = np.array([(effects[r['marginalization']]**2).sum() for r in variance])
        draws.append(energy / energy.sum())
    require(len(draws) > 0, 'All variance partition bootstrap samples invalid')
    for i, record in enumerate(variance):
        record['low'], record['high'] = np.quantile(np.asarray(draws)[:,i], [.025,.975])
        record['valid_draws'] = len(draws)
    pd.DataFrame(variance).to_csv(dest/'variance.csv', index=False)
    pd.DataFrame(components).to_csv(dest/'components.csv', index=False)
    scores = model.transform(tensor)
    np.savez_compressed(dest/'model.npz', rows=rows, units=units, cells=cells, tensor=tensor,
                        mean=norm.mean, scale=norm.scale, center=model.center_, **scores,
                        **{'decoder_'+k:v for k,v in model.decoders_.items()},
                        **{'encoder_'+k:v for k,v in model.encoders_.items()})
    metrics, marginals = [], []
    balance_issue = ''
    for balanced in (False, True):
        if balanced:
            try:
                training_qc(x, labels, rows, units, 'dpca', balanced=True)
            except ValueError as exc:
                balance_issue = str(exc)
                continue
        per_marg, folds, _, _ = nested_cv(x, labels, rows, balanced=balanced, collect_details=False)
        metrics.extend(dict(balanced=balanced, **r) for r in folds)
        marginals.extend(dict(balanced=balanced, **r) for r in per_marg)
    folds = pd.DataFrame(metrics)
    folds.to_csv(dest/'folds.csv', index=False)
    pd.DataFrame(marginals).to_csv(dest/'cv_marginals.csv', index=False)
    f = folds[~folds.balanced]
    b = folds[folds.balanced]
    return dict(regularizer=lam, template_r2=1-f.template_sse.sum()/f.baseline_ss.sum(),
                balanced_r2=1-b.template_sse.sum()/b.baseline_ss.sum() if len(b) else np.nan,
                balanced_issue=balance_issue,
                fold_min=f.template_r2.min(), fold_max=f.template_r2.max(),
                **{r['marginalization']:r['target_variance_fraction'] for r in variance})


def forecast(counts, behavior, rows, dest):
    """Walk forward. Use only earlier behavior for both supervised axes and readouts."""
    folds, scores = [], []
    for fold, _, test, _, test_mask in blocked_partitions(rows, len(behavior)):
        train_mask = np.arange(len(behavior)) < rows[test].min() - 5
        train = np.flatnonzero(train_mask[rows] & behavior.forecast_eligible.to_numpy()[rows])
        test = test[behavior.forecast_eligible.to_numpy()[rows[test]]]
        state = dict(fold=fold, n_train=len(train), n_test=len(test))
        if not len(train) or not len(test):
            folds.append(dict(**state, reason='no certified prior training or test window'))
            continue
        check_split(rows[train], rows[test], behavior.navigation_s.to_numpy(), behavior.feedback_s.to_numpy()+.6)
        tr = phase_behavior(behavior, train_mask).iloc[rows[train]]
        te = phase_behavior(behavior, test_mask).iloc[rows[test]]
        try:
            axis = fit_tdr(counts[train], tr)
            a = (tr.reward == 0) & tr.switch_next.notna()
            b = (te.reward == 0) & te.switch_next.notna()
            yt, yv = tr.switch_next[a].to_numpy(), te.switch_next[b].to_numpy()
            require(len(np.unique(yt)) == 2 and yt.sum() >= 10 and len(yv) > 0,
                    'insufficient training switch classes or no scored trials')
            fields = ['choice_recorded','choice_actor','player','captured_tokens']
            cov_t, cov_v = tr.loc[a,fields].to_numpy(), te.loc[b,fields].to_numpy()
            se_t, se_v = axis.project(counts[train][a])[:,2:3], axis.project(counts[test][b])[:,2:3]
            pred = pd.DataFrame({'row': rows[test][b], 'fold': fold, 'switch': yv})
            for name, u, v in [('se',se_t,se_v),('behavior',cov_t,cov_v),
                               ('combined',np.c_[cov_t,se_t],np.c_[cov_v,se_v])]:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
                pred[name] = clf.fit(u, yt).predict_proba(v)[:,1]
            scores.append(pred)
            folds.append(dict(**state, reason='complete', last_train_row=rows[train].max(),
                              first_test_row=rows[test].min()))
        except ValueError as exc:
            folds.append(dict(**state, reason=str(exc)))
    pd.DataFrame(folds).to_csv(dest/'forecast_folds.csv', index=False)
    if not scores:
        return dict(forecast_folds=0, forecast_n=0)
    pred = pd.concat(scores, ignore_index=True)
    pred.to_csv(dest/'forecasts.csv', index=False)
    auc = {tag+'_auc':roc_auc_score(pred.switch, pred[tag]) if pred.switch.nunique() == 2 else np.nan for tag in ['se','behavior','combined']}
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(200):
        sample = pred.iloc[block_bootstrap_indices(pred.row, rng)]
        if sample.switch.nunique() == 2:
            diffs.append(roc_auc_score(sample.switch,sample.combined)-roc_auc_score(sample.switch,sample.behavior))
    lo, hi = np.quantile(diffs,[.025,.975]) if diffs else (np.nan,np.nan)
    return dict(forecast_folds=len(scores), forecast_n=len(pred), **auc,
                incremental_auc=auc['combined_auc']-auc['behavior_auc'], auc_low=lo, auc_high=hi,
                brier_improvement=brier_score_loss(pred.switch,pred.behavior)-brier_score_loss(pred.switch,pred.combined))


def session_tdr(counts, behavior, rows, units, dest):
    selected = behavior.iloc[rows]
    model = fit_tdr(counts, selected)
    display = gram_embedding(model.axes)
    require(np.allclose(display.T @ display, model.axes.T @ model.axes), 'Geometry changed in display embedding')
    summary, angles, _, failures, _ = contrast_bootstrap({'selected':counts}, selected, seed=SEED)
    summary.to_csv(dest/'angles.csv', index=False)
    angles.to_csv(dest/'bootstrap.csv.gz', index=False)
    failures.to_csv(dest/'resampling_failures.csv', index=False)
    np.savez_compressed(dest/'model.npz', rows=rows, units=units, axes=model.axes,
                        display=display, mean=model.mean, scale=model.scale)
    cv = []
    for fold, train, test, allow, _ in blocked_partitions(rows, len(behavior)):
        try:
            fit = fit_tdr(counts[train], phase_behavior(behavior,allow).iloc[rows[train]])
            cv.append(dict(fold=fold, n_train=len(train), n_test=len(test), status='complete',
                           **fit.angles(), delta_degrees=angular_contrast(fit.angles())))
        except ValueError as exc:
            cv.append(dict(fold=fold, status=str(exc)))
    pd.DataFrame(cv).to_csv(dest/'geometry_folds.csv', index=False)
    return dict(**model.angles(), delta_degrees=angular_contrast(model.angles()),
                **forecast(counts, behavior, rows, dest))


def fit_one(task):
    session, methods = task
    base = OUT/'validation'/session
    audit = pd.read_csv(base/'audit.csv').iloc[0]
    behavior = pd.read_csv(base/'behavior.csv.gz')
    units = pd.read_csv(base/'units.csv')
    records = []
    with np.load(base/'features.npz') as z:
        for pop in ('good','good_mua'):
            cols = np.flatnonzero(units.quality.eq('good') | (pop == 'good_mua'))
            unit_ids = units.unit_id.to_numpy()[cols]
            windows = {}
            for e in ('navigation','feedback'):
                keep = z[e+'_valid'][:,cols].all(1)
                windows[e] = z[e+'_rows'][keep], z[e+'_counts'][keep][:,:,cols]
            for method in methods:
                destination = OUT/method/session/pop
                destination.parent.mkdir(parents=True, exist_ok=True)
                fb, fc = windows['feedback']
                if method == 'pca':
                    nav, nc = windows['navigation']
                    rows, ix, iy = np.intersect1d(nav, fb, return_indices=True)
                    x = np.concatenate([nc[ix],fc[iy]], axis=1)*10.
                else:
                    rows, x = fb, fc*10.
                labels = behavior.iloc[rows][['player','reward']].to_numpy(int)
                cell = {(r,o):int((labels == [r,o]).all(1).sum()) for r in (1,0) for o in (1,0)}
                record = dict(session=session, subject=audit.subject, date=audit.date, population=pop, method=method,
                              n_trials=len(rows), n_units=len(cols), actor_reward=cell[1,1], actor_no_reward=cell[1,0],
                              observer_reward=cell[0,1], observer_no_reward=cell[0,0])
                # Publish a complete model or an explicit QC status, never partial model files.
                with TemporaryDirectory(dir=destination.parent) as temporary:
                    dest = Path(temporary)/'current'
                    dest.mkdir()
                    try:
                        require(pd.notna(audit.recording_start_s), 'Unknown recording coverage')
                        require(len(cols) >= MIN_UNITS[method], f'Requires at least {MIN_UNITS[method]} units')
                        require(min(cell.values()) >= MIN_CONDITION, f'Requires {MIN_CONDITION} trials per role/outcome cell')
                        for train,test in trial_splits(labels,rows):
                            check_split(rows[train],rows[test],behavior.navigation_s.to_numpy(),behavior.feedback_s.to_numpy()+.6)
                        if method in ('pca','dpca'):
                            training_qc(x, labels, rows, unit_ids, method)
                        if method == 'pca':
                            result = session_pca(x, labels, rows, unit_ids, dest)
                        elif method == 'dpca':
                            result = session_dpca(x, labels, rows, unit_ids, dest)
                        else:
                            require(pd.isna(audit.tdr_behavior_issue), str(audit.tdr_behavior_issue))
                            exact = z['tdr_counts'][z['feedback_valid'][:,cols].all(1)][:,cols]
                            require(np.array_equal(exact, fc.sum(1)), 'Feedback bin sums disagree with direct count')
                            result = session_tdr(exact, behavior, rows, unit_ids, dest)
                        pd.DataFrame([{**record, **result}]).to_csv(dest/'summary.csv',index=False)
                        record.update(status='eligible',reason='')
                    except ValueError as exc:
                        record.update(status='excluded',reason=str(exc))
                    if record['status'] == 'excluded':
                        dest.rename(Path(temporary)/'incomplete')
                        dest.mkdir()
                    (dest/'status.json').write_text(json.dumps({'status':record['status'], 'reason':record['reason']})+'\n')
                    if destination.exists():
                        destination.rename(Path(temporary)/'previous')
                    dest.rename(destination)
                records.append(record)
    return records
