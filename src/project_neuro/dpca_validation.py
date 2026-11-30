"""Trial-wise nested validation and resampling for a single-session dPCA."""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from .dpca import DemixedPCA, TrialNormalizer, condition_tensor, marginalize, MARGINALS


DEFAULT_GRID = (0., .001, .01, .1, 1., 10.)
FAMILIES = {"role": ("role", "role_time"), "outcome": ("outcome", "outcome_time")}


def trial_splits(labels, trial_ids, n_splits=5, method="blocked", seed=2026, purge=5):
    y, ids = np.asarray(labels), np.asarray(trial_ids)
    if len(np.unique(ids)) != len(ids) or len(y) != len(ids):
        raise ValueError("Unique trial identities required for CV")
    if method == "blocked":
        splits = []
        for test in np.array_split(np.argsort(ids), n_splits):
            train = np.flatnonzero((ids < ids[test].min() - purge) | (ids > ids[test].max() + purge))
            splits.append((train, test))
    elif method == "stratified":
        splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(ids, y[:, 0] * 2 + y[:, 1]))
    else:
        raise ValueError("Unknown fold method")
    for train, test in splits:
        if not len(train) or not len(test) or np.intersect1d(ids[train], ids[test]).size:
            raise ValueError("Invalid train/test identities")
        for ix in (train, test):
            if len(np.unique(y[ix, 0] * 2 + y[ix, 1])) != 4:
                raise ValueError("A CV fold has an empty condition cell")
    return splits


def fit_trials(rates, labels, regularizer):
    normalizer = TrialNormalizer.fit(rates)
    tensor, counts = condition_tensor(normalizer.transform(rates), labels)
    model = DemixedPCA(regularizer=regularizer).fit(tensor)
    return normalizer, model, tensor, counts


def evaluate(normalizer, model, train_tensor, test_rates, test_labels):
    """Separate template prediction from projection of held-out neural activity.

    Template scores never use held-out neural activity as a predictor. Projected
    reconstruction scores do; they describe a held-out representation, not
    forecasting or independent neural decoding.
    """
    test, counts = condition_tensor(normalizer.transform(test_rates), test_labels)
    target = marginalize(model.centered(test))
    template = model.reconstruct_marginals(train_tensor)
    projected = model.reconstruct_marginals(test)
    rows = []
    for m in MARGINALS:
        denom = float(np.sum(target[m] ** 2))
        rows.append({"marginalization": m, "target_ss": denom,
                     "prediction_sse": float(np.sum((target[m] - template[m]) ** 2)),
                     "projection_sse": float(np.sum((target[m] - projected[m]) ** 2))})
    total_target = model.centered(test)
    baseline_ss = float(np.sum(total_target ** 2))
    metrics = {"baseline_ss": baseline_ss,
               "template_sse": float(np.sum((total_target - sum(template.values())) ** 2)),
               "projected_sse": float(np.sum((total_target - sum(projected.values())) ** 2)),
               "hz_template_rmse": float(np.sqrt(np.mean(((total_target - sum(template.values())) * normalizer.scale[:, None, None, None]) ** 2))),
               "min_test_cell": int(counts.min())}
    return rows, metrics


def select_regularizer(rates, labels, trial_ids, grid=DEFAULT_GRID, inner_folds=3):
    """Only arguments passed here are eligible training trials; no outer test."""
    splits = trial_splits(labels, trial_ids, inner_folds, method="blocked")
    records = []
    for lam in grid:
        error = 0.
        for fold, (tr, va) in enumerate(splits):
            norm, model, tensor, _ = fit_trials(rates[tr], labels[tr], lam)
            rows, _ = evaluate(norm, model, tensor, rates[va], labels[va])
            loss = sum(r["prediction_sse"] for r in rows)
            error += loss
            records.append({"regularizer": float(lam), "inner_fold": fold,
                            "prediction_sse": loss, "n_train": len(tr), "n_validation": len(va)})
        # Different folds have fixed dimensions and train-only scales. Sum loss
        # over folds, rather than selecting on a held-out test score.
    totals = {lam: sum(r["prediction_sse"] for r in records if r["regularizer"] == lam) for lam in grid}
    chosen = min(grid, key=lambda lam: (totals[lam], -lam))
    return float(chosen), records, splits


def balance_indices(labels, indices, rng):
    indices = np.asarray(indices)
    cells = [indices[(labels[indices, 0] == r) & (labels[indices, 1] == o)] for r in (1, 0) for o in (1, 0)]
    n = min(map(len, cells))
    if n < 3:
        raise ValueError("Insufficient trials for balanced sensitivity")
    return np.sort(np.concatenate([rng.choice(c, n, replace=False) for c in cells]))


def nested_cv(rates, labels, trial_ids, method="blocked", balanced=False, grid=DEFAULT_GRID, seed=2026, collect_details=True):
    folds = trial_splits(labels, trial_ids, method=method, seed=seed)
    marg_rows, metrics, tuning, ledger = [], [], [], []
    for fold, (train, test) in enumerate(folds):
        if balanced:
            rng = np.random.default_rng(seed + fold)
            train, test = balance_indices(labels, train, rng), balance_indices(labels, test, rng)
        lam, scores, inner = select_regularizer(rates[train], labels[train], trial_ids[train], grid=grid)
        norm, model, tensor, _ = fit_trials(rates[train], labels[train], lam)
        rows, total = evaluate(norm, model, tensor, rates[test], labels[test])
        marg_rows.extend({**r, "fold": fold, "regularizer": lam} for r in rows)
        metrics.append({**total, "fold": fold, "regularizer": lam, "n_train": len(train), "n_test": len(test),
                        "template_r2": 1 - total["template_sse"] / total["baseline_ss"],
                        "projected_r2": 1 - total["projected_sse"] / total["baseline_ss"]})
        if not collect_details:
            continue
        tuning.extend({**s, "outer_fold": fold} for s in scores)
        for phase, indices in (("train", train), ("test", test)):
            ledger.extend({"outer_fold": fold, "inner_fold": -1, "phase": phase, "trial_id": int(trial_ids[i])} for i in indices)
        for infold, (itr, iva) in enumerate(inner):
            for phase, indices in (("inner_train", train[itr]), ("inner_validation", train[iva])):
                ledger.extend({"outer_fold": fold, "inner_fold": infold, "phase": phase, "trial_id": int(trial_ids[i])} for i in indices)
    return marg_rows, metrics, tuning, ledger


def block_bootstrap_indices(trial_ids, rng, block_width=10):
    """Resample intact contiguous original-trial blocks, preserving all neurons/time."""
    groups = np.asarray(trial_ids) // block_width
    unique = np.unique(groups)
    draws = rng.choice(unique, len(unique), replace=True)
    return np.concatenate([np.flatnonzero(groups == g) for g in draws])


def restricted_shuffle(labels, strata, factor, rng):
    """Intact trial-label shuffle; labels of the OTHER factor stay fixed.

    Strata must include that other factor, local trial-order block, and chosen
    nuisance bins. This is a conditional-exchangeability negative control,
    not a randomized experiment or a guaranteed valid observational p-value.
    """
    y = np.asarray(labels).copy()
    s = np.asarray(strata)
    if len(s) != len(y) or factor not in (0, 1):
        raise ValueError("Invalid shuffle strata/factor")
    for group in np.unique(s):
        ix = np.flatnonzero(s == group)
        if len(np.unique(y[ix, 1 - factor])) > 1:
            raise ValueError("Shuffle strata must preserve the other factor")
        y[ix, factor] = rng.permutation(y[ix, factor])
    return y


def family_score(marginal_rows, family):
    rows = [r for r in marginal_rows if r["marginalization"] in FAMILIES[family]]
    target = sum(r["target_ss"] for r in rows)
    return 1 - sum(r["prediction_sse"] for r in rows) / target if target > 1e-20 else np.nan
