"""Canonical dPCA algebra, trial-level CV, and saved real-data contracts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project_neuro.dpca import (DemixedPCA, TrialNormalizer, condition_tensor,
                                marginalize, MARGINALS)
from project_neuro.dpca_validation import (block_bootstrap_indices, nested_cv,
                                           restricted_shuffle, trial_splits)
from project_neuro.dpca_workflow import select_time_bins

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/dpca/Lalo_20230223"


def synthetic(seed=1, n=160):
    rng = np.random.default_rng(seed)
    labels = np.tile([[1, 1], [1, 0], [0, 1], [0, 0]], (n // 4, 1))
    t = np.linspace(-1, 1, 6)
    rates = rng.normal(10, .5, (n, 6, 5))
    rates[:, :, 0] += 3 * labels[:, 0, None]
    rates[:, :, 1] += 3 * labels[:, 1, None]
    rates[:, :, 2] += 2 * t
    rates[:, :, 3] += 2 * labels[:, 0, None] * t
    rates[:, :, 4] += 2 * labels[:, 1, None] * t
    return rates, labels, np.arange(n)


def test_dpca_anova_exact_reconstruction_and_orthogonal_variance():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(6, 2, 2, 7))
    terms = marginalize(x)
    assert set(terms) == set(MARGINALS) | {"grand"}
    np.testing.assert_allclose(sum(terms.values()), x, atol=1e-12)
    assert sum(np.sum(v ** 2) for v in terms.values()) == pytest.approx(np.sum(x ** 2))
    for m, value in terms.items():
        if m != "grand":
            for factor, axis in [("role", 1), ("outcome", 2), ("time", 3)]:
                if factor in m:
                    np.testing.assert_allclose(value.mean(axis), 0, atol=1e-12)


def test_dpca_regularized_solution_matches_canonical_augmented_design():
    rng = np.random.default_rng(4)
    tensor = rng.normal(size=(7, 2, 2, 6))
    model = DemixedPCA(regularizer=.1).fit(tensor)
    x = (tensor - tensor.mean((1, 2, 3), keepdims=True)).reshape(7, -1)
    augmented = np.concatenate([x, np.sqrt(model.gamma_) * np.eye(7)], axis=1)
    for name, target in marginalize(tensor).items():
        if name == "grand":
            continue
        target_aug = np.concatenate([target.reshape(7, -1), np.zeros((7, 7))], axis=1)
        c_ref = target_aug @ np.linalg.pinv(augmented)
        f, _, _ = np.linalg.svd(c_ref @ augmented, full_matrices=False)
        k = model.ranks_[name]
        regression_ref = f[:, :k] @ f[:, :k].T @ c_ref
        np.testing.assert_allclose(model.encoders_[name] @ model.decoders_[name], regression_ref, atol=1e-10)
        np.testing.assert_allclose(model.encoders_[name].T @ model.encoders_[name], np.eye(k), atol=1e-12)
    strong = DemixedPCA(regularizer=10).fit(tensor)
    assert sum(np.linalg.norm(d) for d in strong.decoders_.values()) < sum(np.linalg.norm(d) for d in model.decoders_.values())
    for bad in [-1, np.nan]:
        with pytest.raises(ValueError):
            DemixedPCA(bad).fit(tensor)


def test_dpca_full_rank_reconstruction_intercept_and_saved_residual_identity():
    x = np.random.default_rng(9).normal(size=(5, 2, 2, 6)) + 20
    fit = DemixedPCA(0., n_components=5).fit(x)
    np.testing.assert_allclose(fit.reconstruct(x), x, atol=1e-10)
    low = DemixedPCA(.1, n_components=1).fit(x)
    scores = low.transform(x)
    direct = low.center_.copy() + sum((low.encoders_[m] @ z.reshape(len(z), -1)).reshape(x.shape) for m, z in scores.items())
    np.testing.assert_allclose(low.reconstruct(x), direct)
    residual = x - direct
    np.testing.assert_allclose(direct + residual, x, atol=1e-12)
    with pytest.raises(ValueError):
        low.transform(x[:, :, :, :-1])


def test_dpca_condition_tensor_order_counts_and_no_missing_imputation():
    rates, labels, _ = synthetic()
    tensor, counts = condition_tensor(rates, labels)
    np.testing.assert_array_equal(counts, np.full((2, 2), 40))
    np.testing.assert_allclose(tensor[:, 0, 0], rates[(labels[:, 0] == 1) & (labels[:, 1] == 1)].mean(0).T)
    rates[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        condition_tensor(rates, labels)
    with pytest.raises(ValueError):
        TrialNormalizer.fit(rates)


def test_dpca_time_window_uses_left_edges_and_correct_centers():
    meta = {"event_timestamps": (-3 + .1 * np.arange(60)).tolist(), "first_bin_seconds": -3., "bin_width_seconds": .1}
    idx, centers = select_time_bins(meta, 0, .6)
    np.testing.assert_array_equal(idx, [30, 31, 32, 33, 34, 35])
    np.testing.assert_allclose(centers, [.05, .15, .25, .35, .45, .55])
    with pytest.raises(ValueError):
        select_time_bins(meta, 0, .55)


def test_dpca_nested_cv_never_tunes_or_normalizes_on_outer_test_trials():
    rates, labels, ids = synthetic(n=120)
    _, metrics, tuning, ledger = nested_cv(rates, labels, ids, grid=(0, .1, 1))
    outer = trial_splits(labels, ids)
    changed = rates.copy()
    changed[outer[0][1]] += 1000
    _, metrics_changed, tuning_changed, _ = nested_cv(changed, labels, ids, grid=(0, .1, 1))
    assert metrics[0]["regularizer"] == metrics_changed[0]["regularizer"]
    before = [r["prediction_sse"] for r in tuning if r["outer_fold"] == 0]
    after = [r["prediction_sse"] for r in tuning_changed if r["outer_fold"] == 0]
    np.testing.assert_array_equal(before, after)
    assert metrics[0]["template_sse"] != metrics_changed[0]["template_sse"]
    for fold, (train, test) in enumerate(outer):
        assert min(abs(ids[train, None] - ids[test]).ravel()) > 5
        for r in ledger:
            if r["outer_fold"] == fold and r["inner_fold"] >= 0:
                assert r["trial_id"] in ids[train] and r["trial_id"] not in ids[test]


def test_dpca_resampling_keeps_trial_population_and_time_together():
    rates, labels, ids = synthetic()
    rng = np.random.default_rng(3)
    ix = block_bootstrap_indices(ids, rng)
    multiplicity = np.bincount(ix, minlength=len(ids))
    for block in np.unique(ids // 10):
        assert len(np.unique(multiplicity[ids // 10 == block])) == 1
    np.testing.assert_array_equal(rates[ix][0], rates[ix[0]])
    strata = labels[:, 1].copy()
    y = restricted_shuffle(labels, strata, 0, rng)
    np.testing.assert_array_equal(y[:, 1], labels[:, 1])
    for other in [0, 1]:
        assert sorted(y[y[:, 1] == other, 0]) == sorted(labels[labels[:, 1] == other, 0])
    assert np.any(y[:, 0] != labels[:, 0])
    with pytest.raises(ValueError):
        restricted_shuffle(labels, np.zeros(len(ids)), 0, rng)


def test_saved_dpca_models_reconstruct_and_preserve_original_trials():
    assert (OUT / "demixed_models.npz").exists(), "Execute dPCA notebook before artifact tests"
    archive = np.load(OUT / "demixed_models.npz")
    retained = pd.read_csv(OUT / "retained_trials.csv").array_trial_row.to_numpy()
    assert len(retained) == 879 and len(np.unique(retained)) == 879
    for name in ("feedback_13", "feedback_7", "choice_13", "choice_7"):
        def get(key):
            return archive[f"{name}__{key}"]
        np.testing.assert_array_equal(get("trial_rows"), retained)
        tensor = get("condition_means_standardized")
        centered = tensor - get("grand_standardized")
        direct = get("grand_standardized").copy()
        components = []
        for m in MARGINALS:
            f, d = get(f"encoder__{m}"), get(f"decoder__{m}")
            z = (d @ centered.reshape(len(centered), -1)).reshape((len(d),) + centered.shape[1:])
            np.testing.assert_allclose(z, get(f"scores__{m}"), atol=1e-10)
            components.append((f @ z.reshape(len(z), -1)).reshape(tensor.shape))
        direct = direct + sum(components)
        np.testing.assert_allclose(direct, get("reconstruction_standardized"), atol=1e-10)
        np.testing.assert_allclose(direct + get("residual_standardized"), tensor, atol=1e-10)
        hz = tensor * get("sd_hz")[:, None, None, None] + get("mean_hz")[:, None, None, None]
        np.testing.assert_allclose(hz, get("condition_means_hz"), atol=1e-10)
    bins = pd.read_csv(OUT / "time_bins.csv")
    np.testing.assert_array_equal(bins[bins.epoch == "feedback"].array_bin_index, np.arange(30, 36))
    counts = pd.read_csv(OUT / "condition_counts.csv")
    assert counts.n_trials.tolist() == [297, 157, 296, 129]


def test_saved_dpca_crossvalidation_and_negative_controls():
    status = json.loads((OUT / "run_status.json").read_text())
    assert status["status"] == "complete" and status["n_sessions"] == 1
    assert status["coverage_95_status"] == "blocked"
    ledger = pd.read_csv(OUT / "cv_trial_ledger.csv")
    for _, d in ledger.groupby(["analysis", "cv_method", "outer_fold"]):
        test = set(d.loc[d.phase == "test", "trial_id"])
        train = set(d.loc[d.phase == "train", "trial_id"])
        assert not test.intersection(train)
        inner = d[d.inner_fold >= 0]
        assert set(inner.trial_id).issubset(train)
        assert not set(inner.trial_id).intersection(test)
        for _, i in inner.groupby("inner_fold"):
            assert not set(i.loc[i.phase == "inner_train", "trial_id"]).intersection(i.loc[i.phase == "inner_validation", "trial_id"])
    nulls = pd.read_csv(OUT / "restricted_shuffle_scores.csv")
    assert nulls.groupby(["analysis", "family"]).size().eq(100).all()
    assert len(nulls) == 400
    assert np.isfinite(nulls.template_prediction_r2).all()
    boot = pd.read_csv(OUT / "bootstrap_marginals.csv")
    assert boot.groupby("analysis").replicate.nunique().eq(100).all()
    diag = pd.read_csv(OUT / "marginal_variance.csv")
    np.testing.assert_allclose(diag.groupby("analysis").target_variance_fraction.sum(), 1, atol=1e-10)
