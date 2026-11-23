"""Numerical contracts and real-file regressions for the audited PCA workflow."""
from pathlib import Path
import json

import h5py
import numpy as np
import pytest

from project_neuro.nwb_qc import (load_session, missingness, retention_table,
                                   select_complete, validate_candidate_shape)
from project_neuro.pca import PopulationPCA, counts_to_hz
from project_neuro.spike_validation import feasible_starts, verify_simultaneous

ROOT = Path(__file__).resolve().parents[1]
NWB = ROOT / "data/raw/sub-Lalo_ses-20230223.nwb"


def test_rate_conversion_preserves_unknown_and_zero():
    x = np.array([0., 1., 3., np.nan])
    np.testing.assert_allclose(counts_to_hz(x, .1), [0., 10., 30., np.nan], equal_nan=True)
    np.testing.assert_allclose(x, [0., 1., 3., np.nan], equal_nan=True)
    for invalid in [0., -.1, np.nan, np.inf]:
        with pytest.raises(ValueError):
            counts_to_hz(x, invalid)
    for invalid in [[1.5], [-1], [np.inf]]:
        with pytest.raises(ValueError):
            counts_to_hz(invalid, .1)


def test_shape_and_epoch_consistency():
    x = np.ones((5, 3, 2))
    validate_candidate_shape({"choice": x, "fdbk": x}, 5, np.arange(3))
    with pytest.raises(ValueError):
        validate_candidate_shape({"choice": x.transpose(2, 0, 1)}, 5, np.arange(3))
    with pytest.raises(ValueError):
        validate_candidate_shape({"choice": x, "fdbk": x[:3]}, 5, np.arange(3))


def test_complete_case_rule_is_joint_across_epochs_bins_and_neurons():
    x = np.ones((4, 3, 2))
    y = x.copy()
    x[0, :, 1] = np.nan
    y[1, 1, 0] = np.nan
    rows, cols = select_complete({"choice": x, "fdbk": y}, .7)
    np.testing.assert_array_equal(cols, [0, 1])
    np.testing.assert_array_equal(rows, [2, 3])
    summary, *_ = missingness({"choice": x, "fdbk": y})
    assert summary["fdbk"]["partial_trial_column_timecourses"] == 1
    assert not summary["choice_fdbk_masks_identical"]
    rows, cols = select_complete({"choice": np.full_like(x, np.nan), "fdbk": y}, .98)
    assert len(rows) == len(cols) == 0


def test_pca_shared_projection_reconstruction_and_out_of_sample_centering():
    rng = np.random.default_rng(17)
    training = rng.normal(size=(150, 4)) * [2, 4, 6, 8] + [5, 10, 15, 20]
    held_out = rng.normal(size=(3, 8, 4)) * 3 + 100
    fitted = PopulationPCA.fit(training)
    mean_before, scale_before = fitted.mean_hz.copy(), fitted.scale_hz.copy()
    z = fitted.transform(held_out)
    manual = (((held_out - mean_before) / scale_before) - fitted.model.mean_) @ fitted.model.components_.T
    np.testing.assert_allclose(z, manual)
    np.testing.assert_allclose(fitted.inverse_transform(z), held_out, atol=1e-12)
    np.testing.assert_array_equal(mean_before, fitted.mean_hz)
    np.testing.assert_array_equal(scale_before, fitted.scale_hz)
    # The linear/affine transform commutes with averaging over trials.
    np.testing.assert_allclose(z.mean(axis=0), fitted.transform(held_out.mean(axis=0)), atol=1e-12)
    assert not np.allclose(z.mean(axis=(0, 1)), 0)  # no refitting on held-out epoch
    np.testing.assert_allclose(fitted.model.components_ @ fitted.model.components_.T, np.eye(4), atol=1e-12)
    assert np.isclose(fitted.model.explained_variance_ratio_.sum(), 1.)


def test_pca_rejects_missing_inf_wrong_neuron_count_and_constant_features():
    x = np.arange(20.).reshape(10, 2)
    fit = PopulationPCA.fit(x)
    for value in [np.nan, np.inf]:
        bad = x.copy()
        bad[0, 0] = value
        with pytest.raises(ValueError):
            PopulationPCA.fit(bad)
        with pytest.raises(ValueError):
            fit.transform(bad)
    with pytest.raises(ValueError):
        fit.transform(np.ones((3, 4)))
    with pytest.raises(ValueError):
        PopulationPCA.fit(np.ones((10, 2)))


def test_fingerprint_arbitrary_offset_and_exact_count_reproduction():
    spikes = np.array([.21, .31, .34, .48, .65, .91, 1.22])
    start, dt = .205, .1
    counts = np.diff(np.searchsorted(spikes, start + np.arange(6) * dt, side="left"))
    intervals = feasible_starts(spikes, counts, dt)
    assert any(lo < start <= hi for lo, hi in intervals)
    for lo, hi in intervals:
        mid = (lo + hi) / 2
        got = np.diff(np.searchsorted(spikes, mid + np.arange(6) * dt, side="left"))
        np.testing.assert_array_equal(got, counts)


def test_simultaneity_gate_rejects_incompatible_trial_alignment():
    rng = np.random.default_rng(101)
    s0 = np.sort(rng.uniform(0, 20, 300))
    s1 = np.sort(rng.uniform(0, 20, 250))
    dt = .1
    edges = np.arange(61) * dt
    a = np.stack([np.diff(np.searchsorted(s0, 2 + edges)), np.diff(np.searchsorted(s1, 2 + edges))], axis=1)[None]
    valid = verify_simultaneous({"choice": a}, [s0, s1], np.array([0, 1]), np.array([0]), np.array([0, 1]), dt, -3.)
    assert len(valid) == 1
    bad = a.copy()
    bad[0, :, 1] = np.diff(np.searchsorted(s1, 12 + edges))
    with pytest.raises(ValueError, match="Simultaneity unverified"):
        verify_simultaneous({"choice": bad}, [s0, s1], np.array([0, 1]), np.array([0]), np.array([0, 1]), dt, -3.)


@pytest.mark.skipif(not NWB.exists(), reason="Optional local NWB integration regression")
def test_real_session_missingness_and_retention():
    arrays, trials, units, spikes, schema = load_session(NWB)
    validate_candidate_shape(arrays, len(trials), np.arange(60))
    assert len(units) == 52 and len(trials) == 1022
    summary, *_ = missingness(arrays)
    assert summary["choice_fdbk_masks_identical"]
    assert summary["choice"]["nan_count"] == 409800
    assert summary["choice"]["partial_trial_column_timecourses"] == 0
    np.testing.assert_array_equal(summary["choice"]["fully_missing_trial_rows"], np.arange(1003, 1022))
    rr, cc = select_complete(arrays, .98)
    np.testing.assert_array_equal(cc, [0, 2, 12, 13, 18, 21, 27])
    np.testing.assert_array_equal(rr, np.arange(1003))
    assert np.isfinite(arrays["choice"][rr][:, :, cc]).all()
    table = retention_table(arrays).set_index("minimum_column_coverage")
    assert table.loc[.95, "n_complete_joint_trials"] == 952
    assert table.loc[.9, "n_complete_joint_trials"] == 879
    assert table.loc[0., "n_complete_joint_trials"] == 0


def test_saved_model_reproduces_scores_and_trajectories():
    out = ROOT / "results/pca/Lalo_20230223"
    if not (out / "pca_model.npz").exists():
        pytest.skip("Run the audited workflow before saved-artifact integration test")
    status = json.loads((out / "run_status.json").read_text())
    assert status["status"] == "complete" and status["n_event_checks"] == 2006
    model = np.load(out / "pca_model.npz")
    rates = np.load(out / "retained_rates_hz.npz")
    scores = np.load(out / "pca_trial_scores.npz")
    for epoch in ["choice", "fdbk"]:
        x = rates[epoch]
        assert x.shape == (1003, 60, 7) and np.isfinite(x).all()
        expected = ((x - model["mean_hz"]) / model["scale_hz"] - model["pca_center"]) @ model["components"].T
        np.testing.assert_allclose(scores[epoch], expected, atol=1e-12)
        reconstructed = (scores[epoch] @ model["components"] + model["pca_center"]) * model["scale_hz"] + model["mean_hz"]
        np.testing.assert_allclose(reconstructed, x, atol=1e-10)
    with h5py.File(NWB) as f:
        rows = rates["array_trial_rows"]
        cols = rates["array_columns"]
        expected_hz = f["processing/ecephys/choice/data"][:][rows][:, :, cols] / .1
        np.testing.assert_array_equal(rates["choice"], expected_hz)
