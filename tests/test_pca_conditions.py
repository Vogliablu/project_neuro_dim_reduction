"""Scientific contracts for sensitivity, labels, and shared-condition PCA."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project_neuro.nwb_qc import load_session
from project_neuro.pca import PopulationPCA, participation_ratio
from project_neuro.pca_conditions import (condition_masks, project_condition_means,
                                          verify_condition_labels)
from project_neuro.spike_validation import feasible_starts, verify_simultaneous

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pca/Lalo_20230223"
NWB = ROOT / "data/raw/sub-Lalo_ses-20230223.nwb"


def test_participation_ratio_known_spectra_and_scale_invariance():
    assert participation_ratio([1, 1, 1]) == pytest.approx(3)
    assert participation_ratio([5, 0, 0]) == pytest.approx(1)
    assert participation_ratio([4, 1, 1]) == pytest.approx(2)
    assert participation_ratio([400, 100, 100]) == pytest.approx(2)
    for bad in [[], [0, 0], [-1, 2], [1, np.nan], [np.inf], [[1, 2]]]:
        with pytest.raises(ValueError):
            participation_ratio(bad)


def test_role_mapping_evidence_and_conditions_are_exhaustive():
    trials = pd.DataFrame({"player": [1, 0, 1, 0, 1], "reward": [0, 1, 1, 0, 1]})
    proof = verify_condition_labels(trials, ROOT / "data/reference/chen_2026")
    assert proof["player_to_role"] == {"0": "observer", "1": "actor"}
    assert proof["reward_to_outcome"] == {"0": "unrewarded", "1": "rewarded"}
    masks = condition_masks(trials)
    np.testing.assert_array_equal(masks["actor_rewarded"], [False, False, True, False, True])
    np.testing.assert_array_equal(sum(m.astype(int) for m in masks.values()), np.ones(5))
    for bad in [np.nan, 2, -1]:
        changed = trials.astype(float)
        changed.loc[0, "player"] = bad
        with pytest.raises(ValueError):
            condition_masks(changed)
    with pytest.raises(ValueError, match="zero trials"):
        condition_masks(trials.iloc[:3])


def test_all_condition_means_use_identical_normalization_and_axes():
    rng = np.random.default_rng(2026)
    trials = pd.DataFrame({"player": [1, 0, 1, 0, 1, 0, 1, 0], "reward": [0, 1, 1, 0, 0, 1, 1, 0]})
    rates = {"choice": rng.normal(2, 3, (8, 6, 3)), "fdbk": rng.normal(15, 4, (8, 6, 3))}
    fit = PopulationPCA.fit(np.concatenate([r.reshape(-1, 3) for r in rates.values()]))
    before = [v.copy() for v in [fit.mean_hz, fit.scale_hz, fit.model.components_]]
    curves = project_condition_means(rates, trials, fit)
    for epoch in rates:
        all_scores = fit.transform(rates[epoch])
        for cond, mask in condition_masks(trials).items():
            np.testing.assert_allclose(curves[epoch][cond], all_scores[mask].mean(0), atol=1e-12)
    for old, new in zip(before, [fit.mean_hz, fit.scale_hz, fit.model.components_]):
        np.testing.assert_array_equal(old, new)
    bad = {k: v.copy() for k, v in rates.items()}
    bad["choice"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        project_condition_means(bad, trials, fit)
    with pytest.raises(ValueError, match="rows must match"):
        project_condition_means({"choice": rates["choice"][:-1]}, trials, fit)


def test_touching_exclusive_boundary_is_not_a_shared_event():
    # Same adjusted timestamp, opposite bin assignments; no nonempty interval.
    spikes = [np.array([1.]), np.array([1.])]
    a, b = np.array([0, 1]), np.array([1, 0])
    ia, ib = feasible_starts(spikes[0], a, 1.), feasible_starts(spikes[1], b, 1.)
    assert ia[0][1] == ib[0][0] == 0
    activity = np.stack([a, b], axis=-1)[None]
    for columns in [np.array([0, 1]), np.array([1, 0])]:
        with pytest.raises(ValueError, match="Simultaneity unverified"):
            verify_simultaneous({"fdbk": activity}, spikes, np.array([0, 1]), np.array([0]), columns, 1., -3.)


@pytest.mark.skipif(not NWB.exists(), reason="Local real-data artifact regression")
def test_saved_condition_projections_identity_and_counts():
    assert (OUT / "condition_pca_models.npz").exists(), "Execute notebook 02 before artifact tests"
    arrays, trials, _, _, _ = load_session(NWB)
    archive = np.load(OUT / "condition_pca_models.npz")
    counts = pd.read_csv(OUT / "condition_counts.csv")
    curves = pd.read_csv(OUT / "condition_trajectories.csv")
    membership = pd.read_csv(OUT / "condition_trial_membership.csv")
    summary = pd.read_csv(OUT / "sensitivity_summary.csv").set_index("analysis")
    expected = {
        "coverage_98": {"actor_rewarded": 337, "actor_unrewarded": 174, "observer_rewarded": 341, "observer_unrewarded": 151},
        "coverage_90": {"actor_rewarded": 297, "actor_unrewarded": 157, "observer_rewarded": 296, "observer_unrewarded": 129},
    }
    for analysis in ["coverage_98", "coverage_90", "coverage_98_matched_trials"]:
        def get(key):
            return archive[f"{analysis}__{key}"]
        rows, cols = get("array_trial_rows"), get("array_columns")
        members = membership[membership.analysis == analysis].sort_values("array_trial_row")
        np.testing.assert_array_equal(members.array_trial_row, rows)
        np.testing.assert_array_equal(members.player, trials.iloc[rows].player)
        np.testing.assert_array_equal(members.reward, trials.iloc[rows].reward)
        np.testing.assert_array_equal(members.nwb_trial_id, trials.iloc[rows].id)
        cc = counts[counts.analysis == analysis].set_index("condition").n_trials.to_dict()
        assert cc == expected["coverage_90" if "matched" in analysis else analysis]
        assert sum(cc.values()) == len(rows)
        assert summary.loc[analysis, "participation_ratio"] == pytest.approx(participation_ratio(get("eigenvalues")))
        observations = np.concatenate([a[rows][:, :, cols].reshape(-1, len(cols)) / .1 for a in arrays.values()])
        np.testing.assert_allclose(get("mean_hz"), observations.mean(0), atol=1e-12)
        np.testing.assert_allclose(get("scale_hz"), observations.std(0), atol=1e-12)
        for epoch, array in arrays.items():
            rates = array[rows][:, :, cols] / .1
            assert np.isfinite(rates).all()
            for cond, mask in condition_masks(trials.iloc[rows]).items():
                mean = rates[mask].mean(0)
                manual = ((mean - get("mean_hz")) / get("scale_hz") - get("pca_center")) @ get("components").T
                actual = curves[(curves.analysis == analysis) & (curves.epoch == epoch) & (curves.condition == cond)]
                actual = actual.pivot(index="bin", columns="pc", values="score").to_numpy()
                np.testing.assert_allclose(actual, manual, atol=1e-12)
    np.testing.assert_array_equal(archive['coverage_90__array_trial_rows'], archive['coverage_98_matched_trials__array_trial_rows'])
    np.testing.assert_array_equal(archive['coverage_98__array_columns'], archive['coverage_98_matched_trials__array_columns'])
    assert not any(k.startswith("coverage_95__") for k in archive.files)


@pytest.mark.skipif(not NWB.exists(), reason="Local event reconstruction regression")
def test_saved_valid_events_reconstruct_all_retained_population_counts():
    arrays, _, _, spikes, _ = load_session(NWB)
    archive = np.load(OUT / "condition_pca_models.npz")
    for analysis, filename in [("coverage_98", "retained_event_validation.csv"),
                               ("coverage_90", "retained_event_validation_coverage_90.csv")]:
        events = pd.read_csv(OUT / filename)
        cols = archive[f"{analysis}__array_columns"]
        raw_rows = archive[f"{analysis}__nwb_spike_rows"]
        expected_rows = archive[f"{analysis}__array_trial_rows"]
        assert len(events) == 2 * len(expected_rows)
        for epoch in ("choice", "fdbk"):
            np.testing.assert_array_equal(events.loc[events.epoch == epoch, "trial_row"], expected_rows)
        assert (events.window_start_high_seconds > events.window_start_low_seconds).all()
        for v in events.itertuples():
            mid = (v.window_start_low_seconds + v.window_start_high_seconds) / 2
            for col, raw_row in zip(cols, raw_rows):
                got = np.diff(np.searchsorted(spikes[raw_row], mid + np.arange(61) * .1, side="left"))
                np.testing.assert_array_equal(got, arrays[v.epoch][v.trial_row, :, col])


def test_saved_95_failure_is_localized_and_remains_blocked():
    report = json.loads((OUT / "alignment_failure_95.json").read_text())
    assert report["status"] == "blocked"
    f, = report["failed_trial_epochs"]
    assert (f["epoch"], f["trial_row"], f["lower_column"], f["upper_column"]) == ("fdbk", 686, 6, 2)
    assert f["intersection_width_seconds"] == 0
    assert f["lower_adjusted_lattice_tick"] == f["upper_adjusted_lattice_tick"]
    numerical = pd.read_csv(OUT / "alignment_failure_95_float_tests.csv")
    assert len(numerical) == 41 and (numerical.n_mismatching_columns > 0).all()
