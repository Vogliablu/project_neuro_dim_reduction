"""Exact trial QC, original-sequence targets, and immutable replication outputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project_neuro.alignment_diagnostics import intersect_intervals, column_intersections
from project_neuro.alignment_replication import protected_hashes
from project_neuro.trial_qc import quality_trial_selection, rebuild_qc_behavior
from project_neuro.tdr_behavior import phase_behavior, future_switch_targets, strict_histories, blocked_partitions
from project_neuro.tdr_workflow import classifier_covariates
from project_neuro.nwb_qc import load_session
from project_neuro.spike_validation import feasible_starts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/alignment_qc_replication"


def test_exact_common_start_never_rescues_zero_width_or_adds_a_tolerance():
    assert intersect_intervals([(0., 1.)], [(1., 2.)]) == []
    left = np.nextafter(1., 0.)
    assert intersect_intervals([(0., 1.)], [(left, 2.)]) == [(left, 1.)]
    assert column_intersections({0: [(0, 1), (3, 4)], 1: [(2, 3)], 2: [(-1, 5)]}, [0, 1, 2]) == []
    assert column_intersections({0: [], 1: [(0, 1)]}, [0, 1]) == []


def test_quality_selection_is_union_by_original_id_and_has_no_condition_inputs():
    candidate = np.arange(100, 200)
    failures = pd.DataFrame({"epoch": ["choice", "fdbk"], "trial_row": [143, 143]})
    retained, excluded = quality_trial_selection(candidate, failures)
    np.testing.assert_array_equal(excluded, [143])
    np.testing.assert_array_equal(retained, candidate[candidate != 143])
    assert 142 in retained and 144 in retained  # original time/identity not compressed
    with pytest.raises(ValueError):
        quality_trial_selection(candidate, pd.DataFrame({"trial_row": [143, 144]}))
    with pytest.raises(ValueError):
        quality_trial_selection(candidate, failures, maximum_fraction=.02)
    with pytest.raises(ValueError):
        quality_trial_selection(candidate, pd.DataFrame({"trial_row": [99]}))
    with pytest.raises(ValueError):
        quality_trial_selection(candidate, pd.DataFrame({"trial_row": [143.5]}))


def test_passing_trial_cannot_be_excluded_even_when_requested(monkeypatch, tmp_path):
    import project_neuro.session_analysis as module
    spec = next(s for s in module.session_specs(ROOT) if s.key == "Lalo_20230228")
    prior = ROOT / "results/multisession_validation/Lalo_20230228/audit"
    ids = pd.read_csv(prior / "population_identities.csv").query("population == 'coverage90'")
    mapping = np.full(42, -1, int)
    mapping[ids.array_column] = ids.nwb_spike_row
    fingerprints = pd.read_csv(prior / "spike_fingerprints.csv").drop(columns="session")
    # Mapping is not the contract under test here; the unchanged spike-count
    # verifier still checks the proposed passing observation against raw spikes.
    monkeypatch.setattr(module, "identify_columns", lambda *a, **k: (mapping, fingerprints.copy()))
    passing = int(pd.read_csv(OUT / spec.key / "audit/retained_trials.csv").array_trial_row.iloc[0])
    with pytest.raises(ValueError, match="Cannot exclude passing neural trial"):
        module.prepare_session(ROOT, spec, tmp_path, neural_exclusions=[passing])


def behavior_fixture():
    own = np.array([-1, -1, -1, 1, 1, -1, -1, 1])
    reward = np.array([1, 0, 0, 1, 0, 0, 1, 0])
    history, anchor = strict_histories(reward, own, own)
    target = future_switch_targets(own, own)
    b = pd.DataFrame({"array_trial_row": np.arange(len(own)), "nwb_trial_id": np.arange(len(own)),
                      "trial_num": np.arange(1, len(own) + 1), "choice_recorded": own, "choice_actor": own,
                      "reward": reward, "congruent": True, "paper_history": history, "history_anchor": anchor,
                      "previous_reward": np.r_[np.nan, reward[:-1]], "player": np.arange(len(own)) % 2,
                      "captured_tokens": np.arange(len(own)) + 1., "trial_duration": np.arange(len(own)) + 2.,
                      "position_in_block": np.arange(len(own))})
    for name in target:
        b[name] = target[name]
    return b


def test_neural_exclusion_preserves_known_behavior_and_does_not_join_neural_rows():
    b = behavior_fixture()
    primary = rebuild_qc_behavior(b, [2])
    np.testing.assert_array_equal(primary.array_trial_row, b.array_trial_row)
    assert primary.future_distance.iloc[1] == 2
    assert primary.N_preswitch.iloc[1] == -2
    assert primary.switch_next.iloc[1] == 0
    assert primary.behavior_available.all()
    compressed = future_switch_targets(b.choice_recorded.drop(index=2), b.choice_actor.drop(index=2))
    assert compressed.future_distance.iloc[1] == 1  # demonstrates the prohibited shortcut
    with pytest.raises(ValueError, match="full original behavioral sequence"):
        rebuild_qc_behavior(b.drop(index=2), [2])


def test_conservative_barriers_censor_future_and_history_without_inventing_zeros():
    b = behavior_fixture()
    censored = rebuild_qc_behavior(b, [1], conservative=True)
    assert np.isnan(censored.future_distance.iloc[0])
    assert np.isnan(censored.N_preswitch.iloc[0])
    assert np.isnan(censored.switch_next.iloc[0])
    assert b.paper_history.iloc[2] == "2NR"
    assert censored.paper_history.iloc[2] == "other"
    assert np.isnan(censored.previous_reward.iloc[2])
    assert censored.N_preswitch.iloc[2] == b.N_preswitch.iloc[2] == -1
    changed = b.copy()
    changed.loc[1, ["choice_recorded", "choice_actor"]] *= -1
    other = rebuild_qc_behavior(changed, [1], conservative=True)
    np.testing.assert_allclose(censored.future_distance, other.future_distance, equal_nan=True)


def test_phase_reconstruction_intersects_behavioral_barriers_and_train_test_masks():
    b = rebuild_qc_behavior(behavior_fixture(), [1], conservative=True)
    allowed = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    phase = phase_behavior(b, allowed)
    assert np.isnan(phase.N_preswitch.iloc[0])
    assert phase.N_preswitch.iloc[2] == -1
    assert np.isnan(phase.N_preswitch.iloc[3])
    altered = b.copy()
    altered.loc[~allowed, ["choice_recorded", "choice_actor"]] *= -1
    changed = phase_behavior(altered, allowed)
    np.testing.assert_allclose(phase.loc[allowed, "N_preswitch"], changed.loc[allowed, "N_preswitch"], equal_nan=True)
    assert np.isnan(classifier_covariates(phase, np.array([2]), allowed)[0, -1])
    # All-available flags retain the legacy CV feature values exactly.
    original = behavior_fixture()
    available = rebuild_qc_behavior(original, [])
    old_phase, new_phase = phase_behavior(original, allowed), phase_behavior(available, allowed)
    ids = np.flatnonzero(allowed)
    np.testing.assert_allclose(classifier_covariates(old_phase, ids, allowed),
                               classifier_covariates(new_phase, ids, allowed), equal_nan=True)


def test_subset_resampling_is_not_mislabeled_as_full_cohort_confidence():
    from project_neuro.alignment_replication import mark_episode_subset_intervals
    frame = pd.DataFrame({"n_base_trials": [100, 100], "n_bootstrap_eligible_trials": [80, 100],
                          "delta_degrees": [12., 12.], "delta_ci_low": [-2., -2.], "delta_ci_high": [24., 24.],
                          "fraction_gt_zero": [.8, .8], "interval_scope": ["conditional", "conditional"],
                          "n_prediction_bootstrap_excluded": [3, 0], "se_auc": [.52, .52],
                          "se_auc_ci_low": [.4, .4], "se_auc_ci_high": [.6, .6]})
    result = mark_episode_subset_intervals(frame)
    np.testing.assert_array_equal(result.delta_degrees, frame.delta_degrees)
    np.testing.assert_array_equal(result.se_auc, frame.se_auc)
    assert np.isnan(result.delta_ci_low.iloc[0]) and np.isnan(result.se_auc_ci_low.iloc[0])
    assert result.episode_eligible_delta_ci_low.iloc[0] == -2
    assert result.episode_eligible_se_auc_ci_low.iloc[0] == .4
    assert result.delta_ci_low.iloc[1] == -2 and result.se_auc_ci_low.iloc[1] == .4
    assert "full-cohort" in result.interval_scope.iloc[0]


def test_saved_diagnostics_identify_all_six_conflicts_and_neighbors():
    d = pd.read_csv(OUT / "diagnostics/failure_summary.csv", keep_default_na=False)
    expected = {("Lalo_20230228", 175): "8:10", ("Lalo_20230228", 306): "3:37",
                ("Lalo_20230228", 846): "32:38", ("Offenbach_20230109", 243): "",
                ("Offenbach_20230109", 358): "1:16", ("Offenbach_20230109", 415): "14:16"}
    assert len(d) == len(expected)
    for row in d.itertuples():
        assert row.conflicting_pairs == expected[(row.session, row.trial_row)]
        assert not row.shared_start_verified
        assert abs(row.binary64_intersection_width_seconds) < 1e-12
    assert str(d.query("session == 'Offenbach_20230109' and trial_row == 243").individual_infeasible_columns.iloc[0]) == "42"
    assert (d.rational_intersection_width_seconds > 0).sum() == 2
    n = pd.read_csv(OUT / "diagnostics/neighbor_checks.csv")
    assert not ((n.epoch == "choice") & (n.status == "fail")).any()
    assert n[n.status == "fail"].trial_row.eq(n[n.status == "fail"].focal_failure_row).all()


def test_saved_recovery_neural_cohorts_and_all_method_ids_match_exactly():
    specs = {"Lalo_20230228": (20, 979, [175, 306, 846]), "Offenbach_20230109": (12, 809, [243, 358, 415])}
    for key, (n_columns, n_trials, dropped) in specs.items():
        audit = OUT / key / "audit"
        rows = pd.read_csv(audit / "retained_trials.csv").array_trial_row.to_numpy()
        assert len(rows) == n_trials and not np.isin(dropped, rows).any()
        np.testing.assert_array_equal(pd.read_csv(audit / "neural_exclusions.csv").array_trial_row, dropped)
        event = pd.read_csv(audit / "event_validation.csv")
        assert len(event) == 2 * n_trials
        assert (event.window_start_high_seconds > event.window_start_low_seconds).all()
        assert set(event.trial_row) == set(rows)
        primary = np.load(OUT / key / "tdr/tdr_models.npz")
        barrier = np.load(OUT / key / "barrier_sensitivity/tdr_models.npz")
        pca, dpca = np.load(OUT / key / "pca/pca_models.npz"), np.load(OUT / key / "dpca/dpca_models.npz")
        np.testing.assert_array_equal(primary["coverage90__original_trial_rows"], rows)
        for pop in pd.read_csv(audit / "population_identities.csv").population.unique():
            np.testing.assert_array_equal(primary[f"{pop}__original_trial_rows"], barrier[f"{pop}__original_trial_rows"])
            np.testing.assert_array_equal(primary[f"{pop}__window_counts"], barrier[f"{pop}__window_counts"])
            assert np.isfinite(primary[f"{pop}__window_counts"]).all()
            np.testing.assert_array_equal(pca[f"{pop}__trial_rows"], rows)
            np.testing.assert_array_equal(dpca[f"{pop}__trial_rows"], rows)
            assert dpca[f"{pop}__condition_counts"].sum() == n_trials
        assert primary["coverage90__window_counts"].shape == (n_trials, n_columns)
        point = pd.read_csv(OUT / key / "tdr/session_estimates.csv")
        assert point.n_bootstrap_eligible_trials.eq(point.n_base_trials).all()
        assert point.delta_ci_low.notna().all() and point.delta_ci_high.notna().all()
        conservative = pd.read_csv(OUT / key / "barrier_sensitivity/session_estimates.csv")
        assert conservative.n_bootstrap_eligible_trials.lt(conservative.n_base_trials).all()
        assert conservative.delta_ci_low.isna().all() and conservative.delta_ci_high.isna().all()
        assert conservative.episode_eligible_delta_ci_low.notna().all()


def test_saved_every_retained_cv_dependency_honors_barriers_and_original_folds():
    for key in ("Lalo_20230228", "Offenbach_20230109"):
        audit = OUT / key / "audit"
        excluded = pd.read_csv(audit / "neural_exclusions.csv").array_trial_row.to_numpy()
        full = pd.read_csv(audit / "full_behavioral_targets.csv")
        rows = pd.read_csv(audit / "retained_trials.csv").array_trial_row.to_numpy()
        for name in ("tdr", "barrier_sensitivity"):
            folder = OUT / key / name
            deps = pd.read_csv(folder / "cv_target_dependencies.csv")
            ledger = pd.read_csv(folder / "cv_trial_ledger.csv")
            assert not ledger.array_trial_row.isin(excluded).any()
            for fold, _, _, train_allow, test_allow in blocked_partitions(rows, len(full)):
                selected = deps[(deps.fold == fold) & deps.target_known]
                for d in selected.itertuples():
                    mask = train_allow if d.phase == "train" else test_allow
                    assert mask[d.dependency_start:d.dependency_end + 1].all()
                    if name == "barrier_sensitivity":
                        assert not np.any((excluded >= d.dependency_start) & (excluded <= d.dependency_end))
            predictions = pd.read_csv(folder / "heldout_switch_predictions.csv")
            assert not predictions.array_trial_row.isin(excluded).any()
            assert not predictions.duplicated(["population", "model", "array_trial_row"]).any()


def test_saved_retained_counts_reproduce_local_spike_windows_and_bad_rows_remain_bad():
    for subject, date in (("Lalo", "20230228"), ("Offenbach", "20230109")):
        key = f"{subject}_{date}"
        arrays, _, _, spikes, _ = load_session(ROOT / f"data/raw/sub-{subject}_ses-{date}.nwb")
        folder = OUT / key / "audit"
        units = pd.read_csv(folder / "population_identities.csv").query("population == 'coverage90'")
        events = pd.read_csv(folder / "event_validation.csv")
        dropped = pd.read_csv(folder / "neural_exclusions.csv").array_trial_row.to_numpy()
        sample = events[(events.trial_row.isin(np.r_[dropped - 1, dropped + 1]))]
        for e in sample.itertuples():
            for u in units.itertuples():
                assert len(feasible_starts(spikes[u.nwb_spike_row], arrays[e.epoch][e.trial_row, :, u.array_column], .1,
                                          e.window_start_low_seconds, e.window_start_high_seconds)) == 1


def test_all_prior_results_are_unchanged_and_table_separates_sessions_and_animals(prior_presentation_hashes):
    expected = json.loads((OUT / "prior_artifact_hashes.json").read_text())
    assert protected_hashes(ROOT) == {**prior_presentation_hashes, **expected}
    state = json.loads((OUT / "run_status.json").read_text())
    assert state["n_distinct_recording_sessions"] == 4 and state["n_animals"] == 2
    assert state["n_excluded_neural_trials"] == 6
    table = pd.read_csv(OUT / "session_results.csv")
    old = pd.read_csv(ROOT / "results/multisession_validation/session_results.csv")
    earlier = table[table.analysis_origin == "retained_notebook05_estimates"]
    joined = earlier.merge(old, on=["session", "population", "variant"], validate="one_to_one")
    assert len(joined) == len(old)
    for metric in ("delta_degrees", "delta_ci_low", "delta_ci_high", "se_auc", "incremental_auc"):
        np.testing.assert_allclose(joined[f"{metric}_x"], joined[f"{metric}_y"], atol=1e-12, equal_nan=True)
    for key in old.session.unique():
        assert not (OUT / key / "tdr").exists(), "Previously completed neural models must not be rerun here"
