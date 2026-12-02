"""Paired uncertainty, subject semantics, session separation and pilot artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project_neuro.nwb_qc import load_session
from project_neuro.session_analysis import SessionSpec, session_specs
from project_neuro.tdr_behavior import verify_behavior_definitions, phase_behavior, blocked_partitions
from project_neuro.tdr_statistics import (paired_contrasts, angular_contrast, summarize_incremental,
                                          ACTOR_SE, OBSERVER_SE)
from project_neuro.multisession import frozen_artifact_hashes
from project_neuro.spike_validation import verify_simultaneous

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/multisession_validation"


def test_paired_angular_contrast_preserves_draw_dependence_and_rejects_missing_pairs():
    # Large common fluctuations cancel exactly only if paired by draw.
    rows = [{"population": "p", "replicate": i, "pair": pair, "degrees": value}
            for i, a in enumerate([10., 90., 170.])
            for pair, value in [(ACTOR_SE, a), (OBSERVER_SE, a + 3)]]
    frame = pd.DataFrame(rows).sample(frac=1, random_state=42)
    assert paired_contrasts(frame).delta_degrees.tolist() == [3., 3., 3.]
    assert angular_contrast({ACTOR_SE: 50, OBSERVER_SE: 40}) == -10
    with pytest.raises(ValueError):
        paired_contrasts(frame.iloc[1:])
    with pytest.raises(ValueError):
        paired_contrasts(pd.concat([frame, frame.iloc[[0]]]))


def test_incremental_auc_requires_identical_trials_and_preserves_direction():
    rows = [{"population": "p", "array_trial_row": i, "switch_next": y,
             "model": tag, "probability": p}
            for tag, probs in {"SE_only": [.5, .4, .6, .7], "behavior_only": [.1, .2, .7, .8],
                               "behavior_plus_SE": [.2, .3, .8, .9]}.items()
            for i, (y, p) in enumerate(zip([0, 0, 1, 1], probs))]
    d = pd.DataFrame(rows)
    result = summarize_incremental(d).iloc[0]
    assert result.behavior_auc == result.combined_auc == 1
    assert result.incremental_auc == 0
    assert result.n_heldout_trials == 4
    with pytest.raises(ValueError):
        summarize_incremental(d.iloc[1:])


def test_spec_has_no_implicit_unknown_subject_or_shared_unit_mapping():
    specs = session_specs(ROOT)
    assert len(set(s.key for s in specs)) == 4
    assert len(set(s.date for s in specs)) == 4
    assert {s.subject: s.agent for s in specs} == {"Lalo": 1, "Offenbach": 0}
    with pytest.raises(ValueError):
        _ = SessionSpec("unknown", "20230101", Path("x"), Path("y")).agent
    with pytest.raises(ValueError, match="Unverified spike mapping"):
        verify_simultaneous({"fdbk": np.ones((1, 2, 1))}, [np.arange(10.)], [-1], [0], [0], .1, -3.)


def test_offenbach_recorded_choice_role_and_future_history_are_independently_verified():
    spec = session_specs(ROOT)[-1]
    if not spec.nwb_path.exists():
        pytest.skip("Downloaded pilot NWB required")
    _, trials, _, _, _ = load_session(spec.nwb_path)
    source = pd.read_csv(spec.behavior_path)
    b, definitions = verify_behavior_definitions(trials, source, recorded_agent=0, subject="Offenbach")
    np.testing.assert_array_equal(b.choice_recorded, trials.choice_a0)
    np.testing.assert_array_equal(b.source_player, trials.player)
    np.testing.assert_array_equal(b.player, 1 - trials.player)
    assert definitions["recorded_agent"] == 0
    assert len(definitions["switch_reconstruction"]) == 4
    with pytest.raises(ValueError):
        verify_behavior_definitions(trials, source, recorded_agent=1, subject="Offenbach")
    rows = pd.read_csv(OUT / spec.key / "audit/retained_trials.csv").array_trial_row.to_numpy()
    for _, train, test, allowed, test_allowed in blocked_partitions(rows, len(b)):
        isolated = phase_behavior(b, allowed)
        changed = b.copy()
        changed.loc[~allowed, ["choice_recorded", "choice_actor"]] *= -1
        safe = phase_behavior(changed, allowed)
        np.testing.assert_allclose(isolated.loc[allowed, "N_preswitch"], safe.loc[allowed, "N_preswitch"], equal_nan=True)
        for row in rows[train]:
            endpoint = int(isolated.switch_endpoint.iloc[row])
            if endpoint >= 0:
                assert allowed[row:endpoint + 1].all()
                assert not test_allowed[row:endpoint + 1].any()


def test_saved_lalo_paired_bootstrap_matches_archive_and_adjusted_fraction():
    out = OUT / "Lalo_20230223/paired_summary"
    samples = pd.read_csv(out / "bootstrap_angles.csv", dtype={"population": str})
    contrasts = pd.read_csv(out / "bootstrap_contrasts.csv", dtype={"population": str})
    actual = paired_contrasts(samples, ("population", "variant", "replicate"))
    np.testing.assert_allclose(actual.delta_degrees, contrasts.delta_degrees, atol=1e-12)
    summary = pd.read_csv(out / "paired_contrast_summary.csv", dtype={"population": str})
    for row in summary.itertuples():
        x = contrasts[(contrasts.population == row.population) & (contrasts.variant == row.variant)].delta_degrees
        assert len(x) == row.n_valid == 200
        assert row.fraction_gt_zero == pytest.approx((x > 0).mean())
        np.testing.assert_allclose([row.delta_ci_low, row.delta_ci_high], x.quantile([.025, .975]))
    assert (summary[summary.variant == "tokens_duration_adjusted"].delta_ci_low < 0).all()
    old = pd.read_csv(ROOT / "results/tdr/Lalo_20230223/bootstrap_angles.csv", dtype={"population": str})
    joined = samples[samples.variant == "primary"].merge(old, on=["population", "replicate", "pair"], validate="one_to_one")
    assert len(joined) == 1200
    np.testing.assert_allclose(joined.degrees_x, joined.degrees_y, atol=1e-9, rtol=0)


def test_saved_session_models_keep_neurons_and_trials_separate_and_legacy_unchanged(prior_presentation_hashes):
    status = json.loads((OUT / "run_status.json").read_text())
    assert status["prior_artifacts_unchanged"]
    expected = json.loads((OUT / "prior_artifact_hashes.json").read_text())
    assert frozen_artifact_hashes(ROOT) == {**prior_presentation_hashes, **expected}
    results = pd.read_csv(OUT / "session_results.csv")
    assert set(results.session) == {"Lalo_20230223", "Offenbach_20221220"}
    for session, d in results.groupby("session"):
        model = np.load(OUT / session / "tdr/tdr_models.npz")
        identities = pd.read_csv(OUT / session / "audit/population_identities.csv")
        primary_rows = model["coverage90__original_trial_rows"]
        for population in d.population.unique():
            np.testing.assert_array_equal(model[f"{population}__original_trial_rows"], primary_rows)
            x = model[f"{population}__window_counts"]
            assert np.isfinite(x).all() and x.shape[0] == len(primary_rows)
            assert x.shape[1] == len(identities[identities.population == population])
            assert identities[identities.population == population].nwb_spike_row.is_unique
        if session == "Lalo_20230223":
            archive = np.load(ROOT / "results/tdr/Lalo_20230223/tdr_models.npz")
            np.testing.assert_allclose(model["coverage90__axes"], archive["pop13__axes"], atol=1e-12)
            np.testing.assert_allclose(model["coverage98_matched__axes"], archive["pop7__axes"], atol=1e-12)


def test_saved_blocked_candidates_are_not_rescued_or_pooled():
    for key in ("Lalo_20230228", "Offenbach_20230109"):
        audit = json.loads((OUT / key / "audit/audit_status.json").read_text())
        assert audit["status"] == "blocked" and audit["stage"] == "simultaneous_event_alignment"
        failure = pd.read_csv(OUT / key / "audit/alignment_failures.csv")
        assert len(failure) > 0
        incomplete = ~failure.interval_diagnostic_complete
        assert failure.loc[incomplete, "contradiction_gap_seconds"].isna().all()
        bounds = pd.read_csv(OUT / key / "audit/alignment_conflict_bounds.csv")
        for r in failure.itertuples():
            local = bounds[(bounds.epoch == r.epoch) & (bounds.trial_row == r.trial_row)]
            assert local.array_column.nunique() == r.n_columns
            assert (local.n_candidates == 0).sum() == r.n_individually_infeasible_columns
        assert not (OUT / key / "tdr/tdr_models.npz").exists()


def test_insufficient_regression_cells_block_only_the_corresponding_session(tmp_path):
    from types import SimpleNamespace
    from project_neuro.multisession import run_session_tdr
    n = 12
    behavior = pd.DataFrame({"player": np.tile([0, 1], 6), "reward": np.tile([0, 1, 1], 4),
                             "I_unrewarded": np.tile([1, 0, 0], 4), "choice_actor": np.tile([-1, 1], 6),
                             "choice_recorded": np.tile([-1, 1], 6), "N_preswitch": np.tile([-3, -2, -1], 4),
                             "switch_endpoint": np.repeat([4, 8, 12], 4), "paper_history": "other",
                             "captured_tokens": np.arange(n), "trial_duration": np.arange(n) ** 2})
    prepared = SimpleNamespace(spec=SimpleNamespace(key="synthetic_blocked"), behavior=behavior,
                               rows=np.arange(n), populations={"coverage90": np.arange(4)},
                               window_counts=lambda p: np.random.default_rng(42).poisson(5, (n, 4)))
    summary = run_session_tdr(prepared, tmp_path, n_bootstrap=3)
    assert len(summary) == 0
    assert json.loads((tmp_path / "run_status.json").read_text())["status"] == "blocked"
    reasons = pd.read_csv(tmp_path / "resampling_failures.csv")
    assert len(reasons) == 2
    assert reasons.reason.str.contains("insufficient cell counts").all()
    assert not (tmp_path / "tdr_models.npz").exists()


def test_saved_session_cv_dependencies_and_paired_predictive_comparisons():
    for key in ("Lalo_20230223", "Offenbach_20221220"):
        folder = OUT / key / "tdr"
        dep = pd.read_csv(folder / "cv_target_dependencies.csv")
        ledger = pd.read_csv(folder / "cv_trial_ledger.csv")
        for (population, fold), d in ledger.groupby(["population", "fold"]):
            test = d[d.phase == "test"].array_trial_row.to_numpy()
            train = d[d.phase == "train"].array_trial_row.to_numpy()
            assert not np.intersect1d(test, train).size
            lo, hi = test.min(), test.max()
            for r in dep[(dep.population == population) & (dep.fold == fold) & dep.target_known].itertuples():
                if r.phase == "train":
                    assert r.dependency_end < lo - 5 or r.dependency_start > hi + 5
                else:
                    assert lo <= r.dependency_start < r.dependency_end <= hi
        predictions = pd.read_csv(folder / "heldout_switch_predictions.csv")
        assert not predictions.duplicated(["population", "model", "array_trial_row"]).any()
        summarized = summarize_incremental(predictions)
        saved = pd.read_csv(folder / "prediction_summary.csv")
        compare = summarized.merge(saved, on="population", validate="one_to_one")
        for metric in ("se_auc", "incremental_auc", "incremental_brier_improvement"):
            np.testing.assert_allclose(compare[f"{metric}_x"], compare[f"{metric}_y"], atol=1e-12)
        matched = predictions[predictions.model == "behavior_only"].pivot(index="array_trial_row", columns="population", values="probability")
        np.testing.assert_allclose(matched.coverage90, matched.coverage98_matched, atol=1e-12)


def test_saved_generalized_pca_dpca_preserve_condition_axes_and_ids():
    folder = OUT / "Offenbach_20221220"
    pca, dpca = np.load(folder / "pca/pca_models.npz"), np.load(folder / "dpca/dpca_models.npz")
    for pop, n in (("coverage90", 11), ("coverage98_matched", 5)):
        assert pca[f"{pop}__components"].shape == (n, n)
        assert dpca[f"{pop}__condition_tensor"].shape == (n, 2, 2, 6)
        assert dpca[f"{pop}__condition_counts"].sum() == 814
        np.testing.assert_array_equal(pca[f"{pop}__trial_rows"], dpca[f"{pop}__trial_rows"])
        np.testing.assert_array_equal(pca[f"{pop}__array_columns"], dpca[f"{pop}__array_columns"])
