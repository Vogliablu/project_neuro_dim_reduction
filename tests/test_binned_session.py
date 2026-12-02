import shutil
from types import SimpleNamespace
from zipfile import ZipFile

import h5py
import numpy as np
import pytest

from project_neuro.binned_session import (FEEDBACK_FORMULA, WINDOW_BOUNDS, SessionIdentity, ValidationError,
                                         open_binned_session, read_binned_metadata, reconstruct_offsets)
from project_neuro.dataset_audit import archive_index, audit_dataset, inspect_activity, local_nwb, pairing_status


@pytest.fixture
def session_files(tmp_path):
    identity = SessionIdentity("Lalo", "20230120")
    binned = tmp_path / "binned" / f"{identity.stem}_binned.h5"
    binned.parent.mkdir()
    nwb = tmp_path / f"{identity.stem}_behavior.nwb"
    members = f"001435/sub-Lalo/{nwb.name}"
    reference = "2023-01-20T12:00:00-05:00"
    with h5py.File(binned, "w") as handle:
        handle.attrs.update(subject_id="Lalo", session_id="20230120", timestamps_reference_time=reference,
                            data_axes="concatenated_trial_bins, unit", window_bounds=WINDOW_BOUNDS,
                            bin_width_s=.125, bin_step_s=.0625, post_fdbk_duration_s=.125, display_lag_s=.03125,
                            feedback_formula=FEEDBACK_FORMULA, source_units_nwb=f"sub-Lalo/{nwb.name}",
                            recording_start_time_s=0., recording_stop_time_s=10.)
        lengths = [5, 3]
        stored_counts = np.array([[1, 0], [1, 0], [0, 0], [0, 0], [0, 0],
                                  [0, 0], [0, 1], [0, 1]], dtype=np.int16)
        columns = {"trial_bin_offsets": [0, 5, 8], "bin_start_from_navigation_start_s": np.arange(5) * .0625,
                   "bin_center_from_navigation_start_s": np.arange(5) * .0625 + .0625,
                   "firing_rate_hz": (stored_counts * 8).astype(np.float32), "spike_counts": stored_counts,
                   "recording_coverage": np.ones(8, dtype=np.int8), "trials/id": [25, 17],
                   "trials/trial_num": [2, 1], "trials/actor_agent": [0, 1], "trials/n_bins": lengths,
                   "trials/n_recorded_bins": lengths, "trials/navigation_start_time": [4., 1.],
                   "trials/navigation_stop_time": [4.21875, 1.09375], "trials/fdbk_time": [4.25, 1.125],
                   "trials/nav_off_ttl_residual": [.0625, .0625], "trials/analysis_stop_time": [4.375, 1.25],
                   "units/unit_id": [18, 3], "units/quality": [b"mua", b"good"],
                   "units/unit_name": [b"unit18", b"unit3"], "units/original_cluster_id": [20., 4.]}
        for key, values in columns.items():
            handle[key] = values
    with h5py.File(nwb, "w") as handle:
        columns = {"general/subject/subject_id": "Lalo", "general/session_id": "20230120",
                   "timestamps_reference_time": reference, "intervals/trials/id": [17, 25],
                   "intervals/trials/trial_num": [1, 2], "intervals/trials/player": [1, 0],
                   "intervals/trials/reward": [1., 0.], "intervals/trials/start_time": [.5, 3.5],
                   "intervals/trials/stop_time": [2., np.nan], "intervals/trials/history": [b"1R", b"1NR"],
                   "units/id": [3, 9, 18], "units/quality": [b"good", b"noise", b"mua"],
                   "units/unit_name": [b"unit3", b"unit9", b"unit18"],
                   "units/original_cluster_id": [4., 11., 20.], "units/spike_times": [1.125, 4.0625],
                   "units/spike_times_index": [1, 1, 2]}
        for key, values in columns.items():
            handle[key] = values
    return binned, nwb, members


def test_reconstruct_offsets_rejects_inconsistent_partitions():
    lengths = np.array([4, 1, 7])
    np.testing.assert_array_equal(reconstruct_offsets(lengths, np.array([0, 4, 5, 12]), 12), [0, 4, 5, 12])
    for invalid, total in (([0, 5, 4, 12], 12), ([0, 4, 5, 12], 13), ([0, 4, 5], 12)):
        with pytest.raises(ValidationError, match="trial_bin_offsets"):
            reconstruct_offsets(lengths, np.array(invalid), total)


def test_lazy_trials_coordinates_chronology_and_quality(session_files):
    binned, nwb, _ = session_files
    with open_binned_session(binned, nwb) as session:
        first, second = session
        assert [first.behavior.id, second.behavior.id] == [17, 25]
        assert [first.hdf5_row, second.hdf5_row] == [1, 0]
        assert first.behavior.recorded_animal_is_actor and not second.behavior.recorded_animal_is_actor
        assert first.behavior.reward == 1 and second.behavior.history == "1NR"
        assert first.rates_hz.shape == (3, 2) and second.rates_hz.shape == (5, 2)
        np.testing.assert_array_equal(first.spike_counts[:, 1], [0, 1, 1])
        np.testing.assert_array_equal(first.navigation_bin_left_s, [0., .0625, .125])
        np.testing.assert_array_equal(first.navigation_bin_center_s, [.0625, .125, .1875])
        np.testing.assert_array_equal(first.absolute_bin_left_s, [1., 1.0625, 1.125])
        np.testing.assert_array_equal(first.feedback_bin_center_s, [-.0625, 0., .0625])
        np.testing.assert_array_equal(second.feedback_bin_left_s, [-.25, -.1875, -.125, -.0625, 0.])
        assert first.complete and second.complete
        assert session.units.unit_id.tolist() == [18, 3]
        np.testing.assert_array_equal(session.unit_columns(), [1])
        np.testing.assert_array_equal(session.unit_columns(include_mua=True), [0, 1])


@pytest.mark.parametrize(("field", "values", "message"), [
    ("general/session_id", "20230123", "internal subject/session"),
    ("intervals/trials/id", [16, 25], "trial ID sets"),
    ("intervals/trials/trial_num", [2, 1], "Trial numbers"),
    ("intervals/trials/player", [0, 1], "Actor/observer"),
    ("intervals/trials/start_time", [3.5, .5], "chronology"),
    ("units/id", [4, 9, 18], "unit IDs missing"),
    ("units/quality", [b"mua", b"noise", b"mua"], "quality disagrees"),
    ("intervals/trials/stop_time", [1.1, np.nan], "outside its NWB trial interval"),
])
def test_exact_nwb_identity_and_metadata_gate(session_files, field, values, message):
    binned, nwb, _ = session_files
    with h5py.File(nwb, "r+") as handle:
        handle[field][...] = values
    with pytest.raises(ValidationError, match=message), open_binned_session(binned, nwb):
        pytest.fail("Invalid pair was accepted")


def test_missing_and_invalid_activity_is_preserved_and_masked(session_files):
    binned, nwb, _ = session_files
    with h5py.File(binned, "r+") as handle:
        handle.attrs["recording_stop_time_s"] = 4.3125
        handle["recording_coverage"][4] = 0
        handle["trials/n_recorded_bins"][0] = 4
        handle["firing_rate_hz"][4] = np.nan
        handle["spike_counts"][4] = -1
        handle["firing_rate_hz"][5, 0] = np.nan
        handle["spike_counts"][5, 0] = -1
        handle["firing_rate_hz"][6, 1] = np.inf
        handle["firing_rate_hz"][7, 1] = 123.
        metadata = read_binned_metadata(handle, SessionIdentity("Lalo", "20230120"))
        summary = inspect_activity(handle, metadata, block_bins=2)
        assert summary["coverage_bound_mismatch_bins"] == 0
        assert summary["rate_count_value_mismatch_cells"] == 1
        assert summary["infinite_rate_cells"] == 1
        assert summary["nan_rate_cells"] == 3 and summary["missing_count_cells"] == 3
    with open_binned_session(binned, nwb) as session:
        first, second = session
        assert np.isnan(first.rates_hz[0, 0]) and first.spike_counts[0, 0] == -1
        assert np.isinf(first.rates_hz[1, 1]) and first.rates_hz[2, 1] == 123.
        np.testing.assert_array_equal(first.valid_bins, [False, False, False])
        np.testing.assert_array_equal(first.valid_unit_bins[:, 1], [True, False, False])
        np.testing.assert_array_equal(second.valid_bins, [True, True, True, True, False])
        assert len(session) == 2 and not first.complete and not second.complete


def test_unknown_coverage_is_not_treated_as_recorded(session_files):
    binned, nwb, _ = session_files
    with h5py.File(binned, "r+") as handle:
        del handle.attrs["recording_start_time_s"], handle.attrs["recording_stop_time_s"]
        handle["trials/n_recorded_bins"][:] = -1
        handle["recording_coverage"][:] = -1
    with open_binned_session(binned, nwb) as session:
        assert np.isfinite(session.trial(0).rates_hz).all()
        assert not session.trial(0).valid_unit_bins.any()


def test_missing_duplicate_and_ambiguous_pairings(session_files, tmp_path):
    _, nwb, member = session_files
    archive_path = tmp_path / "archive.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(nwb, member)
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.write(nwb, member)
        archive.write(nwb, "001435/sub-Offenbach/sub-Offenbach_ses-20230120.nwb")
        archive.write(nwb, "001435/sub-Offenbach/sub-Offenbach_ses-20230120_behavior.nwb")
        archive.write(nwb, "001435/sub-Lalo/sub-Offenbach_ses-20230123.nwb")
    with ZipFile(archive_path) as archive:
        indexed = archive_index(archive)
        assert pairing_status(indexed[SessionIdentity("Lalo", "20230120")]) == "duplicate_nwb_entry"
        assert pairing_status(indexed[SessionIdentity("Offenbach", "20230120")]) == "ambiguous_nwb"
        assert pairing_status(indexed[SessionIdentity("Offenbach", "20230123")]) == "missing_nwb"


def test_extracts_one_nwb_cleans_up_and_reuses_only_verified_cache(session_files, tmp_path, monkeypatch):
    _, nwb, member = session_files
    archive_path = tmp_path / "archive.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(nwb, member)
    with ZipFile(archive_path) as archive:
        entry = archive.getinfo(member)
        with local_nwb(archive, entry, cached_paths=[nwb], temp_root=tmp_path) as (path, mode):
            assert path == nwb and mode == "verified_cache"
        with pytest.raises(RuntimeError, match="read failed"):
            with local_nwb(archive, entry, temp_root=tmp_path) as (path, mode):
                assert path.is_file() and mode == "temporary_extract"
                extracted = path
                raise RuntimeError("read failed")
        assert not extracted.parent.exists()
        monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
        with pytest.raises(ValidationError, match="Insufficient scratch"), local_nwb(archive, entry, temp_root=tmp_path):
            pytest.fail("An extraction started without sufficient space")


def test_inventory_recounts_half_open_windows_and_flags_duplicate_hdf5(session_files, tmp_path):
    binned, nwb, member = session_files
    archive_path = tmp_path / "archive.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(nwb, member)
    output = tmp_path / "results"
    rows = audit_dataset(binned.parent, archive_path, output, cache_dirs=[tmp_path], temp_root=tmp_path)
    row, = rows
    assert row["validation_status"] == "pass_available_checks"
    assert row["spike_recount_cells"] == 16 and row["spike_recount_mismatch_cells"] == 0
    assert not row["hdf5_storage_order_matches_nwb"]
    assert (output / "loader_example.json").is_file()
    duplicate = binned.parent / "duplicate" / binned.name
    duplicate.parent.mkdir()
    shutil.copyfile(binned, duplicate)
    rows = audit_dataset(binned.parent, archive_path, tmp_path / "duplicate_results", temp_root=tmp_path)
    assert len(rows) == 2 and all(row["validation_status"] == "fail" for row in rows)
    assert all("duplicate HDF5" in row["failure_reasons"] for row in rows)


def test_independent_recount_runs_even_when_event_bounds_fail(session_files, tmp_path):
    binned, nwb, member = session_files
    with h5py.File(nwb, "r+") as handle:
        handle["intervals/trials/stop_time"][0] = 1.1
        handle["units/spike_times"][0] = 1.0625
    archive_path = tmp_path / "archive.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(nwb, member)
    output = tmp_path / "results"
    row, = audit_dataset(binned.parent, archive_path, output, temp_root=tmp_path)
    assert row["validation_status"] == "fail"
    assert row["nwb_event_bound_failure_trials"] == 1
    assert row["spike_recount_cells"] == 16 and row["spike_recount_mismatch_cells"] == 2
    assert row["spike_recount_mismatch_trial_nums"] == "1"
    assert (output / "nwb_event_bound_failures.csv").is_file()


def test_epoch_sized_nwb_times_are_diagnosed_without_shifting_data(session_files, tmp_path):
    from datetime import datetime

    binned, nwb, member = session_files
    with h5py.File(nwb, "r+") as handle:
        epoch = datetime.fromisoformat(handle["timestamps_reference_time"].asstr()[()]).timestamp()
        for name in ("start_time", "stop_time"):
            column = handle[f"intervals/trials/{name}"]
            column[:] = column[:] + epoch
    archive_path = tmp_path / "archive.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(nwb, member)
    row, = audit_dataset(binned.parent, archive_path, tmp_path / "results", temp_root=tmp_path)
    assert row["validation_status"] == "fail"
    assert row["nwb_event_bound_failure_trials"] == 2
    assert row["event_bound_failures_after_candidate_epoch_subtraction"] == 0
    with pytest.raises(ValidationError, match="outside its NWB trial interval"), open_binned_session(binned, nwb):
        pytest.fail("The diagnostic must not silently authorize a clock conversion")


def test_provider_conditional_formula_verifies_stored_feedback(session_files):
    from project_neuro.binned_session import CORRECTED_FEEDBACK_FORMULA
    binned, nwb, _ = session_files
    with h5py.File(binned, 'r+') as h:
        h.attrs.update(feedback_formula=CORRECTED_FEEDBACK_FORMULA,
                       feedback_correction_residual_threshold_s=1., feedback_corrected_trial_count=1)
        h['trials/nav_off_ttl_residual'][0] = 1.625
        h['trials/navigation_stop_time'][0] = 4.28125
    with open_binned_session(binned, nwb) as session:
        assert session.trial(1).feedback_time_s == 4.25
        assert session.metadata.timing['feedback_corrected_trials'] == 1
    with h5py.File(binned, 'r+') as h:
        h.attrs['feedback_corrected_trial_count'] = 0
    with pytest.raises(ValidationError, match="trial count"), open_binned_session(binned, nwb):
        pass


def test_provider_clock_preserves_diagnostic_conflicts(session_files):
    binned, nwb, _ = session_files
    with h5py.File(nwb, 'r+') as h:
        h['intervals/trials/start_time'][:] += 1e9
    with open_binned_session(binned, nwb, provider_synchronized=True) as session:
        assert session._match.checks['nwb_event_bound_failure_trials'] == 2
        assert session.trial(0).navigation_start_s == 1.
