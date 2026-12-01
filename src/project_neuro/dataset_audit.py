"""Inventory and verify the ragged HDF5 collection against its behavioral NWBs."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path, PurePosixPath
import json
import shutil
import tempfile
from zipfile import BadZipFile, ZipFile
from zlib import crc32

import h5py
import numpy as np
import pandas as pd

from .binned_session import (CLOCK_ATOL_S, ValidationError, activity_masks, file_identity, match_behavior,
                             open_binned_session, read_binned_metadata, require, table_column)


COPY_BUFFER = 8 * 1024**2
DISK_RESERVE = 64 * 1024**2
BLOCK_BINS = 16_384


def archive_index(archive):
    """Index ZipInfo objects, retaining duplicates even when names are identical."""
    by_identity = defaultdict(list)
    for member in archive.infolist():
        parts = PurePosixPath(member.filename).parts
        if member.is_dir() or len(parts) != 3 or parts[0] != "001435" or not parts[-1].endswith(".nwb"):
            continue
        try:
            identity = file_identity(parts[-1], binned=False)
        except ValidationError:
            continue
        if parts[1] == f"sub-{identity.subject}":
            by_identity[identity].append(member)
    return by_identity


def pairing_status(members):
    if not members:
        return "missing_nwb"
    if len(members) == 1:
        return "unique"
    return "duplicate_nwb_entry" if len({member.filename for member in members}) == 1 else "ambiguous_nwb"


def cached_nwb_matches(path, member):
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False
    checksum = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(COPY_BUFFER), b""):
            checksum = crc32(block, checksum)
    return checksum == member.CRC


@contextmanager
def local_nwb(archive, member, *, cached_paths=(), temp_root=None):
    """Reuse only a size/CRC verified file, or stream one member into scratch."""
    basename = PurePosixPath(member.filename).name
    for path in cached_paths:
        path = Path(path)
        if path.name == basename and cached_nwb_matches(path, member):
            yield path, "verified_cache"
            return
    scratch = Path(temp_root) if temp_root is not None else Path(tempfile.gettempdir())
    available = shutil.disk_usage(scratch).free
    require(available >= member.file_size + DISK_RESERVE,
            f"Insufficient scratch space: {available} bytes available, need {member.file_size + DISK_RESERVE}")
    with tempfile.TemporaryDirectory(prefix="neuro-audit-", dir=scratch) as directory:
        path = Path(directory) / basename
        with archive.open(member) as source, path.open("xb") as target:
            shutil.copyfileobj(source, target, length=COPY_BUFFER)
        require(path.stat().st_size == member.file_size, "Extracted NWB size mismatch")
        yield path, "temporary_extract"


def spike_trains(nwb, matched):
    units = nwb["units"]
    endpoints = table_column(units, "spike_times_index", len(units["id"]), integer=True)
    spikes = units["spike_times"]
    offsets = np.r_[0, endpoints]
    require(spikes.ndim == 1 and np.all(np.diff(offsets) >= 0) and offsets[-1] == len(spikes),
            "Invalid NWB ragged spike offsets")
    result = []
    for row in matched.nwb_unit_rows:
        train = spikes[int(offsets[row]):int(offsets[row + 1])]
        require(np.isfinite(train).all() and np.all(np.diff(train) >= 0),
                f"Nonfinite or unsorted NWB spikes for unit ID {units['id'][row]}")
        result.append(train)
    return result


def inspect_activity(handle, metadata, trains=None, *, block_bins=BLOCK_BINS):
    """Audit all bins in bounded blocks; recount every available covered/unknown cell."""
    require(block_bins > 0, "Activity block size must be positive")
    counts = Counter()
    offsets = metadata.offsets
    recorded = np.zeros(len(offsets) - 1, dtype=np.int64)
    unknown = recorded.copy()
    valid_per_trial = recorded.copy()
    recount_failures = set()
    for begin in range(0, int(offsets[-1]), block_bins):
        end = min(begin + block_bins, int(offsets[-1]))
        flat = np.arange(begin, end)
        rows = np.searchsorted(offsets, flat, side="right") - 1
        left, right = metadata.absolute_windows(rows, flat - offsets[rows])
        rates = handle["firing_rate_hz"][begin:end]
        stored = handle["spike_counts"][begin:end]
        coverage = handle["recording_coverage"][begin:end]
        finite, present, equal_rate, valid = activity_masks(rates, stored, coverage, metadata.width)
        coverage_consistent = coverage == metadata.expected_coverage(left, right)
        valid &= coverage_consistent[:, None]
        fully_valid = valid.all(axis=1)
        covered, unspecified = coverage == 1, coverage == -1
        counts.update({"covered_bins": int(covered.sum()), "uncovered_bins": int(np.sum(coverage == 0)),
                       "unknown_coverage_bins": int(unspecified.sum()),
                       "invalid_coverage_codes": int(np.sum(~np.isin(coverage, [-1, 0, 1]))),
                       "nan_rate_cells": int(np.isnan(rates).sum()), "infinite_rate_cells": int(np.isinf(rates).sum()),
                       "missing_count_cells": int(np.sum(stored == -1)),
                       "invalid_negative_count_cells": int(np.sum(stored < -1)),
                       "rate_count_presence_mismatch_cells": int(np.sum(finite != (stored >= 0))),
                       "rate_count_value_mismatch_cells": int(np.sum(present & ~equal_rate)),
                       "missing_covered_activity_cells": int(np.sum(covered[:, None] & ~present)),
                       "activity_in_uncovered_cells": int(np.sum((coverage[:, None] == 0) & (finite | (stored >= 0)))),
                       "valid_bins_all_units": int(fully_valid.sum())})
        counts["coverage_bound_mismatch_bins"] += int(np.sum(~coverage_consistent))
        np.add.at(recorded, rows[covered], 1)
        np.add.at(unknown, rows[unspecified], 1)
        np.add.at(valid_per_trial, rows[fully_valid], 1)
        if trains is not None:
            eligible = (coverage != 0)[:, None] & (stored >= 0)
            counts["spike_recount_cells"] += int(eligible.sum())
            for column, train in enumerate(trains):
                actual = np.searchsorted(train, right, side="left") - np.searchsorted(train, left, side="left")
                mismatch = eligible[:, column] & (actual != stored[:, column])
                counts["spike_recount_mismatch_cells"] += int(mismatch.sum())
                recount_failures.update(rows[mismatch])
    lengths = metadata.trials.n_bins.to_numpy()
    expected_recorded = np.where(unknown > 0, -1, recorded)
    counts["coverage_count_mismatch_trials"] = int(np.sum(expected_recorded != metadata.trials.n_recorded_bins))
    counts["complete_valid_trials"] = int(np.sum(valid_per_trial == lengths))
    counts["partially_valid_trials"] = int(np.sum((valid_per_trial > 0) & (valid_per_trial < lengths)))
    counts["no_valid_bins_trials"] = int(np.sum(valid_per_trial == 0))
    result = dict(counts)
    if trains is not None:
        result["spike_recount_mismatch_trial_nums"] = ", ".join(
            map(str, sorted(metadata.trials.trial_num.iloc[list(recount_failures)])))
    return result


ACTIVITY_FAILURES = ("invalid_coverage_codes", "infinite_rate_cells", "invalid_negative_count_cells",
                     "rate_count_presence_mismatch_cells", "rate_count_value_mismatch_cells",
                     "activity_in_uncovered_cells", "coverage_bound_mismatch_bins",
                     "coverage_count_mismatch_trials", "spike_recount_mismatch_cells")


def metadata_inventory(metadata, handle):
    trials, units = metadata.trials, metadata.units
    lengths = trials.n_bins.to_numpy()
    durations = metadata.width + (lengths - 1) * metadata.step
    nav_duration = trials.navigation_stop_time - trials.navigation_start_time
    summary = {"n_trials": len(trials), "n_units": len(units), "n_good": int((units.quality == "good").sum()),
               "n_mua": int((units.quality == "mua").sum()), "total_bins": int(metadata.offsets[-1]),
               "bin_width_s": metadata.width, "bin_step_s": metadata.step,
               "timestamps_reference_time": metadata.reference_time,
               "source_units_nwb": metadata.source_nwb,
               "source_stimuli_nwb": str(handle.attrs.get("source_stimuli_nwb", "")),
               "source_ecephys_nwb": str(handle.attrs.get("source_ecephys_nwb", "")),
               "reported_recording_coverage": str(handle.attrs.get("recording_coverage_status", "")),
               "recording_start_s": metadata.recording_bounds[0] if metadata.recording_bounds is not None else None,
               "recording_stop_s": metadata.recording_bounds[1] if metadata.recording_bounds is not None else None,
               "offsets_match": True, "hdf5_timing_match": True, **metadata.timing}
    for name, values in (("bins_per_trial", lengths), ("binned_duration_s", durations),
                         ("navigation_duration_s", nav_duration)):
        summary.update({f"{name}_min": float(np.min(values)), f"{name}_median": float(np.median(values)),
                        f"{name}_max": float(np.max(values))})
    return summary


def epoch_clock_diagnostic(failures, reference_time):
    """Test a documented reference-epoch subtraction without using it as a gate."""
    try:
        reference = datetime.fromisoformat(reference_time)
    except (ValueError, TypeError):
        return {}
    if failures.empty or reference.utcoffset() is None:
        return {}
    epoch = reference.timestamp()
    start = failures.nwb_start_s - epoch
    if not (start.abs() < 86_400).all():
        return {}
    upper = failures[["nwb_stop_s", "nwb_next_start_s"]].min(axis=1) - epoch
    before = failures.navigation_start_s < start - CLOCK_ATOL_S
    after = failures[["navigation_stop_s", "feedback_time_s"]].max(axis=1) > upper + CLOCK_ATOL_S
    return {"unix_like_nwb_trial_start": True, "reference_epoch_s_for_diagnostic": epoch,
            "event_bound_failures_after_candidate_epoch_subtraction": int((before | after).sum())}


def audit_file(path, identity, siblings, members, archive, *, cached_paths, temp_root):
    report = {"subject": identity.subject, "session_date": identity.iso_date, "session": identity.stem,
              "hdf5_path": str(path), "hdf5_identity_file_count": len(siblings),
              "pairing_status": pairing_status(members), "nwb_candidate_count": len(members),
              "nwb_candidates": "; ".join(member.filename for member in members),
              "independent_event_clock_status": "not verified: source stimulus timestamps unavailable to this audit",
              "independent_recording_bounds_status": "not verified against source ElectricalSeriesVP"}
    issues, blockers, timing_flags = [], [], []
    event_failures = pd.DataFrame()
    if len(siblings) != 1:
        blockers.append("duplicate HDF5 identity")
    if report["pairing_status"] != "unique":
        blockers.append(report["pairing_status"])
    try:
        with h5py.File(path, "r") as handle:
            metadata = read_binned_metadata(handle, identity)
            report.update(metadata_inventory(metadata, handle))
            for trial in metadata.trials.itertuples(index=False):
                if abs(trial.nav_off_ttl_residual) > metadata.step:
                    timing_flags.append({"session": identity.stem, "trial_id": trial.id, "trial_num": trial.trial_num,
                                         "navigation_stop_time_s": trial.navigation_stop_time,
                                         "derived_feedback_time_s": trial.fdbk_time,
                                         "nav_off_ttl_residual_s": trial.nav_off_ttl_residual,
                                         "flag": "absolute TTL residual exceeds one bin step; trace source, no exclusion"})
            trains = None
            if not blockers:
                member = members[0]
                report["nwb_archive_member"] = member.filename
                report["nwb_archive_crc32"] = f"{member.CRC:08x}"
                report["nwb_source_path_match"] = member.filename == f"001435/{metadata.source_nwb}"
                try:
                    require(report["nwb_source_path_match"], "HDF5 source NWB path differs from unique archive pairing")
                    with local_nwb(archive, member, cached_paths=cached_paths, temp_root=temp_root) as (local, mode):
                        report["nwb_read_mode"] = mode
                        with h5py.File(local, "r") as nwb:
                            behavior = match_behavior(metadata, nwb, checks=report)
                            event_failures = behavior.event_bound_failures.assign(session=identity.stem)
                            if not report["nwb_event_bounds_match"]:
                                blockers.append(f"{len(event_failures)} trial(s) violate NWB event bounds")
                                report.update(epoch_clock_diagnostic(event_failures, metadata.reference_time))
                            trains = spike_trains(nwb, behavior)
                except (BadZipFile, ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
                    blockers.append(f"NWB validation: {exc}")
            activity = inspect_activity(handle, metadata, trains)
            report.update(activity)
            report["covered_fraction"] = activity["covered_bins"] / report["total_bins"]
            report["nonfinite_rate_fraction"] = (activity["nan_rate_cells"] + activity["infinite_rate_cells"]) / (
                report["total_bins"] * report["n_units"])
            blockers.extend(f"{name}={activity[name]}" for name in ACTIVITY_FAILURES if activity.get(name, 0))
            if activity["unknown_coverage_bins"]:
                issues.append("recording coverage unknown")
            if activity["valid_bins_all_units"] < report["total_bins"]:
                issues.append("one or more bins are invalid for the full unit set")
            if trains is not None and not activity.get("spike_recount_cells"):
                issues.append("no spike count cells available for independent recount")
            if timing_flags:
                issues.append(f"{len(timing_flags)} trial(s) with absolute TTL residual greater than one bin step")
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        blockers.append(f"HDF5 validation: {exc}")
    coverage_partial = report.get("valid_bins_all_units", 0) < report.get("total_bins", 0)
    report["validation_status"] = "fail" if blockers else "hold" if coverage_partial else "pass_available_checks"
    report["analysis_readiness"] = ("blocked_validation_failure" if blockers else
                                    "hold_pending_independent_coverage_and_event_verification" if coverage_partial else
                                    "hold_pending_independent_event_and_workflow_validation")
    report["failure_reasons"], report["review_notes"] = "; ".join(blockers), "; ".join(issues)
    return report, timing_flags, event_failures


def loader_example(path, members, archive, out, *, cached_paths, temp_root):
    with local_nwb(archive, members[0], cached_paths=cached_paths, temp_root=temp_root) as (nwb, mode):
        with open_binned_session(path, nwb) as session:
            columns = session.unit_columns()
            first, second = session.trial(0), session.trial(1)
            trials = []
            for trial in (first, second):
                trials.append({"trial_id": int(trial.behavior.id), "trial_num": int(trial.behavior.trial_num),
                               "recorded_animal_is_actor": bool(trial.behavior.recorded_animal_is_actor),
                               "reward": float(trial.behavior.reward), "shape": list(trial.rates_hz.shape),
                               "first_navigation_center_s": float(trial.navigation_bin_center_s[0]),
                               "first_feedback_center_s": float(trial.feedback_bin_center_s[0]),
                               "last_feedback_center_s": float(trial.feedback_bin_center_s[-1]),
                               "feedback_time_s": trial.feedback_time_s, "valid_bins": int(trial.valid_bins.sum())})
            example = {"session": session.metadata.identity.stem, "nwb_read_mode": mode, "n_trials": len(session),
                       "n_units": len(session.units), "good_unit_ids": session.units.unit_id.iloc[columns].tolist(),
                       "mua_unit_ids": session.units.loc[session.units.quality == "mua", "unit_id"].tolist(),
                       "event_time_status": session.event_time_status, "first_two_trials": trials}
    (out / "loader_example.json").write_text(json.dumps(example, indent=2, allow_nan=False) + "\n")
    return example


def write_report(out, rows, *, example, archive_only, malformed):
    status = Counter(row["validation_status"] for row in rows)
    recounted = sum(row.get("spike_recount_cells", 0) for row in rows)
    count_mismatches = sum(row.get("spike_recount_mismatch_cells", 0) for row in rows)
    lines = ["# Full dataset validation audit", "",
             f"Audited {len(rows)} HDF5 files: **{status['pass_available_checks']} passed the available checks**, "
             f"**{status['hold']} held for validity/coverage**, **{status['fail']} failed**. "
             "No session is yet released for full-dataset analysis.", "",
             f"Unique archive matches: {sum(row['pairing_status'] == 'unique' for row in rows)}/{len(rows)}. "
             f"NWB spike recount: **{recounted:,} cell counts checked; {count_mismatches:,} disagreements**.", "",
             "The audit matched exact subject/session identity, metadata, IDs, chronology and labels, and "
             "compared stored rates to counts at the stored floating-point precision. It independently "
             "reconstructed each available count from the corresponding raw NWB unit spikes at the stored "
             "absolute navigation windows using half-open intervals. A count mismatch is reported without "
             "relaxing window edges. The 1 ns tolerance is used only for floating-point timing identities, "
             "not to fit or shift event clocks. Coverage was checked against the binned file's reported "
             "bounds; original ElectricalSeriesVP recording bounds were not independently inspected.", "",
             "Behavioral NWB trial intervals bound the events where available. Embedded feedback bin "
             "coordinates in these files are relative coordinates. The audit checks the HDF5 feedback "
             "formula and final-window gap; it cannot independently confirm absolute navigation or "
             "feedback timestamps without the source stimulus/TTL event ledger. A terminal missing NWB "
             "stop time is reported separately; do not treat it as a clock failure or synthesize a stop.", "",
             "`trial_timing_flags.csv` records every trial whose absolute stored nav-off TTL residual "
             "exceeds one bin step. This is a review flag, not a matching tolerance or an exclusion rule. "
             "A session can pass the available structural checks and still have unresolved event timing.", "",
             "| Session | Trials | Good | MUA | Coverage | Spike-count disagreements | Status |", 
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in rows:
        coverage = row.get("covered_fraction")
        coverage_label = "unknown" if row.get("unknown_coverage_bins") else "—" if coverage is None else f"{coverage:.2%}"
        lines.append(f"| {row['session']} | {row.get('n_trials', '—')} | {row.get('n_good', '—')} | "
                     f"{row.get('n_mua', '—')} | {coverage_label} | {row.get('spike_recount_mismatch_cells', '—')} | "
                     f"{row['validation_status']} |")
    lines += ["", "## Exceptions and timing review", ""]
    for row in rows:
        if row["validation_status"] != "pass_available_checks":
            message = "; ".join(filter(None, (row["failure_reasons"], row["review_notes"])))
            lines.append(f"- **{row['session']}**: {message}")
            remaining = row.get("event_bound_failures_after_candidate_epoch_subtraction")
            if remaining is not None:
                lines.append(f"  Trial start values are Unix-epoch-sized. Subtracting the declared reference epoch "
                             f"leaves {remaining} bound failures among those trials. This diagnostic neither changes "
                             "timestamps nor releases the session.")
    lines += ["", "See `nwb_event_bound_failures.csv` for the affected trial IDs and both time sources. "
              "Passing spike recount in a failing session confirms bin/clock arithmetic at the stored "
              "navigation windows; it does not resolve an event-bound disagreement.", ""]
    flagged = [row for row in rows if row.get("nav_off_ttl_residual_over_one_step_trials")]
    if flagged:
        peak = max(flagged, key=lambda row: row["nav_off_ttl_residual_max_abs_s"])
        total_flags = sum(row["nav_off_ttl_residual_over_one_step_trials"] for row in flagged)
        lines += [f"- {total_flags:,} trial rows in {len(flagged)} sessions have TTL residual flags. Largest absolute residual: "
                  f"{peak['nav_off_ttl_residual_max_abs_s']:.6f} s ({peak['session']}). See the trial ledger."]
    lines += [f"- Archive-only identities without matching binned inputs: {', '.join(archive_only) or 'none'}.",
              f"- Unrecognized `.h5` inputs: {', '.join(malformed) or 'none'}.", "",
              "## Loader demonstration", ""]
    if example:
        first, second = example["first_two_trials"]
        lines += [f"`{example['session']}` opened via `{example['nwb_read_mode']}` with {example['n_trials']} trials and "
                  f"{example['n_units']} units. Trials {first['trial_id']} and {second['trial_id']} contain "
                  f"{first['shape'][0]} and {second['shape'][0]} bins respectively, with first feedback-relative "
                  f"centers {first['first_feedback_center_s']:.6f} s and {second['first_feedback_center_s']:.6f} s. "
                  "See `loader_example.json` for unit IDs, masks, and event coordinate examples."]
    else:
        lines.append("The January 20 example could not be opened under the validation gate.")
    lines += ["", "## Release gate", "",
              "Obtain the per-session stimulus navigation-on/off events, mapped ephys TTLs, lag provenance "
              "and recording bounds. Join by subject/date/trial ID, verify absolute timing with a documented "
              "source-resolution tolerance and adjudicate the flagged residuals and any mismatches. Then "
              "preregister and validate a common, non-interpolated event-window policy on a small set of "
              "sessions with whole-trial/episode splits before running the complete cohort. See "
              "`pipeline_compatibility.md` for the required preprocessing decisions."]
    (out / "validation_report.md").write_text("\n".join(lines) + "\n")


def audit_dataset(binned_dir, archive_path, out, *, cache_dirs=(), temp_root=None):
    """Write an audit inventory and demonstration, without running neural models."""
    out = Path(out)
    paths = sorted(Path(binned_dir).rglob("*.h5"))
    require(bool(paths), f"No HDF5 sessions found in {binned_dir}")
    discovered, malformed, rows, flags, event_failures = defaultdict(list), [], [], [], []
    for path in paths:
        try:
            discovered[file_identity(path, binned=True)].append(path)
        except ValidationError as exc:
            malformed.append(str(path))
            rows.append({"hdf5_path": str(path), "validation_status": "fail", "session": path.name,
                         "pairing_status": "invalid_hdf5_name", "failure_reasons": str(exc), "review_notes": ""})
    cached_paths = [path for directory in cache_dirs for path in sorted(Path(directory).rglob("*.nwb"))]
    with ZipFile(archive_path) as archive:
        by_identity = archive_index(archive)
        archive_only = sorted(identity.stem for identity in by_identity.keys() - discovered.keys())
        for identity, siblings in sorted(discovered.items()):
            for path in siblings:
                row, timing, failures = audit_file(path, identity, siblings, by_identity[identity], archive,
                                                   cached_paths=cached_paths, temp_root=temp_root)
                rows.append(row)
                flags.extend(timing)
                if not failures.empty:
                    event_failures.append(failures)
                print(f"{identity.stem}: {row['validation_status']} {row['failure_reasons']}", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "session_inventory.csv", index=False)
        pd.DataFrame(flags, columns=("session", "trial_id", "trial_num", "navigation_stop_time_s",
                                      "derived_feedback_time_s", "nav_off_ttl_residual_s", "flag")).to_csv(
            out / "trial_timing_flags.csv", index=False)
        failure_columns = ("session", "trial_id", "trial_num", "nwb_start_s", "nwb_stop_s", "nwb_next_start_s",
                           "navigation_start_s", "navigation_stop_s", "feedback_time_s",
                           "navigation_before_start", "event_after_upper_bound")
        failure_table = pd.concat(event_failures, ignore_index=True) if event_failures else pd.DataFrame()
        failure_table.reindex(columns=failure_columns).to_csv(out / "nwb_event_bound_failures.csv", index=False)
        example = None
        for identity in discovered:
            if identity.stem == "sub-Lalo_ses-20230120" and any(
                    row["session"] == identity.stem and row["validation_status"] == "pass_available_checks" for row in rows):
                example = loader_example(discovered[identity][0], by_identity[identity], archive, out,
                                         cached_paths=cached_paths, temp_root=temp_root)
                break
        write_report(out, rows, example=example, archive_only=archive_only, malformed=malformed)
    return rows
