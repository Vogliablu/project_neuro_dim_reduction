"""Validated, lazy adapter for navigation-to-feedback, ragged binned sessions."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd


AGENT = {"Lalo": 1, "Offenbach": 0}
CLOCK_ATOL_S = 1e-9
FEEDBACK_FORMULA = "navigation_stop_time - display_lag_s + nav_off_ttl_residual"
CORRECTED_FEEDBACK_FORMULA = (FEEDBACK_FORMULA +
    "; for nav_off_ttl_residual > 1.0 s use navigation_stop_time - display_lag_s")
WINDOW_BOUNDS = "[left, right), full windows only, first left edge at navigation_start_time"
TRIAL_FIELDS = ("id", "trial_num", "actor_agent", "n_bins", "n_recorded_bins",
                "navigation_start_time", "navigation_stop_time", "fdbk_time",
                "analysis_stop_time", "nav_off_ttl_residual")
UNIT_FIELDS = ("unit_id", "quality", "original_cluster_id", "unit_name")
EVENT_TIME_STATUS = "HDF5 formula and NWB trial bounds checked; stimulus timestamps not independently verified"
PROVIDER_CLOCK_PROVENANCE = (
    "Provider confirms updated HDF5 navigation_start_time and fdbk_time are synchronized "
    "to the Open Ephys spike clock; source timestamps used unchanged. "
    "This is provider provenance, not an independent TTL test."
)


class ValidationError(ValueError):
    """The dataset cannot be used under the adapter's declared schema."""


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


@dataclass(frozen=True, order=True)
class SessionIdentity:
    subject: str
    date: str

    @property
    def stem(self):
        return f"sub-{self.subject}_ses-{self.date}"

    @property
    def iso_date(self):
        return datetime.strptime(self.date, "%Y%m%d").date().isoformat()


def file_identity(path, *, binned):
    suffix = r"_binned\.h5" if binned else r"(?:_behavior)?\.nwb"
    match = re.fullmatch(r"sub-(Lalo|Offenbach)_ses-([0-9]{8})" + suffix, Path(path).name)
    if match is None:
        raise ValidationError(f"Unrecognized session filename: {path}")
    identity = SessionIdentity(*match.groups())
    try:
        identity.iso_date
    except ValueError as exc:
        raise ValidationError(f"Invalid session date in {path}") from exc
    return identity


def table_column(group, name, length=None, *, integer=False):
    dataset = group[name]
    require(dataset.ndim == 1 and (length is None or len(dataset) == length),
            f"Invalid column shape: {dataset.name}")
    values = dataset[:]
    if integer:
        require(values.dtype.kind in "iu", f"Expected integer IDs/counts: {dataset.name}")
        return values.astype(np.int64)
    if values.dtype.kind in "SO":
        return np.array([decode(value) for value in values])
    return values


def unique_index(values, name):
    index = pd.Index(values)
    require(index.is_unique, f"Duplicate {name}")
    return index


def reconstruct_offsets(lengths, offsets, total):
    """Validate offsets against lengths and flattened array extent."""
    require(lengths.ndim == offsets.ndim == 1 and lengths.dtype.kind in "iu"
            and offsets.dtype.kind in "iu", "Trial lengths and offsets must be integer vectors")
    require(len(lengths) > 0 and np.all(lengths > 0), "Each trial must contain at least one bin")
    rebuilt = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    require(np.array_equal(offsets, rebuilt) and rebuilt[-1] == total,
            "trial_bin_offsets does not reconstruct trials/n_bins or activity extent")
    return rebuilt


@dataclass
class BinnedMetadata:
    identity: SessionIdentity
    trials: pd.DataFrame
    units: pd.DataFrame
    offsets: np.ndarray
    bin_left: np.ndarray
    bin_center: np.ndarray
    width: float
    step: float
    reference_time: str
    source_nwb: str
    recording_bounds: tuple | None
    timing: dict

    def absolute_windows(self, rows, local_bins):
        left = self.trials.navigation_start_time.to_numpy()[rows] + self.bin_left[local_bins]
        return left, left + self.width

    def expected_coverage(self, left, right):
        if self.recording_bounds is None:
            return np.full(len(left), -1, dtype=np.int8)
        start, stop = self.recording_bounds
        return (left >= start - CLOCK_ATOL_S) & (right <= stop + CLOCK_ATOL_S)


def read_binned_metadata(handle, identity):
    attrs = handle.attrs
    require((decode(attrs["subject_id"]), decode(attrs["session_id"])) == (identity.subject, identity.date),
            "HDF5 subject/session attributes disagree with filename")
    require(decode(attrs["data_axes"]) == "concatenated_trial_bins, unit", "Unexpected HDF5 activity axes")
    require(decode(attrs["window_bounds"]) == WINDOW_BOUNDS, "Unsupported bin edge convention")
    width, step = float(attrs["bin_width_s"]), float(attrs["bin_step_s"])
    require(np.isfinite([width, step]).all() and 0 < step <= width, "Invalid bin width or step")
    rates, counts, coverage = (handle[name] for name in ("firing_rate_hz", "spike_counts", "recording_coverage"))
    require(rates.ndim == 2 and counts.shape == rates.shape and rates.dtype.kind == "f"
            and counts.dtype.kind == "i" and coverage.shape == (rates.shape[0],)
            and coverage.dtype.kind == "i", "Invalid activity or coverage layout/dtype")
    total, n_units = rates.shape
    require(n_units > 0, "No binned units")
    trial_group, unit_group = handle["trials"], handle["units"]
    trial_ids = table_column(trial_group, "id", integer=True)
    trials = pd.DataFrame({name: table_column(trial_group, name, len(trial_ids), integer=index < 5)
                           for index, name in enumerate(TRIAL_FIELDS)})
    units = pd.DataFrame({name: table_column(unit_group, name, n_units, integer=name == "unit_id")
                          for name in UNIT_FIELDS})
    unique_index(trials.id, "HDF5 trial IDs")
    unique_index(trials.trial_num, "HDF5 trial numbers")
    unique_index(units.unit_id, "HDF5 unit IDs")
    require(trials.actor_agent.isin([0, 1]).all(), "Invalid HDF5 actor agent")
    require(units.quality.isin(["good", "mua"]).all(), "Unexpected HDF5 unit quality")
    lengths = trials.n_bins.to_numpy()
    offsets = reconstruct_offsets(lengths, table_column(handle, "trial_bin_offsets", integer=True), total)
    left = table_column(handle, "bin_start_from_navigation_start_s")
    center = table_column(handle, "bin_center_from_navigation_start_s", len(left))
    require(len(left) >= lengths.max() and np.isfinite(left).all() and np.isfinite(center).all()
            and np.allclose(left, np.arange(len(left)) * step, atol=CLOCK_ATOL_S, rtol=0)
            and np.allclose(center, left + width / 2, atol=CLOCK_ATOL_S, rtol=0), "Invalid navigation bin coordinates")
    start, stop, feedback, end, residual = trials[list(TRIAL_FIELDS[5:])].to_numpy().T
    lag = float(attrs["display_lag_s"])
    post = float(attrs["post_fdbk_duration_s"])
    require(np.isfinite(np.r_[start, stop, feedback, end, residual, lag, post]).all()
            and post > 0 and lag >= 0 and np.all((start < stop) & (start < feedback) & (feedback < end)),
            "Missing or misordered HDF5 event times")
    formula = decode(attrs["feedback_formula"])
    require(formula in (FEEDBACK_FORMULA, CORRECTED_FEEDBACK_FORMULA), "Unsupported feedback timestamp provenance")
    corrected = np.zeros(len(stop), dtype=bool)
    if formula == CORRECTED_FEEDBACK_FORMULA:
        require(attrs.get("feedback_correction_residual_threshold_s") == 1.0,
                "Invalid declared feedback correction threshold")
        corrected = residual > 1.0
        require(attrs.get("feedback_corrected_trial_count") == corrected.sum(),
                "Declared corrected feedback trial count disagrees with residuals")
    feedback_error = np.abs(feedback - (stop - lag + np.where(corrected, 0., residual)))
    endpoint_gap = end - (start + left[lengths - 1] + width)
    require(np.max(feedback_error) <= CLOCK_ATOL_S and np.allclose(end, feedback + post, atol=CLOCK_ATOL_S, rtol=0),
            "Feedback or analysis end disagrees with the declared formula")
    require(np.all((endpoint_gap >= -CLOCK_ATOL_S) & (endpoint_gap < step)),
            "Last full window does not end within one bin step of the analysis end")
    bins_recorded = trials.n_recorded_bins.to_numpy()
    require(np.all((bins_recorded >= -1) & (bins_recorded <= lengths)), "Invalid per-trial recording counts")
    recording = (attrs.get("recording_start_time_s"), attrs.get("recording_stop_time_s"))
    if recording == (None, None):
        recording = None
    else:
        require(None not in recording and np.isfinite(recording).all() and recording[0] < recording[1],
                "Invalid recording bounds")
    return BinnedMetadata(identity, trials, units, offsets, left, center, width, step,
                          decode(attrs["timestamps_reference_time"]), decode(attrs["source_units_nwb"]),
                          recording, {"feedback_corrected_trials": int(corrected.sum()),
                                      "feedback_formula_max_error_s": float(feedback_error.max()),
                                      "endpoint_gap_min_s": float(endpoint_gap.min()),
                                      "endpoint_gap_max_s": float(endpoint_gap.max()),
                                      "nav_off_ttl_residual_max_abs_s": float(np.max(np.abs(residual))),
                                      "nav_off_ttl_residual_over_one_step_trials": int(np.sum(np.abs(residual) > step))})


@dataclass
class MatchedBehavior:
    trials: pd.DataFrame
    hdf5_rows: np.ndarray
    nwb_unit_rows: np.ndarray
    checks: dict
    event_bound_failures: pd.DataFrame


def match_behavior(metadata, nwb, *, checks=None):
    """Verify exact identities, then expose the full NWB chronology by trial ID."""
    if checks is None:
        checks = {}

    def check(name, condition, detail):
        checks[name] = bool(condition)
        require(condition, detail)

    identity = metadata.identity
    session_fields = [decode(nwb[key][()]) for key in ("general/session_id", "session_id") if key in nwb]
    check("nwb_identity_match", decode(nwb["general/subject/subject_id"][()]) == identity.subject
          and bool(session_fields) and all(value == identity.date for value in session_fields),
          "NWB internal subject/session metadata disagrees with the matched identity")
    check("timestamp_reference_match", decode(nwb["timestamps_reference_time"][()]) == metadata.reference_time,
          "HDF5 and NWB timestamp references differ")
    trial_group, unit_group = nwb["intervals/trials"], nwb["units"]
    ids = table_column(trial_group, "id", integer=True)
    numbers = table_column(trial_group, "trial_num", len(ids), integer=True)
    actors = table_column(trial_group, "player", len(ids), integer=True)
    start = table_column(trial_group, "start_time", len(ids))
    stop = table_column(trial_group, "stop_time", len(ids))
    unique_index(ids, "NWB trial IDs")
    unit_ids = table_column(unit_group, "id", integer=True)
    unit_rows = unique_index(unit_ids, "NWB unit IDs").get_indexer(metadata.units.unit_id)
    checks["nwb_trials"], checks["nwb_units"] = len(ids), len(unit_ids)
    checks["missing_unit_ids"] = ", ".join(map(str, metadata.units.unit_id[unit_rows < 0]))
    rows = unique_index(metadata.trials.id, "HDF5 trial IDs").get_indexer(ids)
    check("trial_ids_match", len(ids) == len(metadata.trials) and np.all(rows >= 0),
          "HDF5/NWB trial ID sets differ")
    trials = metadata.trials.iloc[rows]
    check("trial_numbers_match", np.array_equal(numbers, trials.trial_num), "Trial numbers disagree by trial ID")
    check("actor_agents_match", np.array_equal(actors, trials.actor_agent), "Actor/observer agents disagree by trial ID")
    check("behavior_chronology_match", np.array_equal(numbers, np.arange(1, len(ids) + 1))
          and np.isfinite(start).all() and np.all(np.diff(start) > 0),
          "NWB rows do not constitute the full ordered, consecutive behavioral chronology")
    checks["hdf5_storage_order_matches_nwb"] = bool(np.array_equal(rows, np.arange(len(ids))))
    check("unit_ids_match", np.all(unit_rows >= 0), "HDF5 unit IDs missing from NWB")
    for name in UNIT_FIELDS[1:]:
        values = table_column(unit_group, name, len(unit_ids))[unit_rows]
        check(f"unit_{name}_match", np.array_equal(values, metadata.units[name]), f"Unit {name} disagrees by ID")

    nav = trials.navigation_start_time.to_numpy()
    nav_stop = trials.navigation_stop_time.to_numpy()
    feedback = trials.fdbk_time.to_numpy()
    next_start = np.r_[start[1:], np.inf]
    available_stop = np.where(np.isnan(stop), np.inf, stop)
    upper_bound = np.minimum(available_stop, next_start)
    start_error = start - nav
    stop_error = np.maximum(nav_stop, feedback) - upper_bound
    before_start = start_error > CLOCK_ATOL_S
    after_stop = stop_error > CLOCK_ATOL_S
    failed = before_start | after_stop | np.isinf(stop)
    checks["nwb_missing_trial_stop_times"] = int(np.isnan(stop).sum())
    checks["nwb_trials_without_event_upper_bound"] = int(np.isposinf(upper_bound).sum())
    checks["nwb_event_bound_failure_trials"] = int(failed.sum())
    checks["nwb_navigation_before_trial_trials"] = int(before_start.sum())
    checks["nwb_event_after_trial_trials"] = int(after_stop.sum())
    checks["nwb_worst_navigation_before_trial_s"] = float(start_error[before_start].max()) if before_start.any() else 0.
    valid_overruns = stop_error[after_stop & np.isfinite(stop_error)]
    checks["nwb_worst_event_after_trial_s"] = float(valid_overruns.max()) if len(valid_overruns) else 0.
    checks["nwb_event_bounds_match"] = not failed.any()
    failures = pd.DataFrame({"trial_id": ids[failed], "trial_num": numbers[failed],
                             "nwb_start_s": start[failed], "nwb_stop_s": stop[failed],
                             "nwb_next_start_s": np.where(np.isfinite(next_start), next_start, np.nan)[failed],
                             "navigation_start_s": nav[failed], "navigation_stop_s": nav_stop[failed],
                             "feedback_time_s": feedback[failed], "navigation_before_start": before_start[failed],
                             "event_after_upper_bound": after_stop[failed]})
    labels = pd.DataFrame({name: table_column(trial_group, name, len(ids))
                           for name, dataset in trial_group.items()
                           if isinstance(dataset, h5py.Dataset) and dataset.shape == ids.shape
                           and dataset.dtype.kind in "biufSO"})
    labels.insert(0, "hdf5_row", rows)
    labels.insert(1, "recorded_animal_is_actor", actors == AGENT[identity.subject])
    return MatchedBehavior(labels, rows, unit_rows, checks, failures)


def activity_masks(rates, counts, coverage, width):
    finite = np.isfinite(rates)
    present = finite & (counts >= 0)
    exact_rate = rates == (counts.astype(np.float64) / width).astype(rates.dtype)
    valid = (coverage[:, None] == 1) & present & exact_rate
    return finite, present, exact_rate, valid


@dataclass(frozen=True)
class TrialActivity:
    nwb_row: int
    hdf5_row: int
    behavior: pd.Series
    rates_hz: np.ndarray
    spike_counts: np.ndarray
    absolute_bin_left_s: np.ndarray
    absolute_bin_right_s: np.ndarray
    navigation_bin_left_s: np.ndarray
    navigation_bin_center_s: np.ndarray
    feedback_bin_left_s: np.ndarray
    feedback_bin_center_s: np.ndarray
    navigation_start_s: float
    navigation_stop_s: float
    feedback_time_s: float
    recording_coverage: np.ndarray
    coverage_consistent: np.ndarray
    valid_unit_bins: np.ndarray

    @property
    def valid_bins(self):
        return self.valid_unit_bins.all(axis=1)

    @property
    def complete(self):
        return bool(self.valid_bins.all())


class BinnedSession:
    """Read trial slices within an open session; preserve source values and masks.

    Use the audit's spike reconstruction gate and independent event evidence for
    analysis eligibility. A validity mask here describes coverage and stored
    rate/count consistency, and does not certify the underlying event clock.
    """

    event_time_status = EVENT_TIME_STATUS

    def __init__(self, handle, metadata, match, *, provider_synchronized=False):
        self._handle, self.metadata, self._match = handle, metadata, match
        if provider_synchronized:
            self.event_time_status = PROVIDER_CLOCK_PROVENANCE

    @property
    def behavior(self):
        return self._match.trials.copy()

    @property
    def units(self):
        return self.metadata.units.copy()

    def unit_columns(self, *, include_mua=False):
        qualities = ["good", "mua"] if include_mua else ["good"]
        return np.flatnonzero(self.metadata.units.quality.isin(qualities))

    def __len__(self):
        return len(self._match.trials)

    def trial(self, nwb_row):
        if not isinstance(nwb_row, (int, np.integer)) or not 0 <= nwb_row < len(self):
            raise IndexError("Trial row must be a valid, zero-based NWB row")
        row = int(self._match.hdf5_rows[nwb_row])
        meta = self.metadata.trials.iloc[row]
        bins = slice(*self.metadata.offsets[row:row + 2])
        rates, counts, coverage = (self._handle[name][bins] for name in
                                   ("firing_rate_hz", "spike_counts", "recording_coverage"))
        _, _, _, valid = activity_masks(rates, counts, coverage, self.metadata.width)
        left = self.metadata.bin_left[:int(meta.n_bins)].copy()
        center = self.metadata.bin_center[:int(meta.n_bins)].copy()
        absolute = float(meta.navigation_start_time) + left
        right = absolute + self.metadata.width
        coverage_consistent = coverage == self.metadata.expected_coverage(absolute, right)
        valid &= coverage_consistent[:, None]
        shift = float(meta.navigation_start_time - meta.fdbk_time)
        return TrialActivity(nwb_row, row, self._match.trials.iloc[nwb_row].copy(), rates, counts,
                             absolute, right, left, center, left + shift, center + shift,
                             float(meta.navigation_start_time), float(meta.navigation_stop_time),
                             float(meta.fdbk_time), coverage, coverage_consistent, valid)

    def __iter__(self):
        return (self.trial(row) for row in range(len(self)))


@contextmanager
def open_binned_session(binned_path, nwb_path, *, provider_synchronized=False):
    """Open a paired session, retaining the historical strict gate by default.

    Explicit provider provenance permits NWB-bound conflicts, which remain in
    ``session._match`` for reporting. Identity/structure/coverage checks remain
    mandatory; this option never adjusts any source timestamp.
    """
    identity = file_identity(binned_path, binned=True)
    require(file_identity(nwb_path, binned=False) == identity, "HDF5/NWB filename identities differ")
    with h5py.File(binned_path, "r") as handle, h5py.File(nwb_path, "r") as nwb:
        metadata = read_binned_metadata(handle, identity)
        require(Path(metadata.source_nwb).name == Path(nwb_path).name, "HDF5 declared source NWB filename differs")
        matched = match_behavior(metadata, nwb)
        if not provider_synchronized:
            require(matched.checks["nwb_event_bounds_match"], "Navigation or feedback falls outside its NWB trial interval")
        yield BinnedSession(handle, metadata, matched, provider_synchronized=provider_synchronized)
