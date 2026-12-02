"""Fixed physical windows for the provider-synchronized 47-session export.

No clock correction, interpolation, time warping, or overlapping-bin summation.
The existing ragged reader supplies structure and masks; spike timestamps
supply exact feedback-phase bins. All row indices refer to full chronology.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .binned_session import AGENT, CLOCK_ATOL_S, activity_masks, require
from .event_windows import check_split, raw_window_counts
from .tdr_behavior import verify_behavior_definitions


PILOTS = ("sub-Lalo_ses-20230120", "sub-Offenbach_ses-20230120",
          "sub-Lalo_ses-20230228", "sub-Offenbach_ses-20230317")
MIN_UNITS = {"pca": 2, "dpca": 3, "tdr": 3}
MIN_CONDITION = 12
EDGES = {"navigation": np.arange(6) / 10, "feedback": np.arange(7) / 10}


def match_source_behavior(source, labels):
    """Join the entire CSV by trial number and verify original identities."""
    require(source.trial_num.is_unique and len(source) == len(labels),
            "Behavior CSV needs unique trial numbers and complete chronology")
    result = source.set_index("trial_num").reindex(labels.trial_num).reset_index()
    require(not result.trial_idx.isna().any(), "Behavior CSV missing trial number")
    require(np.array_equal(result.trial_idx, labels.id), "CSV/NWB trial ID mismatch")
    for key in ("player", "reward", "choice_a0", "choice_a1", "touched_polls"):
        require(np.array_equal(result[key], labels[key]), f"CSV/NWB mismatch: {key}")
    return result


def physical_window_ledger(metadata, matched):
    """Use HDF5-clock endpoints exclusively, including the next navigation.

    A terminal window lacks a next-trial boundary and stays excluded under
    this conservative pilot policy, even when recording coverage is known.
    NWB trial bounds are historical QC fields only.
    """
    trials = metadata.trials.iloc[matched.hdf5_rows].reset_index(drop=True)
    nav, feedback = trials.navigation_start_time.to_numpy(), trials.fdbk_time.to_numpy()
    require(np.all(np.diff(nav) > 0), "HDF5 events do not preserve behavioral chronology")
    next_nav = np.r_[nav[1:], np.nan]
    ledger = []
    for event, edges in EDGES.items():
        start = nav if event == "navigation" else feedback
        end = start + edges[-1]
        support = (start >= nav - CLOCK_ATOL_S) & (end <= trials.analysis_stop_time + CLOCK_ATOL_S)
        if event == "navigation":
            support &= end <= np.minimum(trials.navigation_stop_time, feedback) + CLOCK_ATOL_S
        covered = metadata.expected_coverage(start, end) == 1
        next_known = np.isfinite(next_nav)
        before_next = next_known & (end <= next_nav + CLOCK_ATOL_S)
        ledger.append(pd.DataFrame({"event": event, "original_row": np.arange(len(trials)),
                                    "hdf5_row": matched.hdf5_rows, "trial_id": matched.trials.id,
                                    "trial_num": matched.trials.trial_num, "anchor_s": start,
                                    "end_s": end, "event_support": support,
                                    "recording_covered": covered, "next_boundary_known": next_known,
                                    "before_next_navigation": before_next,
                                    "physical_eligible": support & covered & before_next}))
    return pd.concat(ledger, ignore_index=True)


def selected_support_qc(handle, metadata, hdf5_row, start, end):
    """Read only stored bins intersecting the requested interval, all units.

    These overlapping windows check stored masks, not the model response.
    Return unit-specific validity so a bad MUA cannot remove a good-only trial.
    """
    trial = metadata.trials.iloc[hdf5_row]
    left = metadata.bin_left[:int(trial.n_bins)] + trial.navigation_start_time
    right = left + metadata.width
    ix = np.flatnonzero((left < end - CLOCK_ATOL_S) & (right > start + CLOCK_ATOL_S))
    if not len(ix):
        return np.zeros(len(metadata.units), bool), dict(nonfinite=0, invalid=0, bins=0)
    sl = slice(int(metadata.offsets[hdf5_row] + ix[0]), int(metadata.offsets[hdf5_row] + ix[-1] + 1))
    rates, counts, coverage = (handle[name][sl] for name in
                               ("firing_rate_hz", "spike_counts", "recording_coverage"))
    finite, _, _, valid = activity_masks(rates, counts, coverage, metadata.width)
    valid &= (coverage == metadata.expected_coverage(left[ix], right[ix]))[:, None]
    continuous = left[ix[0]] <= start + CLOCK_ATOL_S and right[ix[-1]] >= end - CLOCK_ATOL_S
    return valid.all(0) & continuous, dict(nonfinite=int((~finite).sum()),
                                         invalid=int((~valid).sum()), bins=len(ix))


def verify_nonoverlapping_counts(trains, anchors, counts, edges):
    """Independent single-interval check of a disjoint-bin sum, every trial/unit."""
    direct = raw_window_counts(trains, anchors, [edges[0], edges[-1]])[:, 0]
    require(np.array_equal(counts.sum(1), direct), "Disjoint bins disagree with exact physical interval")
    return direct


def verify_stored_samples(session, trains, rows, maximum=12):
    """Small targeted regression check; never repeat the complete spike audit."""
    records = []
    for row in rows[np.linspace(0, len(rows) - 1, min(maximum, len(rows))).astype(int)]:
        trial = session.trial(int(row))
        local = np.unique(np.linspace(0, len(trial.spike_counts) - 1, 7).astype(int))
        exact = np.stack([np.searchsorted(t, trial.absolute_bin_right_s[local], side="left") -
                          np.searchsorted(t, trial.absolute_bin_left_s[local], side="left") for t in trains], axis=-1)
        valid = trial.valid_unit_bins[local]
        require(np.array_equal(exact[valid], trial.spike_counts[local][valid]),
                "Targeted HDF5/spike regression check failed")
        records.append({"original_row": int(row), "trial_id": int(trial.behavior.id),
                        "compared_cells": int(valid.sum()), "mismatch_cells": 0})
    return pd.DataFrame(records)


@dataclass
class PopulationSession:
    identity: object
    metadata: object
    behavior: pd.DataFrame
    definitions: dict
    ledger: pd.DataFrame
    rows: dict
    counts: dict
    populations: dict
    qc: dict
    stored_checks: pd.DataFrame

    @property
    def key(self):
        return self.identity.stem

    def labels(self, rows):
        return self.behavior.iloc[rows][["player", "reward"]].to_numpy(int)

    def support(self):
        trials = self.metadata.trials.iloc[self.behavior.hdf5_row]
        return trials.navigation_start_time.to_numpy(), trials.fdbk_time.to_numpy() + .6


def prepare_population_session(session, trains, source, *, targeted_check=False):
    meta, matched = session.metadata, session._match
    labels = matched.trials
    source = match_source_behavior(source, labels)
    behavior, definitions = verify_behavior_definitions(
        labels, source, recorded_agent=AGENT[meta.identity.subject], subject=meta.identity.subject)
    behavior["hdf5_row"] = matched.hdf5_rows
    behavior["order"] = behavior.array_trial_row / 1000
    behavior["order_squared"] = behavior.order ** 2
    populations = {"good": session.unit_columns(), "good_mua": session.unit_columns(include_mua=True)}
    ledger = physical_window_ledger(meta, matched)
    counts, rows, qc = {}, {}, {}
    for event, edges in EDGES.items():
        table = ledger[ledger.event == event]
        candidates = table.loc[table.physical_eligible, "original_row"].to_numpy(int)
        valid = np.zeros((len(behavior), len(meta.units)), bool)
        details = {"nonfinite": 0, "invalid": 0, "bins": 0}
        for row in table[table.physical_eligible].itertuples(index=False):
            valid[row.original_row], stats = selected_support_qc(
                session._handle, meta, row.hdf5_row, row.anchor_s, row.end_s)
            for field, value in stats.items():
                details[field] += value
        # Read exact phase-aligned nonoverlapping bins once for all populations.
        anchors = table.set_index("original_row").loc[candidates, "anchor_s"].to_numpy()
        exact = raw_window_counts(trains, anchors, edges)
        verify_nonoverlapping_counts(trains, anchors, exact, edges)
        if event == "navigation":
            # HDF5 100-ms windows at steps 0,10,... are exactly disjoint.
            require(abs(meta.width - .1) < CLOCK_ATOL_S and abs(meta.step - .01) < CLOCK_ATOL_S,
                    "Unexpected binning: review the disjoint navigation adapter")
            for position, row in enumerate(candidates):
                hrow = matched.hdf5_rows[row]
                indices = int(meta.offsets[hrow]) + np.arange(5) * 10
                stored = session._handle["spike_counts"][indices]
                use = valid[row]
                require(np.array_equal(stored[:, use], exact[position][:, use]),
                        "Disjoint HDF5 navigation bins disagree with event-phase recount")
                exact[position][:, use] = stored[:, use]
        for population, columns in populations.items():
            keep = valid[candidates][:, columns].all(1) if len(columns) else np.zeros(len(candidates), bool)
            selected = candidates[keep]
            rows[(event, population)] = selected
            counts[(event, population)] = exact[keep][:, :, columns]
            qc[(event, population)] = {**details, "physical_candidates": len(candidates),
                                       "activity_excluded_trials": int((~keep).sum())}
    selected_rows = np.unique(np.concatenate(list(rows.values())))
    checks = verify_stored_samples(session, trains, selected_rows) if targeted_check else pd.DataFrame()
    return PopulationSession(meta.identity, meta, behavior, definitions, ledger,
                             rows, counts, populations, qc, checks)


def eligibility(data, population, method, rows):
    """Predeclared thresholds supplement (never weaken) existing model gates."""
    n = len(data.populations[population])
    require(n >= MIN_UNITS[method], f"{method}: {n} units < minimum {MIN_UNITS[method]}")
    labels = data.labels(rows)
    cells = [int(((labels[:, 0] == r) & (labels[:, 1] == o)).sum()) for r in (1, 0) for o in (1, 0)]
    require(min(cells) >= MIN_CONDITION,
            f"{method}: role/outcome cells {cells}, minimum {MIN_CONDITION}")
    return cells


def check_physical_splits(data, rows, splits):
    starts, ends = data.support()
    for train, test in splits:
        check_split(rows[train], rows[test], starts, ends)
