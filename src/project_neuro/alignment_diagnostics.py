"""Exact, read-only count-boundary diagnostics; no accepted event is invented.

All fitted/accepted starts still come exclusively from feasible_starts and
verify_simultaneous. Boundary evaluations below are counterexamples for QC,
never replacements for NWB timestamps, counts, or failed observations.
"""
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from .nwb_qc import load_session, select_complete
from .spike_validation import feasible_starts, verify_simultaneous


def intersect_intervals(a, b):
    return [(max(lo, ll), min(hi, hh)) for lo, hi in a for ll, hh in b
            if max(lo, ll) < min(hi, hh)]


def column_intersections(sets, columns):
    result = [(-np.inf, np.inf)]
    for column in columns:
        result = intersect_intervals(result, sets[column])
        if not result:
            break
    return result


def boundary_constraints(spikes, counts, reference_boundary, dt=.1):
    """Find the closest local initial-spike-index branch, including infeasibility.

    The reference is an observed constraint bound, NOT an accepted event time.
    Rational arithmetic diagnoses cancellation of binary64 spike values with
    the exact metadata bin duration (100 ms = 1/10 s); it never rescues a fit.
    """
    s = np.asarray(spikes)
    cumulative = np.r_[0, np.cumsum(np.asarray(counts, int))]
    padded = np.r_[-np.inf, s, np.inf]
    p0 = int(np.searchsorted(s, reference_boundary, side="left")) + 1
    candidates = []
    for p in range(max(1, p0 - 2), min(len(s) - cumulative[-1] + 1, p0 + 2) + 1):
        lower = padded[p + cumulative - 1] - np.arange(len(cumulative)) * dt
        upper = padded[p + cumulative] - np.arange(len(cumulative)) * dt
        lo, hi = lower.max(), upper.min()
        distance = max(lo - reference_boundary, reference_boundary - hi, 0.)
        candidates.append((distance, max(lo - hi, 0.), p, lower, upper))
    if not candidates:
        raise ValueError("No local spike-index branch to diagnose")
    _, _, p, lower, upper = min(candidates, key=lambda v: (v[0], v[1]))
    records = []
    duration = Fraction(str(dt))
    for j in range(len(cumulative)):
        for kind, index, value in [("lower_exclusive", p + cumulative[j] - 1, lower[j]),
                                   ("upper_inclusive", p + cumulative[j], upper[j])]:
            spike = padded[index]
            if not np.isfinite(spike):
                continue
            exact = Fraction.from_float(float(spike)) - j * duration
            records.append({"boundary_index": j, "constraint": kind, "spike_index": int(index - 1),
                            "spike_seconds": float(spike), "bound_seconds": float(value),
                            "exact_bound_numerator": str(exact.numerator), "exact_bound_denominator": str(exact.denominator),
                            "binary64_minus_exact_seconds": float(Fraction.from_float(float(value)) - exact),
                            "is_active": bool(value == (lower.max() if kind == "lower_exclusive" else upper.min()))})
    return records


def diagnose_event(arrays, spikes, mapping, columns, row, epoch, reference_boundary, dt=.1):
    """Pairwise certificates, leave-one-column-out checks, all boundary constraints."""
    activity = arrays[epoch][row]
    sets = {int(c): feasible_starts(spikes[mapping[c]], activity[:, c], dt) for c in columns}
    pairs, columns_table, constraints = [], [], []
    for i, c in enumerate(columns):
        remaining = column_intersections(sets, [v for v in columns if v != c])
        columns_table.append({"array_column": int(c), "spike_row": int(mapping[c]),
                              "n_individual_start_intervals": len(sets[c]),
                              "remaining_columns_pass_when_removed": bool(remaining)})
        for d in columns[i + 1:]:
            # Separate single-column impossibility from a conflicting pair.
            if sets[c] and sets[d] and not intersect_intervals(sets[c], sets[d]):
                pairs.append({"column_a": int(c), "column_b": int(d)})
        constraints.extend({"array_column": int(c), "spike_row": int(mapping[c]), **v}
                           for v in boundary_constraints(spikes[mapping[c]], activity[:, c], reference_boundary, dt))
    table = pd.DataFrame(constraints)
    lower = table[(table.constraint == "lower_exclusive") & table.is_active]
    upper = table[(table.constraint == "upper_inclusive") & table.is_active]
    max_lower, min_upper = lower.bound_seconds.max(), upper.bound_seconds.min()
    exact_lower = max(Fraction(int(v.exact_bound_numerator), int(v.exact_bound_denominator))
                      for v in table[table.constraint == "lower_exclusive"].itertuples())
    exact_upper = min(Fraction(int(v.exact_bound_numerator), int(v.exact_bound_denominator))
                      for v in table[table.constraint == "upper_inclusive"].itertuples())
    summary = {"trial_row": row, "epoch": epoch, "n_columns": len(columns),
               "individual_infeasible_columns": ";".join(str(c) for c in columns if not sets[c]),
               "conflicting_pairs": ";".join(f"{v['column_a']}:{v['column_b']}" for v in pairs),
               "lower_limiting_columns": ";".join(str(v) for v in sorted(lower[lower.bound_seconds == max_lower].array_column.unique())),
               "upper_limiting_columns": ";".join(str(v) for v in sorted(upper[upper.bound_seconds == min_upper].array_column.unique())),
               "binary64_intersection_width_seconds": float(min_upper - max_lower),
               "rational_intersection_width_seconds": float(exact_upper - exact_lower),
               "maximum_binary64_bound_roundoff_seconds": float(table.binary64_minus_exact_seconds.abs().max()),
               "shared_start_verified": bool(column_intersections(sets, columns))}
    return summary, pd.DataFrame(columns_table), pd.DataFrame(pairs, columns=["column_a", "column_b"]), table


def diagnose_six(root, output_dir):
    """Read pinned input and archived identities; independently recompute failures."""
    from .session_analysis import session_specs
    root, out = Path(root), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summaries, columns_records, pair_records, constraint_records, neighbors = [], [], [], [], []
    for spec in session_specs(root)[1:3]:
        arrays, trials, _, spikes, _ = load_session(spec.nwb_path)
        previous = root / "results/multisession_validation" / spec.key / "audit"
        identities = pd.read_csv(previous / "population_identities.csv").query("population == 'coverage90'")
        rows, columns = select_complete(arrays, .9)
        np.testing.assert_array_equal(columns, identities.array_column)
        mapping = np.full(arrays["fdbk"].shape[2], -1, int)
        mapping[columns] = identities.nwb_spike_row.to_numpy()
        failures = pd.read_csv(previous / "alignment_failures.csv")
        for failure in failures.itertuples():
            summary, ct, pairs, bounds = diagnose_event(arrays, spikes, mapping, columns,
                                                       failure.trial_row, failure.epoch, failure.intersection_lower)
            summary.update({"session": spec.key, "nwb_trial_id": int(trials.id.iloc[failure.trial_row]),
                            "trial_num": int(trials.trial_num.iloc[failure.trial_row])})
            summaries.append(summary)
            for table, dest in [(ct, columns_records), (pairs, pair_records), (bounds, constraint_records)]:
                dest.extend({"session": spec.key, "trial_row": failure.trial_row, "epoch": failure.epoch, **v} for v in table.to_dict("records"))
            for row in range(max(0, failure.trial_row - 2), min(len(trials), failure.trial_row + 3)):
                for epoch in arrays:
                    status = "missing activity"
                    if np.isfinite(arrays[epoch][row][:, columns]).all():
                        try:
                            verify_simultaneous({epoch: arrays[epoch]}, spikes, mapping, [row], columns, .1, -3.)
                            status = "pass"
                        except ValueError:
                            status = "fail"
                    neighbors.append({"session": spec.key, "focal_failure_row": failure.trial_row,
                                      "trial_row": row, "epoch": epoch, "status": status})
    result = pd.DataFrame(summaries)
    for name, table in [("failure_summary", result), ("column_checks", pd.DataFrame(columns_records)),
                        ("conflicting_pairs", pd.DataFrame(pair_records)), ("boundary_constraints", pd.DataFrame(constraint_records)),
                        ("neighbor_checks", pd.DataFrame(neighbors))]:
        table.to_csv(out / f"{name}.csv", index=False)
    return result


def audit_localization(root, output_dir):
    """Audit all four populations BEFORE fitting any newly recovered activity.

    A failed neural observation never implies unavailable behavioral choices.
    This function only tests quality and source/event mapping, never TDR.
    """
    import json
    from .session_analysis import session_specs, prepare_session, dump
    from .spike_validation import verify_behavior
    root, out = Path(root), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for spec in session_specs(root):
        destination = out / spec.key
        try:
            prepared = prepare_session(root, spec, destination)
            rows = prepared.rows
            summary.append({"session": spec.key, "n_candidate_trials": len(rows), "n_failed_trials": 0,
                            "n_retained_trials": len(rows), "fraction_failed": 0., "eligible_for_trial_qc": True,
                            "reason": "all candidate trials pass; existing results retained"})
            continue
        except ValueError:
            state = json.loads((destination / "audit_status.json").read_text())
            if state.get("stage") != "simultaneous_event_alignment":
                summary.append({"session": spec.key, "eligible_for_trial_qc": False, "reason": state.get("reason")})
                continue
        failures = pd.read_csv(destination / "alignment_failures.csv")
        events = pd.read_csv(destination / "partially_verified_events.csv")
        arrays, trials, _, _, _ = load_session(spec.nwb_path)
        rows, columns = select_complete(arrays, .90)
        failed = np.sort(failures.trial_row.unique())
        retained = np.setdiff1d(rows, failed)
        clean = events[events.trial_row.isin(retained)].copy()
        reason = "isolated failed rows; all remaining exact starts and original behavioral row correspondence verified"
        eligible = len(failed) / len(rows) <= .01 and len(clean) == len(arrays) * len(retained)
        try:
            alignment, clocks = verify_behavior(trials, root / "data/reference/chen_2026", clean, -3.,
                                                behavior_path=spec.behavior_path, recorded_agent=spec.agent, subject=spec.subject)
            dump(destination / "remaining_behavior_alignment.json", alignment)
            clocks.to_csv(destination / "remaining_clock_residuals.csv", index=False)
        except ValueError as exc:
            eligible, reason = False, f"systematic correspondence remains unverified: {exc}"
        summary.append({"session": spec.key, "n_candidate_trials": len(rows), "n_failed_trials": len(failed),
                        "n_retained_trials": len(retained), "fraction_failed": len(failed) / len(rows),
                        "eligible_for_trial_qc": eligible, "reason": reason,
                        "excluded_original_rows": ";".join(str(v) for v in failed)})
    result = pd.DataFrame(summary)
    result.to_csv(out / "localization_summary.csv", index=False)
    return result
