"""Recover array-to-spike-row mappings using exact count fingerprints.

For cumulative counts C[j] and first spike index p, a feasible window start t
obeys s[p+C[j]-1] < t + j*dt <= s[p+C[j]] at every bin boundary.
Intersect these constraints, allowing any clock offset and sub-bin phase.
This identifies NWB spike-train rows, not independently verified cluster IDs.
"""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def feasible_starts(spikes, counts, dt, low=-np.inf, high=np.inf):
    s = np.asarray(spikes, dtype=float)
    c = np.asarray(counts, dtype=float)
    if c.ndim != 1 or not np.isfinite(c).all() or (c < 0).any() or not np.array_equal(c, np.round(c)):
        raise ValueError("Fingerprint requires finite nonnegative integer counts")
    if dt <= 0 or not np.isfinite(dt) or np.any(np.diff(s) < 0) or not np.isfinite(s).all():
        raise ValueError("Sorted finite spike timestamps and positive bin duration required")
    cumulative = np.r_[0, np.cumsum(c.astype(int))]
    padded = np.r_[-np.inf, s, np.inf]
    p = np.arange(max(1, np.searchsorted(s, low, side="left")),
                  min(len(s) - cumulative[-1] + 2, np.searchsorted(s, high, side="right") + 2))
    lo, hi = np.full(len(p), low, dtype=float), np.full(len(p), high, dtype=float)
    for j, n in enumerate(cumulative):
        lo = np.maximum(lo, padded[p + n - 1] - dt * j)
        hi = np.minimum(hi, padded[p + n] - dt * j)
        keep = lo < hi
        p, lo, hi = p[keep], lo[keep], hi[keep]
        if not len(p):
            break
    return list(zip(lo, hi))


def identify_columns(arrays, spikes, dt, n_fingerprints=3, columns=None):
    """Require unique matches in >=3 different trials per column per epoch.

    Optional selected columns retain their original indices. Unexamined columns
    are explicitly -1 in the returned full-width mapping, never guessed.
    """
    records = []
    ncols = next(iter(arrays.values())).shape[2]
    mapping = np.full(ncols, -1, dtype=int)
    selected_columns = np.arange(ncols) if columns is None else np.asarray(columns, int)
    if len(np.unique(selected_columns)) != len(selected_columns) or np.any((selected_columns < 0) | (selected_columns >= ncols)):
        raise ValueError("Invalid fingerprint column identities")
    for col in selected_columns:
        identities = []
        for epoch, x in arrays.items():
            rows = np.flatnonzero(np.isfinite(x[:, :, col]).all(axis=1))
            if len(rows) < n_fingerprints:
                raise ValueError(f"Insufficient fingerprint trials for column {col}")
            totals = x[rows, :, col].sum(axis=1)
            selected = rows[np.argsort(-totals, kind="stable")[:n_fingerprints]]
            for row in selected:
                hits = [(u, lo, hi) for u, s in enumerate(spikes)
                        for lo, hi in feasible_starts(s, x[row, :, col], dt)]
                if len(hits) != 1:
                    raise ValueError(f"Column {col}, {epoch}, trial {row}: {len(hits)} fingerprint matches")
                u, lo, hi = hits[0]
                identities.append(u)
                records.append({"column": col, "epoch": epoch, "trial_row": int(row), "spike_row": u,
                                "window_start_low_seconds": lo, "window_start_high_seconds": hi,
                                "total_spikes": int(x[row, :, col].sum()), "n_matches": len(hits)})
        if len(set(identities)) != 1:
            raise ValueError(f"Inconsistent spike-row mapping for column {col}")
        mapping[col] = identities[0]
    if len(set(mapping[selected_columns])) != len(selected_columns):
        raise ValueError("Multiple columns map to one spike train")
    return np.asarray(mapping), pd.DataFrame(records)


def verify_simultaneous(arrays, spikes, mapping, rows, columns, dt, first_bin):
    """Require one shared exact window start across retained columns on every row."""
    records = []
    if not len(rows) or not len(columns):
        raise ValueError("Empty population")
    if np.any(np.asarray(mapping)[columns] < 0):
        raise ValueError("Unverified spike mapping for a selected column")
    for epoch, x in arrays.items():
        for row in rows:
            if not np.isfinite(x[row][:, columns]).all():
                raise ValueError("Missing values in proposed population")
            anchor = columns[np.argmax(x[row][:, columns].sum(axis=0))]
            candidates = feasible_starts(spikes[mapping[anchor]], x[row, :, anchor], dt)
            for col in columns:
                candidates = [h for lo, hi in candidates
                              for h in feasible_starts(spikes[mapping[col]], x[row, :, col], dt, lo, hi)]
                if not candidates:
                    break
            if len(candidates) != 1:
                raise ValueError(f"Simultaneity unverified: {epoch}, trial row {row}, {len(candidates)} starts")
            lo, hi = candidates[0]
            records.append({"epoch": epoch, "trial_row": int(row), "window_start_low_seconds": lo,
                            "window_start_high_seconds": hi, "event_low_seconds": lo - first_bin,
                            "event_high_seconds": hi - first_bin})
    return pd.DataFrame(records)


def audit_other_columns(arrays, spikes, mapping, event_validation, dt, columns=None):
    """Record exact timing conflicts outside the primary population, without repair."""
    records = []
    for v in event_validation.itertuples():
        x = arrays[v.epoch][v.trial_row]
        candidates = [(v.window_start_low_seconds, v.window_start_high_seconds)]
        available = np.flatnonzero(np.isfinite(x).all(axis=0))
        if columns is not None:
            available = np.intersect1d(available, columns)
        for col in available:
            candidates = [h for lo, hi in candidates for h in feasible_starts(spikes[mapping[col]], x[:, col], dt, lo, hi)]
        records.append({"epoch": v.epoch, "trial_row": v.trial_row, "all_available_columns_share_exact_start": len(candidates) == 1})
    return pd.DataFrame(records)


def verify_reference_files(reference_dir):
    root = Path(reference_dir)
    manifest = json.loads((root / "manifest.json").read_text())
    for entry in manifest["files"]:
        if hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Author reference checksum mismatch: {entry['path']}")
    return manifest


def verify_behavior(trials, reference_dir, events, first_bin, *, behavior_path=None,
                    recorded_agent=1, subject="Lalo"):
    """Validate original labels and row order independently of matching array sizes.

    The behavioral and electrophysiology clocks are distinct. Affine clock fits
    below validate row correspondence, not millisecond event synchronization.
    """
    root = Path(reference_dir)
    b = pd.read_csv(behavior_path if behavior_path is not None else
                    root / "data/social_O_L/20230223/results/moog_events/trial_info.csv")
    if (subject, recorded_agent) not in (("Lalo", 1), ("Offenbach", 0)):
        raise ValueError("Unverified subject/agent identity")
    if len(b) != len(trials) or not b.trial_num.is_unique:
        raise ValueError("Behavioral source does not identify trials uniquely")
    checked = []
    for col in trials.columns:
        if col in b:
            a, bb = trials[col].to_numpy(), b[col].to_numpy()
            equal = np.array_equal(a, bb) if a.dtype.kind in "OUS" else np.allclose(a, bb, atol=1e-12, rtol=0, equal_nan=True)
            if not equal:
                raise ValueError(f"Behavioral source disagrees on {col}")
            checked.append(col)
    if len(checked) < 10 or not np.allclose(trials.start_time, b.trial_start_time, atol=1e-6, rtol=0):
        raise ValueError("Behavioral row mapping insufficient")
    rt = np.array([ast.literal_eval(v)[recorded_agent] for v in b.reaction_time])
    bt = (b.trial_start_time - b.trial_start_time.iloc[0]).to_numpy()
    clock, clock_rows = {}, []
    for epoch, delay in [("choice", rt), ("fdbk", b.reward_time.to_numpy())]:
        ev = events[events.epoch == epoch]
        rows = ev.trial_row.to_numpy(int)
        neural_start = ev[["event_low_seconds", "event_high_seconds"]].mean(axis=1).to_numpy() - delay[rows]
        slope, intercept = np.polyfit(bt[rows], neural_start, 1)
        predicted = slope * bt + intercept
        nearest = np.abs(neural_start[:, None] - predicted[None, :]).argmin(axis=1)
        residual = neural_start - predicted[rows]
        if not np.array_equal(nearest, rows) or np.max(np.abs(residual)) > .2:
            raise ValueError(f"Neural/behavioral trial correspondence unverified for {epoch}")
        clock[epoch] = {"slope": float(slope), "intercept_seconds": float(intercept),
                        "maximum_absolute_residual_seconds": float(np.max(np.abs(residual))),
                        "all_rows_nearest_match": True}
        clock_rows.extend({"epoch": epoch, "trial_row": int(r), "clock_residual_seconds": float(v)} for r, v in zip(rows, residual))
    # Author tdrGetTaskVars/get_rates_per_unit explicitly define L as agent 1.
    return {"matched_columns": checked, "clock_fits": clock,
            f"player_meanings_for_{subject}": {str(i): "actor" if i == recorded_agent else "observer" for i in (0, 1)},
            "labels_source": "pyTdr/tdrGetTaskVars.py:get_task_vars; pyTdr/tdrLoadSessionData.py:get_rates_per_unit",
            "time_coordinate": "bin left edges; -3.0 to 2.9 s, final edge +3.0 s",
            "clock_caveat": "Separate clocks; row correspondence verified, no millisecond synchronization claim"}, pd.DataFrame(clock_rows)
