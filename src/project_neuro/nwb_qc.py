"""Read the actual HDF5 schema and diagnose candidate [trial, bin, column] arrays.

The stored ndx-binned-spikes dimension declaration is inconsistent with this
asset. Loading and QC alone do NOT certify its axes, units, or trial alignment.
"""
from pathlib import Path
import json

import h5py
import numpy as np
import pandas as pd


def decode(value):
    return value.decode() if isinstance(value, bytes) else value


def load_session(path):
    with h5py.File(path, "r") as f:
        trials = pd.DataFrame({k: [decode(v) for v in d[:]] for k, d in f["intervals/trials"].items()})
        units = pd.DataFrame({k: [decode(v) for v in d[:]] for k, d in f["units"].items()
                              if k not in {"spike_times", "spike_times_index"}})
        ix = f["units/spike_times_index"][:]
        spikes = [np.sort(s) for s in np.split(f["units/spike_times"][:], ix[:-1])]
        arrays, meta = {}, {}
        for name in ("choice", "fdbk"):
            g = f[f"processing/ecephys/{name}"]
            arrays[name] = g["data"][:]
            meta[name] = {"shape": list(g["data"].shape), "fields": list(g),
                          "bin_width_seconds": float(g.attrs["bin_width_in_milliseconds"]) / 1000,
                          "first_bin_seconds": float(g.attrs["milliseconds_from_event_to_first_bin"]) / 1000,
                          "units_region_present": "units_region" in g,
                          "event_timestamps": g["event_timestamps"][:].tolist()}
        schema = json.loads(f["specifications/ndx-binned-spikes/0.1.0/ndx-binned-spikes.extensions"][()])
        info = {"path": str(Path(path)), "nwb_version": decode(f.attrs["nwb_version"]),
                "identifier": decode(f["identifier"][()]), "subject": decode(f["general/subject/subject_id"][()]),
                "session_id": decode(f["general/session_id"][()]),
                "session_start_time": decode(f["session_start_time"][()]),
                "trial_columns": list(trials.columns), "n_trials": len(trials), "n_units": len(units),
                "processing": {k: list(v) for k, v in f["processing"].items()},
                "acquisition": list(f["acquisition"]), "arrays": meta,
                "binned_spikes_embedded_schema": schema,
                "n_spikes_annotation_mismatches": int(np.sum(units.n_spikes.to_numpy() != [len(s) for s in spikes]))}
    return arrays, trials, units, spikes, info


def validate_candidate_shape(arrays, n_trials, timepoints):
    """Check internal consistency; semantic verification is a separate step."""
    shapes = {x.shape for x in arrays.values()}
    if len(shapes) != 1:
        raise ValueError("Epoch shapes differ")
    for x in arrays.values():
        if x.ndim != 3 or x.shape[:2] != (n_trials, len(timepoints)):
            raise ValueError("Candidate layout must be [trial, bin, column]")
        if np.isinf(x).any():
            raise ValueError("Infinite activity")


def missingness(arrays):
    summary, columns, trial_rows, bins = {}, [], [], []
    masks = {}
    for name, x in arrays.items():
        mask = np.isfinite(x)
        masks[name] = mask
        complete = mask.all(axis=1)
        summary[name] = {"shape": list(x.shape), "nan_count": int(np.isnan(x).sum()),
                         "nan_fraction": float(np.isnan(x).mean()), "infinite_count": int(np.isinf(x).sum()),
                         "partial_trial_column_timecourses": int(np.sum(complete != mask.any(axis=1))),
                         "fully_missing_trial_rows": np.flatnonzero(~mask.any(axis=(1, 2))).tolist(),
                         "complete_all_column_trials": int(mask.all(axis=(1, 2)).sum()),
                         "distinct_trial_column_masks": int(len(np.unique(complete, axis=0)))}
        for c in range(x.shape[2]):
            columns.append({"epoch": name, "column": c, "finite_fraction": float(mask[:, :, c].mean()),
                            "complete_trials": int(complete[:, c].sum())})
        for r in range(len(x)):
            trial_rows.append({"epoch": name, "trial_row": r, "complete_columns": int(complete[r].sum()),
                               "finite_fraction": float(mask[r].mean())})
        for b in range(x.shape[1]):
            bins.append({"epoch": name, "bin": b, "finite_fraction": float(mask[:, b].mean())})
    summary["choice_fdbk_masks_identical"] = bool(np.array_equal(masks["choice"], masks["fdbk"]))
    return summary, pd.DataFrame(columns), pd.DataFrame(trial_rows), pd.DataFrame(bins)


def select_complete(arrays, threshold):
    """Select shared columns by pooled coverage, then joint complete trials.

    No imputation. A retained trial must have every bin and column in BOTH
    epochs. This prevents changing population or trial composition by epoch.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("Coverage threshold outside [0, 1]")
    masks = [np.isfinite(x) for x in arrays.values()]
    coverage = np.min([m.mean(axis=(0, 1)) for m in masks], axis=0)
    columns = np.flatnonzero(coverage >= threshold)
    rows = np.array([], dtype=int)
    if len(columns):
        rows = np.flatnonzero(np.logical_and.reduce([m[:, :, columns].all(axis=(1, 2)) for m in masks]))
    return rows, columns


def retention_table(arrays, thresholds=(1., .98, .95, .9, .8, .5, 0.)):
    table = []
    n = len(next(iter(arrays.values())))
    for t in thresholds:
        rows, cols = select_complete(arrays, t)
        table.append({"minimum_column_coverage": t, "n_columns": len(cols), "n_complete_joint_trials": len(rows),
                      "trials_excluded": n - len(rows), "retained_trial_fraction": len(rows) / n,
                      "columns": ";".join(map(str, cols))})
    return pd.DataFrame(table)
