"""Data-quality-only exclusions with distinct neural and behavioral availability."""
import numpy as np
import pandas as pd

from .tdr_behavior import phase_behavior

MAX_EXCLUSION_FRACTION = .01


def quality_trial_selection(candidate_rows, failed_events, maximum_fraction=MAX_EXCLUSION_FRACTION):
    """Exclude whole original rows, never collapse behavioral time or alter units.

    Call only with a full unchanged exact-alignment scan. Inputs deliberately
    contain no neural regression results, reward labels or role indicators.
    """
    rows = np.asarray(candidate_rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or len(np.unique(rows)) != len(rows) or not len(rows):
        raise ValueError("Unique original integer candidate rows required")
    if not 0 <= maximum_fraction <= MAX_EXCLUSION_FRACTION:
        raise ValueError("Cannot relax the prespecified 1% localization gate")
    raw_failures = np.asarray(failed_events.trial_row if len(failed_events) else [])
    if raw_failures.ndim != 1 or (len(raw_failures) and raw_failures.dtype.kind not in "iu"):
        raise ValueError("Failure records require original integer trial rows")
    failed = raw_failures.astype(int)
    excluded = np.unique(failed)
    if not np.isin(excluded, rows).all():
        raise ValueError("Failure refers to a row outside the candidate population")
    if len(excluded) / len(rows) > maximum_fraction:
        raise ValueError("Failure rate exceeds localization gate; keep session blocked")
    return np.setdiff1d(rows, excluded), excluded


def rebuild_qc_behavior(full_behavior, excluded_neural_rows, conservative=False):
    """Known behavioral events survive loss of a neural observation by default.

    Conservative sensitivity additionally treats excluded rows as behavioral
    barriers. All phase-specific CV reconstructions honor behavior_available.
    """
    original_rows = full_behavior.array_trial_row.to_numpy()
    if not np.array_equal(original_rows, np.arange(len(full_behavior))):
        raise ValueError("Need full original behavioral sequence, never retained neural rows")
    excluded = np.asarray(excluded_neural_rows, int)
    if not np.isin(excluded, original_rows).all():
        raise ValueError("Unknown excluded behavioral identity")
    result = full_behavior.copy()
    result["neural_qc_excluded"] = np.isin(original_rows, excluded)
    result["behavior_available"] = ~result.neural_qc_excluded if conservative else True
    return phase_behavior(result, np.ones(len(result), bool))


def dependency_audit(primary, censored, retained_rows, excluded_rows):
    """Quantify exactly which labels depend on known excluded neural-row behavior."""
    excluded = np.asarray(excluded_rows, int)
    records = []
    for row in retained_rows:
        original, sensitivity = primary.iloc[row], censored.iloc[row]
        endpoint, anchor = int(original.switch_endpoint), int(original.history_anchor)
        crosses = endpoint > row and np.any((excluded >= row) & (excluded <= endpoint))
        history_crosses = anchor >= 0 and np.any((excluded >= anchor) & (excluded <= row))
        records.append({"array_trial_row": int(row), "nwb_trial_id": int(original.nwb_trial_id),
                        "trial_num": int(original.trial_num), "endpoint": endpoint,
                        "target_dependency_crosses_qc_row": bool(crosses),
                        "history_dependency_crosses_qc_row": bool(history_crosses),
                        "primary_N_preswitch": original.N_preswitch,
                        "censored_N_preswitch": sensitivity.N_preswitch,
                        "primary_switch_next": original.switch_next, "censored_switch_next": sensitivity.switch_next,
                        "primary_history": original.paper_history, "censored_history": sensitivity.paper_history,
                        "primary_previous_reward": original.previous_reward,
                        "censored_previous_reward": sensitivity.previous_reward})
    return pd.DataFrame(records)
