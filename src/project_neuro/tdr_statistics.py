"""Paired, conditional episode-cluster uncertainty for TDR geometry.

The two angles in each contrast MUST come from the very same fitted model
and sampled population vectors. These are within-session intervals only.
"""
import numpy as np
import pandas as pd

from .tdr import fit_tdr
from .tdr_workflow import episode_block_draw

ACTOR_SE = "actor_outcome__switch_evidence"
OBSERVER_SE = "observer_outcome__switch_evidence"
VARIANTS = {"primary": {}, "tokens_duration_adjusted": {
    "nuisance_columns": ("captured_tokens", "trial_duration")}}


def angular_contrast(angles):
    return float(angles[OBSERVER_SE] - angles[ACTOR_SE])


def paired_contrasts(angle_table, keys=("population", "replicate")):
    """Pair by draw identity, rejecting duplicate/unpaired angle records."""
    use = angle_table[angle_table.pair.isin([ACTOR_SE, OBSERVER_SE])]
    pivot = use.pivot(index=list(keys), columns="pair", values="degrees")
    if not {ACTOR_SE, OBSERVER_SE}.issubset(pivot.columns) or pivot.isna().any().any():
        raise ValueError("Both angles from every identical draw are required")
    return (pivot[OBSERVER_SE] - pivot[ACTOR_SE]).rename("delta_degrees").reset_index()


def contrast_bootstrap(datasets, selected_behavior, replicates=200, seed=2026):
    """Same draw across angles, variants and matched populations; no row shuffles.

    Unknown future endpoints are excluded ONLY from episode resampling, with
    their identities reported by the caller. Full fits retain all base trials
    for outcome regressions, censoring SE targets as in the validated model.
    """
    valid = selected_behavior.switch_endpoint.to_numpy() >= 0
    known_indices = np.flatnonzero(valid)
    cluster_behavior = selected_behavior.iloc[known_indices]
    if not len(cluster_behavior):
        raise ValueError("No observed switch episodes")
    angles, failures, summaries, models = [], [], [], {}
    full = {}
    for population, counts in datasets.items():
        for variant, options in VARIANTS.items():
            try:
                model = fit_tdr(counts, selected_behavior, **options)
                full[(population, variant)] = model.angles()
                models[(population, variant)] = model
            except ValueError as exc:
                failures.append({"population": population, "variant": variant,
                                 "replicate": -1, "reason": str(exc)})
    for replicate in range(replicates):
        ix = known_indices[episode_block_draw(cluster_behavior, np.random.default_rng(seed + replicate))]
        for population, counts in datasets.items():
            for variant, options in VARIANTS.items():
                if (population, variant) not in full:
                    continue
                try:
                    fit = fit_tdr(counts[ix], selected_behavior.iloc[ix], **options)
                    angles.extend({"population": population, "variant": variant, "replicate": replicate,
                                   "pair": pair, "degrees": degrees, "n_sampled_trials": len(ix)}
                                  for pair, degrees in fit.angles().items())
                except ValueError as exc:
                    failures.append({"population": population, "variant": variant,
                                     "replicate": replicate, "reason": str(exc)})
    angle_table = pd.DataFrame(angles, columns=["population", "variant", "replicate", "pair", "degrees", "n_sampled_trials"])
    contrast = (paired_contrasts(angle_table, ("population", "variant", "replicate"))
                if len(angle_table) else pd.DataFrame(columns=["population", "variant", "replicate", "delta_degrees"]))
    for (population, variant), value in full.items():
        samples = contrast[(contrast.population == population) & (contrast.variant == variant)].delta_degrees.to_numpy()
        quantiles = np.quantile(samples, [.025, .975]) if len(samples) else [np.nan, np.nan]
        summaries.append({"population": population, "variant": variant,
                          **{p: a for p, a in value.items()}, "delta_degrees": angular_contrast(value),
                          "delta_ci_low": quantiles[0], "delta_ci_high": quantiles[1],
                          "fraction_gt_zero": float(np.mean(samples > 0)) if len(samples) else np.nan,
                          "n_valid": len(samples), "n_attempted": replicates,
                          "n_base_trials": len(selected_behavior), "n_bootstrap_eligible_trials": int(valid.sum()),
                          "interval_scope": "conditional within-session episode-cluster bootstrap"})
    summary_columns = ["population", "variant", "actor_outcome__observer_outcome", ACTOR_SE, OBSERVER_SE,
                       "delta_degrees", "delta_ci_low", "delta_ci_high", "fraction_gt_zero", "n_valid",
                       "n_attempted", "n_base_trials", "n_bootstrap_eligible_trials", "interval_scope"]
    return (pd.DataFrame(summaries, columns=summary_columns), angle_table, contrast,
            pd.DataFrame(failures, columns=["population", "variant", "replicate", "reason"]), models)


def summarize_incremental(predictions):
    """Compute AUC changes only on identical out-of-fold trial identities."""
    from sklearn.metrics import roc_auc_score, brier_score_loss
    records = []
    for population, frame in predictions.groupby("population"):
        pivot = frame.pivot(index=["array_trial_row", "switch_next"], columns="model", values="probability")
        required = ["SE_only", "behavior_only", "behavior_plus_SE"]
        if not set(required).issubset(pivot.columns) or pivot[required].isna().any().any():
            raise ValueError("Readout models require identical held-out trials")
        truth = pivot.index.get_level_values("switch_next").to_numpy()
        auc = {tag: roc_auc_score(truth, pivot[tag]) for tag in required}
        brier = {tag: brier_score_loss(truth, pivot[tag]) for tag in required}
        records.append({"population": population, "n_heldout_trials": len(pivot),
                        "n_switches": int(truth.sum()), "se_auc": auc["SE_only"],
                        "behavior_auc": auc["behavior_only"], "combined_auc": auc["behavior_plus_SE"],
                        "incremental_auc": auc["behavior_plus_SE"] - auc["behavior_only"],
                        "incremental_brier_improvement": brier["behavior_only"] - brier["behavior_plus_SE"]})
    return pd.DataFrame(records)


def prediction_contrast_bootstrap(predictions, full_behavior, replicates=200):
    """Paired cluster uncertainty conditional on the observed cross-fitted models.

    This does not refit folds or approximate independent recording sessions.
    The same trial clusters are used for neural, behavioral and combined AUC.
    """
    from sklearn.metrics import roc_auc_score, brier_score_loss
    samples, summaries = [], []
    for population, frame in predictions.groupby("population"):
        pivot = frame.pivot(index=["array_trial_row", "switch_next"], columns="model", values="probability").sort_index()
        ids = pivot.index.get_level_values("array_trial_row").to_numpy(int)
        behavior = full_behavior.iloc[ids]
        known = behavior.switch_endpoint.to_numpy() >= 0
        behavior = behavior.iloc[np.flatnonzero(known)]
        pivot = pivot.iloc[np.flatnonzero(known)]
        y = pivot.index.get_level_values("switch_next").to_numpy(int)
        valid = []
        for replicate in range(replicates):
            ix = episode_block_draw(behavior, np.random.default_rng(72000 + replicate))
            if len(np.unique(y[ix])) < 2:
                continue
            au = {tag: roc_auc_score(y[ix], pivot[tag].to_numpy()[ix]) for tag in ("SE_only", "behavior_only", "behavior_plus_SE")}
            delta = au["behavior_plus_SE"] - au["behavior_only"]
            br = brier_score_loss(y[ix], pivot.behavior_only.to_numpy()[ix]) - brier_score_loss(y[ix], pivot.behavior_plus_SE.to_numpy()[ix])
            item = {"population": population, "replicate": replicate, "se_auc": au["SE_only"],
                    "incremental_auc": delta, "incremental_brier_improvement": br}
            valid.append(item)
            samples.append(item)
        if not valid:
            continue
        d = pd.DataFrame(valid)
        record = {"population": population, "n_prediction_bootstrap_valid": len(d),
                  "n_prediction_bootstrap_eligible": len(pivot), "n_prediction_bootstrap_excluded": int((~known).sum())}
        for metric in ("se_auc", "incremental_auc", "incremental_brier_improvement"):
            low, high = d[metric].quantile([.025, .975])
            record[f"{metric}_ci_low"], record[f"{metric}_ci_high"] = low, high
        summaries.append(record)
    return pd.DataFrame(summaries), pd.DataFrame(samples)


def finish_lalo_summary(root, out, replicates=200):
    """Use archived counts/IDs without rewriting any completed session artifact."""
    from pathlib import Path
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    previous = root / "results/tdr/Lalo_20230223"
    archive = np.load(previous / "tdr_models.npz")
    datasets = {pop: archive[f"pop{pop}__window_counts"] for pop in ("13", "7")}
    rows = archive["pop13__original_trial_rows"]
    np.testing.assert_array_equal(rows, archive["pop7__original_trial_rows"])
    behavior = pd.read_csv(previous / "full_behavioral_targets.csv").iloc[rows]
    summary, angles, contrast, failures, _ = contrast_bootstrap(datasets, behavior, replicates)
    old = pd.read_csv(previous / "bootstrap_angles.csv", dtype={"population": str})
    check = angles[angles.variant == "primary"].merge(old, on=["population", "replicate", "pair"], suffixes=("_new", "_archived"), validate="one_to_one")
    if len(check) != min(replicates, 200) * 6:
        raise ValueError("Archived paired bootstrap identities did not reproduce")
    np.testing.assert_allclose(check.degrees_new, check.degrees_archived, atol=1e-9, rtol=0)
    for name, frame in [("paired_contrast_summary", summary), ("bootstrap_angles", angles),
                        ("bootstrap_contrasts", contrast), ("resampling_failures", failures)]:
        frame.to_csv(out / f"{name}.csv", index=False)
    return summary
