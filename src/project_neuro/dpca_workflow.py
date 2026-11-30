"""Single-session exploratory dPCA with freshly gated preprocessing and nested CV."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/project_neuro_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .dpca import MARGINALS, condition_tensor, marginalize, TrialNormalizer, DemixedPCA
from .dpca_validation import (DEFAULT_GRID, balance_indices, block_bootstrap_indices, family_score,
                               fit_trials, nested_cv, restricted_shuffle, select_regularizer, trial_splits)
from .nwb_qc import load_session, select_complete, validate_candidate_shape
from .pca import counts_to_hz
from .pca_conditions import verify_condition_labels
from .spike_validation import (audit_other_columns, identify_columns, verify_behavior,
                               verify_reference_files, verify_simultaneous)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def savefig(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    svg = out / f"{name}.svg"
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None})
    svg.write_text("\n".join(s.rstrip() for s in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def select_time_bins(metadata, start, stop):
    left = np.asarray(metadata["event_timestamps"])
    dt = metadata["bin_width_seconds"]
    expected = metadata["first_bin_seconds"] + np.arange(len(left)) * dt
    if not np.allclose(left, expected, rtol=0, atol=1e-10):
        raise ValueError("Unverified bin coordinates")
    indices = np.flatnonzero((left >= start - 1e-9) & (left + dt <= stop + 1e-9))
    if not len(indices) or not np.isclose(len(indices) * dt, stop - start):
        raise ValueError("Window must comprise complete verified bins")
    return indices, np.round(left[indices] + dt / 2, 12)


def prepare_data(root, out):
    nwb = root / "data/raw/sub-Lalo_ses-20230223.nwb"
    references = root / "data/reference/chen_2026"
    canonical = verify_reference_files(root / "data/reference/dpca_canonical")
    verify_reference_files(references)
    arrays, trials, units, spikes, schema = load_session(nwb)
    if (schema["subject"], schema["session_id"]) != ("Lalo", "20230223"):
        raise ValueError("New session requires an independent audit")
    validate_candidate_shape(arrays, len(trials), schema["arrays"]["fdbk"]["event_timestamps"])
    digest = hashlib.sha256(nwb.read_bytes()).hexdigest()
    prior = json.loads((root / "results/pca/Lalo_20230223/provenance.json").read_text())
    if digest != prior["input_sha256"]:
        raise ValueError("NWB differs from validated PCA input")
    roles = verify_condition_labels(trials, references)
    rows, cols13 = select_complete(arrays, .90)
    _, cols7 = select_complete(arrays, .98)
    previous = np.load(root / "results/pca/Lalo_20230223/condition_pca_models.npz")
    if len(rows) != 879 or len(cols13) != 13 or len(cols7) != 7:
        raise ValueError("Population counts differ from the audited design")
    for key, actual in [("coverage_90__array_trial_rows", rows), ("coverage_90__array_columns", cols13),
                        ("coverage_98_matched_trials__array_trial_rows", rows), ("coverage_98_matched_trials__array_columns", cols7)]:
        if not np.array_equal(previous[key], actual):
            raise ValueError("Trial or neuron identity changed")
    print("Freshly identifying all spike-count columns and validating both events...", flush=True)
    mapping, fingerprint = identify_columns(arrays, spikes, .1)
    fingerprint.to_csv(out / "spike_fingerprints.csv", index=False)
    events = verify_simultaneous(arrays, spikes, mapping, rows, cols13, .1, -3.)
    events.to_csv(out / "event_validation.csv", index=False)
    subset = audit_other_columns(arrays, spikes, mapping, events, .1, columns=cols7)
    if not subset.all_available_columns_share_exact_start.all():
        raise ValueError("Matched seven-column population failed alignment")
    subset.to_csv(out / "matched_7_event_validation.csv", index=False)
    behavior, clocks = verify_behavior(trials, references, events, -3.)
    write_json(out / "behavior_alignment.json", behavior)
    write_json(out / "label_verification.json", roles)
    clocks.to_csv(out / "behavior_clock_residuals.csv", index=False)
    blocked95 = json.loads((root / "results/pca/Lalo_20230223/alignment_failure_95.json").read_text())
    if blocked95["status"] != "blocked":
        raise ValueError("95% candidate status changed: review explicitly before inclusion")
    write_json(out / "blocked_95_reference.json", blocked95)
    kept = trials.iloc[rows].copy()
    kept.insert(0, "array_trial_row", rows)
    kept.to_csv(out / "retained_trials.csv", index=False)
    labels = kept[["player", "reward"]].to_numpy(int)
    groups = []
    for pop, cols in [("13", cols13), ("7", cols7)]:
        for i, c in enumerate(cols):
            groups.append({"population": pop, "feature_index": i, "array_column": int(c),
                           "nwb_spike_row": int(mapping[c]), "nwb_unit_id": int(units.id.iloc[mapping[c]])})
    pd.DataFrame(groups).to_csv(out / "population_identities.csv", index=False)
    windows = {"feedback": ("fdbk", 0., .6), "choice": ("choice", -.6, .6)}
    datasets, bins_table = {}, []
    for epoch, (interface, start, stop) in windows.items():
        indices, centers = select_time_bins(schema["arrays"][interface], start, stop)
        for b, center in zip(indices, centers):
            bins_table.append({"epoch": epoch, "nwb_interface": interface, "array_bin_index": int(b),
                               "left_seconds": float(center - .05), "center_seconds": float(center), "right_seconds": float(center + .05)})
        for pop, cols in [("13", cols13), ("7", cols7)]:
            rates = counts_to_hz(arrays[interface][rows][:, indices][:, :, cols], .1)
            if not np.isfinite(rates).all():
                raise ValueError("Missing activity: never impute")
            datasets[f"{epoch}_{pop}"] = (rates, centers)
    pd.DataFrame(bins_table).to_csv(out / "time_bins.csv", index=False)
    _, counts = condition_tensor(datasets["feedback_13"][0], labels)
    pd.DataFrame([{"role": role, "outcome": outcome, "player": 1 - r, "reward": 1 - o,
                   "n_trials": int(counts[r, o])} for r, role in enumerate(("actor", "observer"))
                  for o, outcome in enumerate(("rewarded", "unrewarded"))]).to_csv(out / "condition_counts.csv", index=False)
    choice_availability(events, rows, datasets["choice_13"][1], out)
    write_json(out / "preprocessing.json", {"nwb_sha256": digest, "n_trials": len(rows), "n_sessions": 1,
               "canonical_commit": canonical["commit"], "event_checks": len(events), "95_percent": "blocked, unchanged",
               "missing_data": "90% eligible columns; complete trials across all 60 bins in both epochs; no imputation",
               "rates": "verified integer counts divided by 0.1 seconds", "normalization": "per-neuron mean/SD from fitting trials in the selected epoch/window only; equal-cell grand centering inside dPCA",
               "cells": "actor/observer x rewarded/unrewarded; current-trial labels, equal weights of four condition means"})
    return datasets, labels, rows, trials, events


def choice_availability(events, rows, centers, out):
    e = events.set_index(["epoch", "trial_row"])
    records = []
    for row in rows:
        c, f = e.loc[("choice", row)], e.loc[("fdbk", row)]
        low, high = f.event_low_seconds - c.event_high_seconds, f.event_high_seconds - c.event_low_seconds
        for center in centers:
            state = "before_feedback" if center + .05 <= low else "after_feedback" if center - .05 >= high else "overlaps_feedback_uncertainty"
            records.append({"array_trial_row": int(row), "choice_bin_center_seconds": float(center),
                            "feedback_minus_choice_low_seconds": float(low), "feedback_minus_choice_high_seconds": float(high), "availability": state})
    pd.DataFrame(records).to_csv(out / "choice_feedback_availability.csv", index=False)


def nuisance_qc(datasets, labels, rows, trials, root, out):
    """Associational task/sequence QC. This is not TDR or causal adjustment."""
    b = pd.read_csv(root / "data/reference/chen_2026/data/social_O_L/20230223/results/moog_events/trial_info.csv")
    d = trials.iloc[rows].copy()
    d["array_trial_row"] = rows
    d["previous_reward"] = np.r_[np.nan, trials.reward.to_numpy()[:-1]][rows]
    d["previous_player"] = np.r_[np.nan, trials.player.to_numpy()[:-1]][rows]
    d["trial_duration"] = b.trial_duration.to_numpy()[rows]
    d["order_scaled"] = rows / 1000
    d["order_squared"] = d.order_scaled ** 2
    nuisance = ["choice_a0", "choice_a1", "previous_reward", "previous_player", "touched_polls", "trial_duration", "pos_in_block", "difficulty", "order_scaled", "order_squared"]
    d[["array_trial_row", "player", "reward"] + nuisance + ["history"]].to_csv(out / "trial_covariates.csv", index=False)
    d.groupby(["player", "reward"])[nuisance].agg(["mean", "std", "count"]).to_csv(out / "condition_covariates.csv")
    d["time_block"] = rows // 50
    pd.crosstab([d.time_block, d.player], d.reward).to_csv(out / "condition_counts_by_order_block.csv")
    prior = d.previous_reward.fillna(-1).to_numpy(int)  # unknown HISTORY is a separate stratum, not a neural imputation
    token_bin = np.digitize(d.touched_polls, [6, 11])
    strata = {}
    for factor, name in enumerate(("role", "outcome")):
        keys = list(zip(rows // 50, labels[:, 1 - factor], d.choice_a1.astype(int), prior, token_bin))
        strata[name] = pd.factorize(pd.MultiIndex.from_tuples(keys), sort=True)[0]
    qc_records = []
    for model_name, columns in [("choice_history_order", ["choice_a0", "choice_a1", "previous_reward", "previous_player", "order_scaled", "order_squared"]),
                                ("plus_tokens_duration_block_difficulty", nuisance)]:
        x = d[columns].to_numpy(float)
        for target, label in enumerate(("role", "outcome")):
            for fold, (train, test) in enumerate(trial_splits(labels, rows)):
                model = make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(C=1, max_iter=1000))
                model.fit(x[train], labels[train, target])
                pred = model.predict_proba(x[test])[:, 1]
                qc_records.append({"model": model_name, "target": label, "fold": fold,
                                   "auc": roc_auc_score(labels[test, target], pred),
                                   "balanced_accuracy": balanced_accuracy_score(labels[test, target], pred >= .5)})
    pd.DataFrame(qc_records).to_csv(out / "nuisance_label_prediction.csv", index=False)
    drift = []
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    for ax, epoch in zip(axes, ("feedback", "choice")):
        rates = datasets[f"{epoch}_13"][0].mean(1)
        residual = rates.copy()
        for r in (0, 1):
            for o in (0, 1):
                mask = (labels[:, 0] == r) & (labels[:, 1] == o)
                residual[mask] -= rates[mask].mean(0)
        for n in range(rates.shape[1]):
            drift.append({"epoch": epoch, "feature_index": n, "raw_spearman_order": float(spearmanr(rows, rates[:, n]).statistic),
                          "condition_residual_spearman_order": float(spearmanr(rows, residual[:, n]).statistic)})
        for r in (1, 0):
            mask = labels[:, 0] == r
            ax.scatter(rows[mask], rates[mask].mean(1), s=5, alpha=.5, label="actor" if r else "observer")
        ax.set(title=f"{epoch}: 13-channel population mean rate per trial", xlabel="Original trial row", ylabel="Hz")
        ax.legend()
    savefig(fig, out, "trial_order_drift")
    pd.DataFrame(drift).to_csv(out / "neural_order_drift.csv", index=False)
    stratum_table = pd.DataFrame({"array_trial_row": rows, "role_stratum": strata["role"], "outcome_stratum": strata["outcome"]})
    stratum_table.to_csv(out / "shuffle_strata.csv", index=False)
    return strata


def bootstrap_and_balance(rates, labels, rows, normalizer, model, tensor, n_boot, seed):
    rng = np.random.default_rng(seed)
    records, score_draws, balanced = [], {m: [] for m in MARGINALS}, []
    for rep in range(n_boot):
        ix = block_bootstrap_indices(rows, rng)
        norm_b, model_b, tensor_b, _ = fit_trials(rates[ix], labels[ix], model.regularizer)
        diagnostics, _ = model_b.diagnostics(tensor_b)
        records.extend({**d, "replicate": rep} for d in diagnostics)
        # CIs for plotted scores condition on the final fitted axes and scaling.
        fixed_tensor, _ = condition_tensor(normalizer.transform(rates[ix]), labels[ix])
        for m, value in model.transform(fixed_tensor).items():
            score_draws[m].append(value)
    for rep in range(20):
        ix = balance_indices(labels, np.arange(len(labels)), np.random.default_rng(seed + rep))
        nb, mb, tb, _ = fit_trials(rates[ix], labels[ix], model.regularizer)
        diagnostics, _ = mb.diagnostics(tb)
        balanced.extend({**d, "replicate": rep, "n_trials_per_cell": len(ix) // 4} for d in diagnostics)
    intervals = {m: np.quantile(np.asarray(draws), [.025, .975], axis=0) for m, draws in score_draws.items()}
    return records, balanced, intervals


def plot_components(model, tensor, centers, intervals, diagnostics, name, out):
    scores = model.transform(tensor)
    fig, axes = plt.subplots(7, 2, figsize=(11, 18), constrained_layout=True)
    for row, m in enumerate(MARGINALS):
        for comp in range(2):
            ax = axes[row, comp]
            if comp >= len(scores[m]):
                ax.axis("off")
                continue
            purity = sum(r["score_variance_fraction"] for r in diagnostics if r["target_marginalization"] == m and r["source_marginalization"] == m and r["component"] == comp + 1)
            for r, role in enumerate(("actor", "observer")):
                for o, outcome in enumerate(("rewarded", "unrewarded")):
                    color = "#bc621d" if r == 0 else "#2468a2"
                    ax.plot(centers, scores[m][comp, r, o], color=color, ls="-" if o == 0 else "--", label=f"{role}, {outcome}")
                    ax.fill_between(centers, intervals[m][0, comp, r, o], intervals[m][1, comp, r, o], color=color, alpha=.08)
            ax.set(title=f"{m}, component {comp + 1}; target score fraction {purity:.0%}", xlabel="Relative time (s; bin centers)", ylabel="Decoded score")
            ax.axhline(0, color=".8", lw=.7)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{name}: canonical demixed components\nShading: conditional 95% whole-trial block-bootstrap intervals; one recording session")
    savefig(fig, out, f"components_{name}")


def summarize_cv(marginal_rows, metrics):
    records = []
    for name in sorted(set(r["analysis"] for r in metrics)):
        for method in sorted(set(r["cv_method"] for r in metrics if r["analysis"] == name)):
            mm = [r for r in metrics if r["analysis"] == name and r["cv_method"] == method]
            mr = [r for r in marginal_rows if r["analysis"] == name and r["cv_method"] == method]
            base = sum(r["baseline_ss"] for r in mm)
            records.append({"analysis": name, "cv_method": method, "metric": "total_template_prediction_r2",
                            "value": 1 - sum(r["template_sse"] for r in mm) / base})
            records.append({"analysis": name, "cv_method": method, "metric": "total_heldout_projection_r2",
                            "value": 1 - sum(r["projected_sse"] for r in mm) / base})
            for family in ("role", "outcome"):
                records.append({"analysis": name, "cv_method": method, "metric": f"{family}_template_prediction_r2", "value": family_score(mr, family)})
    return pd.DataFrame(records)


def run_dpca(root, output_dir=None, n_boot=100, n_shuffles=100, *, session_spec=None):
    root = Path(root)
    if session_spec is not None:
        from .session_analysis import prepare_session, run_session_dpca
        destination = Path(output_dir) if output_dir else root / "results/multisession_validation" / session_spec.key / "dpca"
        prepared = prepare_session(root, session_spec, destination / "audit")
        return run_session_dpca(prepared, destination)
    out = Path(output_dir) if output_dir else root / "results/dpca/Lalo_20230223"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_status.json", {"status": "validating", "n_sessions": 1})
    plan = {"n_sessions": 1, "n_bootstrap": n_boot, "n_shuffles": n_shuffles,
            "regularizer_grid": list(DEFAULT_GRID), "seed": 2026,
            "outer_folds": 5, "inner_folds": 3, "blocked_purge_original_trials": 5,
            "component_rank": "2 per temporal marginal, 1 per binary non-temporal marginal; fixed, not tuned",
            "bootstrap": "10-original-trial blocks, fixed selected regularizer; score CIs conditional on final axes/scales",
            "shuffle": "intact trial labels within 50-trial order block x other factor x Lalo choice x previous outcome x coarse token count; retune each shuffled model within outer training trials",
            "shuffle_inference": "observational conditional-exchangeability negative control; tail fractions are not confirmatory p-values",
            "normalization": "training-window trial-pooled mean/SD; equal-cell centering in model; natural counts primary, balanced downsampling sensitivity",
            "choice": "separate -0.6..+0.6s, eventual current-trial outcome; per-trial feedback availability audited"}
    write_json(out / "statistical_design.json", plan)
    try:
        with threadpool_limits(limits=1):
            return _run(root, out, n_boot, n_shuffles)
    except Exception as exc:
        write_json(out / "run_status.json", {"status": "blocked", "blocker": f"{type(exc).__name__}: {exc}"})
        raise


def _run(root, out, n_boot, n_shuffles):
    datasets, labels, rows, trials, events = prepare_data(root, out)
    strata = nuisance_qc(datasets, labels, rows, trials, root, out)
    all_diag, all_components, cv_marg, cv_metrics, cv_tuning, ledger, boot, balanced, summaries, score_rows, final_tuning = [], [], [], [], [], [], [], [], [], [], []
    model_archive, observed = {}, {}
    for name, (rates, centers) in datasets.items():
        print(f"{name}: nested trial validation and regularized dPCA...", flush=True)
        lam, tuning, _ = select_regularizer(rates, labels, rows)
        final_tuning.extend({**t, "analysis": name} for t in tuning)
        norm, model, tensor, counts = fit_trials(rates, labels, lam)
        diag, components = model.diagnostics(tensor)
        all_diag.extend({**r, "analysis": name} for r in diag)
        all_components.extend({**r, "analysis": name} for r in components)
        recon = model.reconstruct(tensor)
        centered = model.centered(tensor)
        summary = {"analysis": name, "n_neural_columns": rates.shape[2], "n_trials": len(rates), "n_bins": rates.shape[1],
                   "regularizer": lam, "ridge_gamma": model.gamma_, "regularizer_at_grid_edge": lam in (DEFAULT_GRID[0], DEFAULT_GRID[-1]),
                   "training_joint_reconstruction_r2": float(1 - np.sum((tensor - recon) ** 2) / np.sum(centered ** 2)),
                   "training_hz_rmse": float(np.sqrt(np.mean(((tensor - recon) * norm.scale[:, None, None, None]) ** 2))),
                   "condition_tensor_shape": "x".join(map(str, tensor.shape))}
        summaries.append(summary)
        for method, balanced_flag in [("blocked", False), ("stratified", False), ("blocked", True)]:
            tag = "blocked_balanced" if balanced_flag else method
            mr, mt, tu, le = nested_cv(rates, labels, rows, method=method, balanced=balanced_flag)
            cv_marg.extend({**r, "analysis": name, "cv_method": tag} for r in mr)
            cv_metrics.extend({**r, "analysis": name, "cv_method": tag} for r in mt)
            cv_tuning.extend({**r, "analysis": name, "cv_method": tag} for r in tu)
            ledger.extend({**r, "analysis": name, "cv_method": tag} for r in le)
            if tag == "blocked":
                observed[name] = {f: family_score(mr, f) for f in ("role", "outcome")}
        br, ba, ci = bootstrap_and_balance(rates, labels, rows, norm, model, tensor, n_boot, 2026)
        boot.extend({**r, "analysis": name} for r in br)
        balanced.extend({**r, "analysis": name} for r in ba)
        scores = model.transform(tensor)
        for m, z in scores.items():
            for c in range(len(z)):
                for r in range(2):
                    for o in range(2):
                        for t, center in enumerate(centers):
                            score_rows.append({"analysis": name, "marginalization": m, "component": c + 1, "role_index": r,
                                               "outcome_index": o, "time_seconds": center, "score": z[c, r, o, t],
                                               "conditional_ci_low": ci[m][0, c, r, o, t], "conditional_ci_high": ci[m][1, c, r, o, t]})
            model_archive[f"{name}__encoder__{m}"] = model.encoders_[m]
            model_archive[f"{name}__decoder__{m}"] = model.decoders_[m]
            model_archive[f"{name}__scores__{m}"] = z
        for key, value in {"mean_hz": norm.mean, "sd_hz": norm.scale, "grand_standardized": model.center_,
                           "condition_means_hz": condition_tensor(rates, labels)[0], "condition_means_standardized": tensor,
                           "reconstruction_standardized": recon, "residual_standardized": tensor - recon,
                           "trial_rows": rows, "time_centers": centers, "regularizer": lam}.items():
            model_archive[f"{name}__{key}"] = value
        plot_components(model, tensor, centers, ci, components, name, out)
    tables = {"model_summary.csv": summaries, "marginal_variance.csv": all_diag, "component_demixing.csv": all_components,
              "cv_marginal_errors.csv": cv_marg, "cv_fold_metrics.csv": cv_metrics, "cv_inner_tuning.csv": cv_tuning,
              "cv_trial_ledger.csv": ledger, "bootstrap_marginals.csv": boot, "balanced_descriptive_fits.csv": balanced,
              "component_timecourses.csv": score_rows, "descriptive_regularization_tuning.csv": final_tuning}
    for filename, table in tables.items():
        pd.DataFrame(table).to_csv(out / filename, index=False)
    np.savez_compressed(out / "demixed_models.npz", **model_archive)
    cv_summary = summarize_cv(cv_marg, cv_metrics)
    cv_summary.to_csv(out / "cv_summary.csv", index=False)
    boot_df = pd.DataFrame(boot)
    boot_df.groupby(["analysis", "marginalization"])["target_variance_fraction"].quantile([.025, .5, .975]).unstack().to_csv(out / "bootstrap_variance_intervals.csv")
    shuffle_results = []
    for pop in ("13", "7"):
        name = f"feedback_{pop}"
        rates = datasets[name][0]
        for factor, family in enumerate(("role", "outcome")):
            for rep in range(n_shuffles):
                if rep % 20 == 0:
                    print(f"{name}: restricted {family} shuffle {rep}/{n_shuffles} (nested retuning)...", flush=True)
                y = restricted_shuffle(labels, strata[family], factor, np.random.default_rng(55000 + factor * 1000 + rep))
                mr, _, _, _ = nested_cv(rates, y, rows, collect_details=False)
                shuffle_results.append({"analysis": name, "family": family, "replicate": rep,
                                        "template_prediction_r2": family_score(mr, family),
                                        "fraction_labels_changed": float(np.mean(y[:, factor] != labels[:, factor]))})
    nulls = pd.DataFrame(shuffle_results)
    nulls.to_csv(out / "restricted_shuffle_scores.csv", index=False)
    tails = []
    for (name, family), frame in nulls.groupby(["analysis", "family"]):
        stat = observed[name][family]
        tails.append({"analysis": name, "family": family, "observed_template_r2": stat,
                      "n_shuffles": len(frame), "reference_tail_fraction": float((1 + np.sum(frame.template_prediction_r2 >= stat)) / (1 + len(frame))),
                      "mean_fraction_labels_changed": float(frame.fraction_labels_changed.mean()),
                      "inference": "conditional negative-control reference, not a confirmatory p-value"})
    pd.DataFrame(tails).to_csv(out / "shuffle_reference_summary.csv", index=False)
    plot_summary(pd.DataFrame(all_diag), pd.DataFrame(summaries), cv_summary, nulls, observed, out)
    write_report(out, pd.DataFrame(summaries), cv_summary, pd.DataFrame(tails))
    provenance = {"n_sessions": 1, "seed": 2026, "packages": {p: importlib.metadata.version(p) for p in
                  ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "h5py", "pytest", "nbclient")},
                  "code_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root / "src/project_neuro").glob("*.py"))},
                  "preprocessing": json.loads((out / "preprocessing.json").read_text()),
                  "definition": "Canonical regularized augmented reduced-rank regression; source pinned in data/reference/dpca_canonical; no Bayesian model or TDR"}
    write_json(out / "provenance.json", provenance)
    result = {"status": "complete", "n_sessions": 1, "n_trials": len(rows), "analyses": list(datasets),
              "event_checks": len(events), "n_bootstrap": n_boot, "n_shuffles_per_population_factor": n_shuffles,
              "coverage_95_status": "blocked", "formal_condition_significance_claim": False}
    write_json(out / "run_status.json", result)
    return result


def plot_summary(diag, models, cv, nulls, observed, out):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    names = models.analysis.tolist()
    for epoch, ax in zip(("feedback", "choice"), axes[0]):
        subset = [n for n in names if n.startswith(epoch)]
        bottom = np.zeros(len(subset))
        for m in MARGINALS:
            values = np.array([diag[(diag.analysis == n) & (diag.marginalization == m)].target_variance_fraction.iloc[0] for n in subset])
            ax.bar(subset, values, bottom=bottom, label=m)
            bottom += values
        ax.set(title=f"{epoch}: exact ANOVA variance partition", ylabel="Fraction of centered condition-mean variance", ylim=(0, 1.03))
    axes[0, 1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    for ax, metric, title in [(axes[1, 0], "total_template_prediction_r2", "Prediction of held-out condition means"),
                               (axes[1, 1], "total_heldout_projection_r2", "Reconstruction using held-out neural input")]:
        for offset, method in zip((-.25, 0, .25), ("blocked", "stratified", "blocked_balanced")):
            values = [cv[(cv.analysis == n) & (cv.cv_method == method) & (cv.metric == metric)].value.iloc[0] for n in names]
            ax.bar(np.arange(len(names)) + offset, values, width=.23, label=method)
        ax.set_xticks(np.arange(len(names)), names, rotation=15)
        ax.axhline(0, color="k", lw=.6)
        ax.set(title=title, ylabel="Held-out R² (can be negative)")
        ax.legend(fontsize=7)
    fig.suptitle("One session: variance fractions are descriptive; held-out metrics use nested trial folds")
    savefig(fig, out, "variance_and_crossvalidation")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (name, family) in zip(axes.flat, nulls.groupby(["analysis", "family"]).groups):
        frame = nulls[(nulls.analysis == name) & (nulls.family == family)]
        ax.hist(frame.template_prediction_r2, bins=15, color=".7")
        ax.axvline(observed[name][family], color="tab:red", label="Observed blocked CV")
        ax.set(title=f"{name}: {family}", xlabel="Template-prediction R²", ylabel="Restricted shuffle count")
        ax.legend(fontsize=7)
    fig.suptitle("Conditional negative controls; observational exchangeability is not established")
    savefig(fig, out, "restricted_shuffle_controls")
    tuning = pd.read_csv(out / "descriptive_regularization_tuning.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        d = tuning[tuning.analysis == name].groupby("regularizer").prediction_sse.sum()
        ax.plot(d.index, d, "o-")
        chosen = models[models.analysis == name].regularizer.iloc[0]
        ax.axvline(chosen, color="tab:red", ls="--")
        ax.set_xscale("symlog", linthresh=.001)
        ax.set(title=name, xlabel="Canonical regularizer", ylabel="Training-only inner prediction SSE")
    savefig(fig, out, "regularization_selection")


def write_report(out, models, cv, shuffle):
    count = pd.read_csv(out / "condition_counts.csv")
    nuis = pd.read_csv(out / "nuisance_label_prediction.csv")
    drift = pd.read_csv(out / "neural_order_drift.csv")
    available = pd.read_csv(out / "choice_feedback_availability.csv")
    diag = pd.read_csv(out / "marginal_variance.csv")
    intervals = pd.read_csv(out / "bootstrap_variance_intervals.csv")
    lines = ["# Exploratory canonical dPCA: Lalo, 2023-02-23", "",
             "## Design and preprocessing", "",
             "One recording session (one subject); 879 original trials are shared by the primary 13-column and sensitivity 7-column populations. All features are simultaneous, as checked against raw NWB spike trains. Original unit isolation/quality annotations remain unverified; features may include multiunit activity. No Bayesian model or TDR is used. The 95% population stays blocked, without count repair, timing relaxation, or post hoc rescue.", "",
             "Feedback uses array bins 30–35, left edges 0.0–0.5 s, centers 0.05–0.55 s, covering [0,0.6) s. Choice is separate: bins 24–35, centers -0.55 to +0.55 s, covering [-0.6,0.6). Stored coordinates are verified LEFT edges, not centers or absolute timestamps. Event clock correspondence establishes trial identity, not sub-millisecond behavioral synchronization. Data are counts / 0.1 s, without smoothing, baseline subtraction, or missing-value imputation.", "",
             "Tensor ordering: neurons × role × outcome × time. Role index 0=actor (player 1), 1=observer (player 0); outcome index 0=rewarded (reward 1), 1=unrewarded (reward 0). Current-trial labels are never shifted. Counts:", "",
             "| Role | Outcome | Trials |", "|---|---|---:|"]
    lines += [f"| {r.role} | {r.outcome} | {r.n_trials} |" for r in count.itertuples()]
    lines += ["", "## Canonical model and exact reconstruction conventions", "",
              "The implementation follows the augmented-data regularized reduced-rank regression in the official Python dPCA source, pinned at commit 1def5b15854638811a25257dc0b68074ab5a1be0. For each ANOVA target X_phi it minimizes ||X_phi - F D X||² + gamma ||D||² with FᵀF=I; gamma=(lambda*||X||²)². C=X_phi Xᵀ(XXᵀ+gamma I)^(-1); the left subspace is obtained from C[ X, sqrt(gamma) I ], then D=FᵀC. This is a joint-neural-input demixing regression, not independent PCA of marginal tensors. Exact deterministic eigendecomposition replaces randomized SVD. The unregularized case uses a documented pseudoinverse. Tests compare the fit against a separate augmented-design SVD calculation.",
              "All seven nonempty factorial subsets are separate: time, role, outcome, role×outcome, role×time, outcome×time, and role×outcome×time. No time-dependent terms are merged into main effects. The per-neuron grand mean is an intercept, not a demixed component. Equal-cell ANOVA sums exactly to the input, with orthogonal target variances. Each temporal target has two fixed components; binary non-temporal targets have one. These ranks were fixed before evaluating test trials.",
              "Every fit uses one neuron mean and SD from its fitting trials in its selected epoch/window only. dPCA then subtracts the equal-weight condition/time grand mean, also from fitting data. Test data retain these training parameters. Four condition means have equal weights in the loss; unequal trial counts therefore affect precision rather than factorial weights. Separate balanced downsampling checks use equal counts per cell in training and test separately. Twenty descriptive balanced subsamples retain 129 trials per condition, with the final regularizer held fixed.",
              "ANOVA target fractions sum to one. Encoder/decoder subspaces from different marginalizations generally overlap, so component reconstruction energies and individual full-data variance reductions must NOT be summed as explained-variance percentages. component_demixing.csv reports each decoded component's exact score-variance partition and its target fraction. Full reconstruction is grand + sum(F_phi D_phi X); its residual is saved. Adding that residual reconstructs the input exactly. Reconstruction is generally approximate before adding the residual.", "",
              "## Descriptive fits", "", "| Analysis | Columns | Bins | Lambda | Joint train R² | Hz RMSE |", "|---|---:|---:|---:|---:|---:|"]
    for r in models.itertuples():
        lines.append(f"| {r.analysis} | {r.n_neural_columns} | {r.n_bins} | {r.regularizer:g} | {r.training_joint_reconstruction_r2:.3f} | {r.training_hz_rmse:.3f} |")
    lines += ["", "Complete marginal fractions, target reconstruction errors, and conditional bootstrap intervals are in marginal_variance.csv and bootstrap_variance_intervals.csv. The intervals resample 10-original-trial blocks, keeping every neuron's entire time course together; they condition on the final selected regularizer. Shaded component intervals additionally condition on the final fitted axes and scaling. They do not incorporate axis-selection uncertainty, establish significance of a selected axis, or estimate across-session variability.", "",
              "## Held-out validation", "",
              "Five contiguous outer trial folds, with five original trials purged at each train/test boundary, evaluate within-session transfer over trial order. Three blocked inner folds tune lambda on outer TRAINING trials only, using summed prediction errors for all seven marginal targets. Normalization and model fitting are repeated within each inner fold. Test trials never choose lambda, normalization, rank, or neuron inclusion. A shuffled stratified-fold comparison exposes sensitivity to nearby-trial dependence; a blocked count-balanced sensitivity separately down-samples train/test cells.",
              "The primary validation metric predicts held-out CONDITION MEANS from reconstructed TRAINING templates without using test neural activity as input. The separate projection/reconstruction metric feeds held-out activity into the fitted decoder and is not forecasting or independent neural prediction. Scores are pooled from SSEs across folds; zero is the appropriate no-structure baseline for a target, negative scores are retained. Fold spread is descriptive because folds share training observations; five folds are not five independent sessions.", "",
              "| Analysis | Validation | Total template R² | Role family R² | Outcome family R² |", "|---|---|---:|---:|---:|"]
    for name in models.analysis:
        for method in ("blocked", "stratified", "blocked_balanced"):
            d = cv[(cv.analysis == name) & (cv.cv_method == method)].set_index("metric").value
            lines.append(f"| {name} | {method} | {d['total_template_prediction_r2']:.3f} | {d['role_template_prediction_r2']:.3f} | {d['outcome_template_prediction_r2']:.3f} |")
    lines += ["", "Role-family scores combine role and role×time, and outcome-family scores combine outcome and outcome×time. The mixed role×outcome terms are reported individually in cv_marginal_errors.csv and are not double-counted in these families. Final all-trial fits and their inner-selected lambdas are descriptive; they are separate from untouched outer-test evaluations.", "",
              "## Restricted shuffle controls and limits on statistical support", "",
              "Only feedback has label-shuffle controls. For each population and tested factor, whole-trial labels are shuffled within original-trial blocks of 50 × the other factor × recorded-subject choice × previous outcome × token bins (0–5, 6–10, >=11). Each shuffle reruns the SAME nested blocked evaluation, including training-only lambda selection. Neural rows, neuron covariance, within-trial time structure, chronological folds and the other factor stay intact. Original condition counts are preserved globally. Mobility of labels is reported, since homogeneous strata weaken the control.",
              "This is an observational conditional-exchangeability negative control. Exchangeability within these coarse strata is not established by the dataset; unmeasured task state, sequence structure and residual token differences can remain. Reference tail fractions use (1 + null values >= observed)/(1+B); they are NOT presented as confirmatory p-values, and no claim of statistically significant role/outcome encoding is made. There is no per-bin significance search, no bin-level shuffle, and no cross-session inference.", "",
              "| Analysis | Family | Observed blocked R² | Shuffle reference tail | Mean fraction labels changed |", "|---|---|---:|---:|---:|"]
    for r in shuffle.itertuples():
        lines.append(f"| {r.analysis} | {r.family} | {r.observed_template_r2:.3f} | {r.reference_tail_fraction:.4f} | {r.mean_fraction_labels_changed:.2%} |")
    lines += ["", "## Task confounding and trial-order drift", "",
              "Covariates are read at ORIGINAL trial rows. Previous outcome/player are computed on the full 1,022-trial sequence before neural filtering, so removed trials do not become false adjacent trials. Unknown first-trial history remains unknown and gets its own shuffle stratum; only the nuisance classifier imputes behavioral covariates using training-fold medians/missing indicators. Neural NaNs are never imputed.",
              "Both choice columns, recent outcome/player history, captured-token count, task-block position, difficulty, trial duration and trial order are summarized by condition. Captured tokens, duration and block position are strongly associated with outcome; they can be downstream task/event correlates rather than pre-existing causal confounders. Adding them to a nuisance-only classifier is an association diagnostic, not a claim that adjusting them identifies a causal reward effect. No targeted neural regression axes are estimated.", "",
              "| Nuisance predictor set | Target | Mean blocked-fold AUC |", "|---|---|---:|"]
    for (model, target), frame in nuis.groupby(["model", "target"]):
        lines.append(f"| {model} | {target} | {frame.auc.mean():.3f} |")
    for epoch in ("feedback", "choice"):
        d = drift[drift.epoch == epoch]
        lines.append(f"\n{epoch}: maximum absolute order correlation after descriptive condition-mean subtraction = {d.condition_residual_spearman_order.abs().max():.3f}. This is QC, not a multiple-comparison-corrected drift test.")
    state = available.groupby("availability").size().to_dict()
    lines += ["", f"Choice-window bin/trial availability: {state}. These classifications use the freshly reconstructed choice/feedback event intervals. Current-trial outcome labels at choice are retrospective grouping; they are not evidence that reward information was available before feedback. Even if a choice bin is after feedback, the models do not identify what information the animal used.",
              "Reward feedback, sensory cues, movement, consumption, termination and trial duration may covary. dPCA does not distinguish these mechanisms, and explained variance is neither causal evidence nor a uniquely identified representation. Population/window-specific scaling changes variance denominators; axes from separate 13- and 7-column fits are not automatically aligned. Both populations use the identical 879 trial IDs and outer/inner split policies.", "",
              "## Scientific conclusion", "",
              "Descriptive results: regularized demixed projections and exact ANOVA target partitions characterize one simultaneous session in the selected windows. Supported validation results are the explicitly reported held-out template/projection scores, sampling-balance comparisons and conditional resampling summaries; they do not by themselves establish significance of task coding. Negative template R² means training templates do not predict the held-out target better than its zero-structure baseline. A positive score indicates measured within-session predictability under that evaluation, not unique task encoding or generalization.",
              "No confirmatory role/outcome significance, causal representation, or across-animal/session generalization is established. There is ONE independent recording session. Further work would require additional sessions, a justified observational/randomization design, time/behavior controls, and independent validation of unit isolation and event semantics. No TDR was begun.", "",
              "## Reproduce and sources", "", "Run `.venv/bin/python scripts/08_dpca.py`, or execute `notebooks/03_dpca.ipynb` using `.venv/bin/python scripts/09_execute_dpca_notebook.py`. Relevant tests run in the notebook's final cell. statistical_design.json records the design before fitting; cv_trial_ledger.csv preserves all original trial identities through inner and outer splits. demixed_models.npz contains tensors in Hz and standardized units, intercepts, encoders, decoders, scores, reconstructions and residuals. created_files.txt and output_checksums.json inventory the completed run.", "",
              "Canonical method: [Kobak et al. (2016)](https://doi.org/10.7554/eLife.10989); [official source at the pinned commit](https://github.com/machenslab/dPCA/tree/1def5b15854638811a25257dc0b68074ab5a1be0). The independently implemented augmented-design solution is numerically tested against the source formulation; no external auto-CV/shuffle routine that could break simultaneous trial structure is used. [Dataset](https://dandiarchive.org/dandiset/001435); [Chen et al. (2026)](https://doi.org/10.1038/s41586-025-09885-0). Cached canonical and author sources include checksums and license information."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
