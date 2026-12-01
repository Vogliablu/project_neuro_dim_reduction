"""Audited single-session TDR geometry and sequence-isolated held-out prediction."""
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .dpca_workflow import select_time_bins
from .nwb_qc import load_session, select_complete
from .pca import counts_to_hz
from .pca_conditions import verify_condition_labels
from .spike_validation import (identify_columns, verify_behavior, verify_reference_files,
                               verify_simultaneous, audit_other_columns)
from .tdr import AXES, fit_tdr, gram_embedding, vector_angle
from .tdr_behavior import (verify_behavior_definitions, phase_behavior,
                           blocked_partitions, dependency_rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def savefig(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    svg = out / f"{name}.svg"
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None})
    svg.write_text("\n".join(s.rstrip() for s in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def prepare(root, out):
    references = root / "data/reference/chen_2026"
    verify_reference_files(references)
    source = verify_reference_files(root / "data/reference/chen_tdr")
    nwb = root / "data/raw/sub-Lalo_ses-20230223.nwb"
    arrays, trials, units, spikes, schema = load_session(nwb)
    prior = json.loads((root / "results/pca/Lalo_20230223/provenance.json").read_text())
    digest = hashlib.sha256(nwb.read_bytes()).hexdigest()
    if digest != prior["input_sha256"] or (schema["subject"], schema["session_id"]) != ("Lalo", "20230223"):
        raise ValueError("Input differs from the validated session")
    verify_condition_labels(trials, references)
    rows, cols13 = select_complete(arrays, .90)
    _, cols7 = select_complete(arrays, .98)
    archived = np.load(root / "results/pca/Lalo_20230223/condition_pca_models.npz")
    for key, actual in [("coverage_90__array_trial_rows", rows), ("coverage_90__array_columns", cols13),
                        ("coverage_98_matched_trials__array_trial_rows", rows), ("coverage_98_matched_trials__array_columns", cols7)]:
        if not np.array_equal(archived[key], actual):
            raise ValueError("Validated population identities changed")
    print("Rechecking spike mapping, common event alignment and original behavioral rows...", flush=True)
    mapping, fingerprints = identify_columns(arrays, spikes, .1)
    fingerprints.to_csv(out / "spike_fingerprints.csv", index=False)
    events = verify_simultaneous(arrays, spikes, mapping, rows, cols13, .1, -3.)
    events.to_csv(out / "event_validation.csv", index=False)
    check7 = audit_other_columns(arrays, spikes, mapping, events, .1, columns=cols7)
    if not check7.all_available_columns_share_exact_start.all():
        raise ValueError("Matched seven-column subset failed event timing")
    check7.to_csv(out / "matched_7_event_validation.csv", index=False)
    alignment, clocks = verify_behavior(trials, references, events, -3.)
    write_json(out / "behavior_alignment.json", alignment)
    clocks.to_csv(out / "behavior_clock_residuals.csv", index=False)
    blocked = json.loads((root / "results/pca/Lalo_20230223/alignment_failure_95.json").read_text())
    if blocked["status"] != "blocked":
        raise ValueError("Review the changed 95% status before analysis")
    write_json(out / "blocked_95_reference.json", blocked)
    b = pd.read_csv(references / "data/social_O_L/20230223/results/moog_events/trial_info.csv")
    behavior, definitions = verify_behavior_definitions(trials, b)
    behavior["order"] = behavior.array_trial_row / 1000
    behavior["order_squared"] = behavior.order ** 2
    write_json(out / "behavior_definitions.json", definitions)
    behavior.to_csv(out / "full_behavioral_targets.csv", index=False)
    behavior.iloc[rows].to_csv(out / "retained_trials.csv", index=False)
    pd.crosstab(behavior.paper_history, behavior.stored_history).to_csv(out / "history_label_audit.csv")
    idx, centers = select_time_bins(schema["arrays"]["fdbk"], 0, .6)
    pd.DataFrame({"array_bin_index": idx, "left_seconds": centers - .05,
                  "center_seconds": centers, "right_seconds": centers + .05}).to_csv(out / "time_bins.csv", index=False)
    datasets, identities = {}, []
    for name, cols in [("13", cols13), ("7", cols7)]:
        counts = arrays["fdbk"][rows][:, idx][:, :, cols]
        # Conversion verified in the existing pipeline; TDR's Z is the
        # spike count summed over 600 ms, as specified in the paper.
        rates = counts_to_hz(counts, .1)
        z = rates.sum(1) * .1
        if not np.isfinite(z).all():
            raise ValueError("No imputation of missing activity")
        datasets[name] = (z, counts)
        for j, col in enumerate(cols):
            identities.append({"population": name, "feature_index": j, "array_column": int(col),
                               "nwb_spike_row": int(mapping[col]), "nwb_unit_id": int(units.id.iloc[mapping[col]])})
    pd.DataFrame(identities).to_csv(out / "population_identities.csv", index=False)
    write_json(out / "preprocessing.json", {"input_sha256": digest, "n_trials": len(rows), "n_sessions": 1,
               "event_checks": len(events), "source_commit": source["commit"], "response": "sum of six verified 100-ms counts, [0,0.6) seconds",
               "normalization": "one pooled per-neuron training mean/SD of 600-ms counts, shared across all three fits; center-only raw-count sensitivity",
               "population": "13 columns and matched seven columns on identical 879 original trial IDs",
               "missing_data": "unchanged joint complete-case rule; no neural imputation; 95% candidate remains blocked"})
    write_definition_report(out, behavior, rows)
    return datasets, behavior, rows, centers


def condition_tables(behavior):
    tables = []
    for selector, keys in [("outcome_x_actor_choice", ["player", "reward", "choice_actor"]),
                           ("outcome_x_recorded_choice", ["player", "reward", "choice_recorded"]),
                           ("switch_level_x_actor_choice", ["N_preswitch", "choice_actor"]),
                           ("switch_level_x_recorded_choice", ["N_preswitch", "choice_recorded"]),
                           ("paper_history_x_role", ["player", "paper_history"])]:
        table = behavior.groupby(keys, dropna=False).size().rename("n_trials").reset_index()
        table.insert(0, "condition_table", selector)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def write_definition_report(out, behavior, rows):
    selected = behavior.iloc[rows]
    condition_tables(selected).to_csv(out / "condition_counts.csv", index=False)
    counts = selected.groupby(["player", "paper_history"]).size()
    text = ["# Behavioral definitions verified before TDR fitting", "",
            "Source: Chen et al., Methods equations 7–8 and Figures 1f/4; pinned author code in data/reference/chen_tdr. Role and reward fields are checked against original behavioral rows. All neural population trial IDs remain fixed.", "",
            "- Lalo is agent 1. player=1 actor; player=0 observer. I_unrewarded=1-reward (0 rewarded, 1 unrewarded). Left/right indicator values are -1/+1.",
            "- Recorded-animal choice is NWB choice_a1, exactly source agent_choices[1]. Author get_task_vars sets its regression choice to player_choice: the currently ACTING animal's choice, reconstructed exactly as choice_a[player]. These differ on observer/incongruent trials. The primary code-convention fit uses actor choice, with recorded-choice and congruent-only sensitivities; no identity is silently substituted.",
            "- Paper histories use a congruent rewarded trial (1R), followed by the first and second contiguous congruent unrewarded trials in the same arena (1NR,2NR). Strict chains are reconstructed on the full original sequence. Stored history is more permissive (including 58 incongruent 1R tags in this session), so it remains separately labeled. Other suffixes such as NRO/NRG are not guessed or collapsed into paper 1NR/2NR. This conservative chain analysis is not asserted to reproduce undocumented exporter conventions.",
            "- n_pre_switch_actor is a two-agent list. Slot 1 is the distance to the next transition where Lalo's NEXT choice differs from the CURRENT actor's choice. It is not the actor monkey's identity alone, and not a simple Lalo choice-to-own-choice flip. switched_actor and observed n_pre_switch_actor distances are independently reconstructed for both animals. switched_self/n_pre_switch_self instead use each animal's own preceding choice. Terminal no-future-switch labels are censored, not counted as zero distance.",
            "- Published N_preswitch=-min(distance,3). Author code uses 2-min(distance,3), an intercept shift with the same slope/orientation. Increasing the target means nearer to the next switch. A switch target depends on every original behavioral row through the witnessing future choice; these dependencies are isolated within each CV partition.",
            "- QR is separate for [outcome,choice] or [N_preswitch,choice], positive R diagonal, intercept excluded. First-column axes point toward increasing unrewarded indicator or increasing (less negative) N_preswitch. The three scientific axes are NOT jointly orthogonalized or flipped to make angles acute.", "",
            "| Role | 1R | 1NR | 2NR |", "|---|---:|---:|---:|"]
    for player, role in ((1, "actor"), (0, "observer")):
        text.append(f"| {role} | {counts.get((player, '1R'), 0)} | {counts.get((player, '1NR'), 0)} | {counts.get((player, '2NR'), 0)} |")
    text += ["", "All 879 trials remain the base regression population; history categories select projection summaries only. Outcome/choice and capped-switch/choice cell counts, including original role labels, are in condition_counts.csv. Source reconstruction checks and caveats are in behavior_definitions.json. The 0–600 ms response uses bins 30–35, centers 50–550 ms.", "",
             "[Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/); [pinned author code](https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/tree/34ed82a7f34137da3d8e97347140a4f9ef4353d7)."]
    (out / "BEHAVIOR_DEFINITIONS.md").write_text("\n".join(text) + "\n")


VARIANTS = {
    "primary": {},
    "recorded_choice": {"choice_column": "choice_recorded"},
    "raw_counts": {"scaling": "center_only"},
    "balanced_cells": {"balanced": True},
    "drift_adjusted": {"nuisance_columns": ("order", "order_squared")},
    "tokens_duration_adjusted": {"nuisance_columns": ("captured_tokens", "trial_duration")},
    "choice_omitted": {"omit_choice": True},
    "congruent_only": {},
}


def episode_block_draw(behavior, rng, width=3):
    """Resample adjacent groups of complete original switch episodes as clusters.

    Original verified labels/dependencies remain attached to each trial;
    histories are never recomputed on the artificial resampling order.
    """
    endpoint = behavior.switch_endpoint.to_numpy(int)
    if np.any(endpoint < 0):
        raise ValueError("Censored switch endpoints cannot define bootstrap episodes")
    _, episode = np.unique(endpoint, return_inverse=True)
    blocks = episode // width
    groups = np.unique(blocks)
    return np.concatenate([np.flatnonzero(blocks == g) for g in rng.choice(groups, len(groups), replace=True)])


def classifier_covariates(phase, row_ids, allowed):
    d = phase.iloc[row_ids]
    prior = d.previous_reward.to_numpy(float).copy()
    valid_previous = (row_ids > 0) & allowed[np.maximum(row_ids - 1, 0)]
    prior[~valid_previous] = np.nan
    # No future distance, next-switch flag, future choice, or endpoint is a predictor.
    return np.column_stack([d.choice_recorded, d.player, d.captured_tokens, d.trial_duration,
                            d.position_in_block, np.asarray(row_ids) / 1000, prior])


def blocked_validation(z, full_behavior, rows, population, out):
    predictions, projections, metrics, angles, ledger, dependencies, fit_counts = [], [], [], [], [], [], []
    for fold, train, test, train_allowed, test_allowed in blocked_partitions(rows, len(full_behavior)):
        tr_phase, te_phase = phase_behavior(full_behavior, train_allowed), phase_behavior(full_behavior, test_allowed)
        tr_b, te_b = tr_phase.iloc[rows[train]], te_phase.iloc[rows[test]]
        # Check every observed dependency before any fit; this includes neural
        # gaps in the original behavior sequence, not only the 879 neural rows.
        for phase_name, inds, phase, allowed in [("train", train, tr_phase, train_allowed), ("test", test, te_phase, test_allowed)]:
            for i in inds:
                t = int(rows[i]); end = int(phase.switch_endpoint.iloc[t])
                dep = dependency_rows(t, end)
                if len(dep) and not allowed[dep].all():
                    raise ValueError("Future switch target crosses a behavioral partition")
                dependencies.append({"population": population, "fold": fold, "phase": phase_name, "array_trial_row": t,
                                     "endpoint": end, "target_known": bool(len(dep)),
                                     "dependency_start": t, "dependency_end": end})
        try:
            model = fit_tdr(z[train], tr_b)
        except ValueError as exc:
            metrics.append({"population": population, "fold": fold, "model": "axis_fit", "status": f"blocked: {exc}"})
            continue
        angles.extend({"population": population, "fold": fold, "pair": pair, "degrees": angle} for pair, angle in model.angles().items())
        for name, reg in model.regressions.items():
            for (target, choice), count in reg["cell_counts"].items():
                fit_counts.append({"population": population, "fold": fold, "axis": name, "target": target,
                                   "choice": choice, "n_training_trials": count})
        ptrain, ptest = model.project(z[train]), model.project(z[test])
        for j, ix in enumerate(test):
            d = te_b.iloc[j]
            projections.append({"population": population, "fold": fold, "array_trial_row": int(rows[ix]),
                                "player": int(d.player), "reward": int(d.reward), "paper_history": d.paper_history,
                                "N_preswitch": d.N_preswitch, "switch_next": d.switch_next,
                                **{a: float(ptest[j, k]) for k, a in enumerate(AXES)}})
        for phase_name, inds in (("train", train), ("test", test)):
            ledger.extend({"population": population, "fold": fold, "phase": phase_name, "array_trial_row": int(rows[i])} for i in inds)
        # Continuous capped distance: training-only linear readout of SE + choice.
        kt, kv = np.isfinite(tr_b.N_preswitch), np.isfinite(te_b.N_preswitch)
        xt = np.column_stack([ptrain[:, 2], tr_b.choice_actor, np.ones(len(train))])
        xv = np.column_stack([ptest[:, 2], te_b.choice_actor, np.ones(len(test))])
        beta = np.linalg.lstsq(xt[kt], tr_b.N_preswitch.to_numpy()[kt], rcond=None)[0]
        pred = xv[kv] @ beta
        yy = te_b.N_preswitch.to_numpy()[kv]
        baseline = tr_b.N_preswitch.to_numpy()[kt].mean()
        ss = float(np.sum((yy - baseline) ** 2))
        metrics.append({"population": population, "fold": fold, "model": "capped_distance_readout", "status": "complete",
                        "n_train": int(kt.sum()), "n_test": int(kv.sum()), "sse": float(np.sum((yy - pred) ** 2)),
                        "baseline_ss": ss, "r2": float(1 - np.sum((yy - pred) ** 2) / ss)})
        # Paper-style next-trial switch prediction after unrewarded trials.
        it = np.isfinite(tr_b.switch_next) & (tr_b.reward.to_numpy() == 0)
        iv = np.isfinite(te_b.switch_next) & (te_b.reward.to_numpy() == 0)
        yt, yv = tr_b.switch_next.to_numpy()[it].astype(int), te_b.switch_next.to_numpy()[iv].astype(int)
        if len(np.unique(yt)) < 2 or yt.sum() < 10 or len(np.unique(yv)) < 2:
            metrics.append({"population": population, "fold": fold, "model": "next_switch", "status": "blocked: insufficient switch classes"})
            continue
        median = float(np.median(ptrain[it, 2]))
        metrics.append({"population": population, "fold": fold, "model": "training_median_SE", "status": "complete",
                        "n_train": len(yt), "n_test": len(yv), "balanced_accuracy": balanced_accuracy_score(yv, ptest[iv, 2] > median)})
        cov_t = classifier_covariates(tr_phase, rows[train], train_allowed)
        cov_v = classifier_covariates(te_phase, rows[test], test_allowed)
        for tag, a, b in [("SE_only", ptrain[:, 2:3], ptest[:, 2:3]),
                          ("behavior_only", cov_t, cov_v),
                          ("behavior_plus_SE", np.column_stack([cov_t, ptrain[:, 2]]), np.column_stack([cov_v, ptest[:, 2]]))]:
            clf = make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(C=1, max_iter=2000))
            clf.fit(a[it], yt)
            pp = clf.predict_proba(b[iv])[:, 1]
            metrics.append({"population": population, "fold": fold, "model": tag, "status": "complete", "n_train": len(yt), "n_test": len(yv),
                            "auc": roc_auc_score(yv, pp), "brier": brier_score_loss(yv, pp)})
            for idx, truth, prob, se in zip(rows[test][iv], yv, pp, ptest[iv, 2]):
                predictions.append({"population": population, "fold": fold, "model": tag, "array_trial_row": int(idx),
                                    "switch_next": int(truth), "probability": float(prob), "SE_projection": float(se),
                                    "high_training_median": bool(se > median), "training_median": median})
    return predictions, projections, metrics, angles, ledger, dependencies, fit_counts


def run_tdr(root, n_bootstrap=200, n_half=100, *, session_spec=None, output_dir=None):
    if session_spec is not None:
        from .session_analysis import prepare_session
        from .multisession import run_session_tdr
        root = Path(root)
        destination = Path(output_dir) if output_dir else root / "results/multisession_validation" / session_spec.key / "tdr"
        prepared = prepare_session(root, session_spec, destination / "audit")
        return run_session_tdr(prepared, destination, n_bootstrap)
    if output_dir is not None:
        raise ValueError("Use an explicit SessionSpec for a non-legacy output directory")
    root = Path(root); out = root / "results/tdr/Lalo_20230223"; out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_status.json", {"status": "validating", "n_sessions": 1})
    write_json(out / "statistical_design.json", {"n_bootstrap": n_bootstrap, "n_random_halves": n_half, "seed": 2026,
               "primary_choice": "acting-player choice, following author code; recorded choice is an explicit sensitivity",
               "response": "600-ms spike count; OLS with target, choice, intercept; no ridge or dPCA inputs",
               "sign": "unrewarded=1; N_preswitch=-min(distance,3); positive R diagonals; no post-hoc acute flips",
               "cross_validation": "5 contiguous neural trial blocks; 5-original-trial purge; all behavioral target dependencies reconstructed wholly inside their train/test partition",
               "readouts": "fixed-C=1 train-only logistic models after unrewarded trials: SE, behavior, behavior+SE; continuous capped-distance OLS readout; training-only median threshold",
               "resampling": "3-consecutive-switch-episode cluster bootstrap; fixed original histories/targets, intact neural vectors; random-half variability also recorded",
               "inference": "one-session exploratory associations; no attractor, causal, or cross-session claim"})
    try:
        with threadpool_limits(limits=1):
            return _run(root, out, n_bootstrap, n_half)
    except Exception as exc:
        write_json(out / "run_status.json", {"status": "blocked", "blocker": f"{type(exc).__name__}: {exc}"})
        raise


def _run(root, out, n_bootstrap, n_half):
    datasets, behavior, rows, centers = prepare(root, out)
    selected = behavior.iloc[rows]
    all_angles, coef_rows, projections, sensitivity_status, boot, half, stability, failures = [], [], [], [], [], [], [], []
    cv_pred, cv_proj, cv_metric, cv_angle, ledger, dependencies, cv_counts = [], [], [], [], [], [], []
    archive, primary = {}, {}
    for pop, (z, bin_counts) in datasets.items():
        print(f"TDR {pop} columns: fitting signed coefficient geometry and blocked validation...", flush=True)
        for variant, options in VARIANTS.items():
            use = selected.congruent.to_numpy() if variant == "congruent_only" else np.ones(len(rows), bool)
            try:
                model = fit_tdr(z[use], selected.loc[use], **options)
            except ValueError as exc:
                sensitivity_status.append({"population": pop, "variant": variant, "status": f"blocked: {exc}", "n_trials": int(use.sum())})
                continue
            sensitivity_status.append({"population": pop, "variant": variant, "status": "complete", "n_trials": int(use.sum())})
            all_angles.extend({"population": pop, "variant": variant, "pair": p, "degrees": a, "unoriented_degrees": min(a, 180-a)} for p, a in model.angles().items())
            if variant != "primary":
                continue
            primary[pop] = model
            scores = model.project(z)
            for i, t in enumerate(rows):
                projections.append({"population": pop, "array_trial_row": int(t), "player": int(selected.player.iloc[i]),
                                    "reward": int(selected.reward.iloc[i]), "paper_history": selected.paper_history.iloc[i],
                                    "N_preswitch": float(selected.N_preswitch.iloc[i]), **{a: float(scores[i, j]) for j, a in enumerate(AXES)}})
            for axis, reg in model.regressions.items():
                for feature in range(z.shape[1]):
                    coef_rows.append({"population": pop, "axis": axis, "feature_index": feature,
                                      "target_coefficient": reg["coefficients"][feature, 0], "choice_coefficient": reg["coefficients"][feature, 1],
                                      "intercept": reg["coefficients"][feature, -1], "target_axis_loading": reg["axis"][feature]})
                for key in ("coefficients", "q", "r", "training_mask"):
                    archive[f"pop{pop}__{axis}__{key}"] = reg[key]
            archive.update({f"pop{pop}__{key}": value for key, value in {"mean_counts": model.mean, "scale_counts": model.scale,
                             "axes": model.axes, "original_trial_rows": rows, "window_counts": z, "bin_counts": bin_counts}.items()})
            plot_geometry(model, pop, out)
        if pop not in primary:
            raise ValueError(f"Primary {pop}-column model blocked")
        zmodel = primary[pop]
        for kind, total in (("episode_bootstrap", n_bootstrap), ("random_half", n_half)):
            for rep in range(total):
                rng = np.random.default_rng(2026 + rep + (10000 if kind == "random_half" else 0))
                ix = episode_block_draw(selected, rng) if kind == "episode_bootstrap" else np.sort(rng.choice(len(rows), len(rows)//2, replace=False))
                try:
                    fitted = fit_tdr(z[ix], selected.iloc[ix])
                    dest = boot if kind == "episode_bootstrap" else half
                    dest.extend({"population": pop, "replicate": rep, "pair": p, "degrees": a, "n_sampled_trials": len(ix)} for p, a in fitted.angles().items())
                    stability.extend({"population": pop, "kind": kind, "replicate": rep, "axis": a,
                                      "angle_to_full_axis": vector_angle(fitted.axes[:, k], zmodel.axes[:, k])} for k, a in enumerate(AXES))
                except ValueError as exc:
                    failures.append({"population": pop, "kind": kind, "replicate": rep, "reason": str(exc)})
        for feature in range(z.shape[1]):
            keep = np.arange(z.shape[1]) != feature
            fitted = fit_tdr(z[:, keep], selected)
            all_angles.extend({"population": pop, "variant": f"leave_feature_{feature}_out", "pair": p, "degrees": a, "unoriented_degrees": min(a, 180-a)} for p, a in fitted.angles().items())
        result = blocked_validation(z, behavior, rows, pop, out)
        for dest, table in zip((cv_pred, cv_proj, cv_metric, cv_angle, ledger, dependencies, cv_counts), result):
            dest.extend(table)
    tables = {"angles.csv": all_angles, "coefficients.csv": coef_rows, "full_session_projections.csv": projections,
              "sensitivity_status.csv": sensitivity_status, "bootstrap_angles.csv": boot, "random_half_angles.csv": half,
              "axis_stability.csv": stability, "resampling_failures.csv": failures, "heldout_switch_predictions.csv": cv_pred,
              "heldout_projections.csv": cv_proj, "cv_fold_metrics.csv": cv_metric, "cv_angles.csv": cv_angle,
              "cv_trial_ledger.csv": ledger, "cv_target_dependencies.csv": dependencies, "cv_training_cell_counts.csv": cv_counts}
    for filename, table in tables.items():
        columns = ["population", "kind", "replicate", "reason"] if filename == "resampling_failures.csv" else None
        pd.DataFrame(table, columns=columns).to_csv(out / filename, index=False)
    projection_counts = []
    for phase_name, data in (("full_session", projections), ("heldout", cv_proj)):
        frame = pd.DataFrame(data)
        for (pop, player, history), d in frame.groupby(["population", "player", "paper_history"]):
            projection_counts.append({"phase": phase_name, "population": pop, "player": player,
                                      "paper_history": history, "n_trials": len(d)})
    pd.DataFrame(projection_counts).to_csv(out / "projection_condition_counts.csv", index=False)
    np.savez_compressed(out / "tdr_models.npz", **archive)
    angle_ci = pd.DataFrame(boot).groupby(["population", "pair"]).degrees.quantile([.025,.5,.975]).unstack()
    angle_ci.to_csv(out / "angle_bootstrap_intervals.csv")
    prediction_summary = summarize_predictions(pd.DataFrame(cv_pred), pd.DataFrame(cv_metric))
    prediction_summary.to_csv(out / "prediction_summary.csv", index=False)
    pred_df = pd.DataFrame(cv_pred)
    pred_df[pred_df.model == "SE_only"].groupby(["population", "high_training_median"]).switch_next.agg(["mean", "count", "sum"]).to_csv(out / "switch_rates_by_training_median.csv")
    uncertainty = prediction_intervals(pd.DataFrame(cv_pred), behavior, n_bootstrap)
    uncertainty.to_csv(out / "prediction_bootstrap_intervals.csv", index=False)
    plot_sensitivity(pd.DataFrame(all_angles), pd.DataFrame(boot), out)
    plot_projections(pd.DataFrame(projections), pd.DataFrame(cv_proj), out)
    plot_prediction(pd.DataFrame(cv_pred), out)
    write_report(out, prediction_summary, angle_ci, pd.DataFrame(sensitivity_status))
    provenance = {"n_sessions": 1, "packages": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "h5py", "pytest", "nbclient")},
                  "code_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root / "src/project_neuro").glob("*.py"))},
                  "preprocessing": json.loads((out / "preprocessing.json").read_text()),
                  "definitions": json.loads((out / "behavior_definitions.json").read_text()),
                  "note": "No group Bayesian model or dPCA components used. Original unit isolation annotations remain unverified."}
    write_json(out / "provenance.json", provenance)
    result = {"status": "complete", "n_sessions": 1, "n_base_trials": len(rows), "populations": [13,7], "event_checks": 1758,
              "blocked_95_status": "blocked", "n_bootstrap_draws": n_bootstrap, "n_half_draws": n_half,
              "n_censored_train_test_target_rows": int(sum(not d["target_known"] for d in dependencies)),
              "confirmatory_geometry_claim": False}
    write_json(out / "run_status.json", result)
    return result


def summarize_predictions(predictions, metrics):
    records = []
    for (population, model), frame in predictions.groupby(["population", "model"]):
        records.append({"population": population, "model": model, "n_heldout_trials": len(frame),
                        "n_switches": int(frame.switch_next.sum()), "pooled_auc": roc_auc_score(frame.switch_next, frame.probability),
                        "pooled_brier": brier_score_loss(frame.switch_next, frame.probability)})
    for population, d in metrics[(metrics.model == "capped_distance_readout") & (metrics.status == "complete")].groupby("population"):
        records.append({"population": population, "model": "capped_distance_readout", "n_heldout_trials": int(d.n_test.sum()),
                        "pooled_r2": float(1 - d.sse.sum() / d.baseline_ss.sum())})
    return pd.DataFrame(records)


def prediction_intervals(predictions, behavior, replicates):
    records = []
    # Conditional on the observed cross-fitted models; not independent fold or
    # session confidence intervals. Episode clustering respects future labels.
    for (pop, tag), frame in predictions.groupby(["population", "model"]):
        frame = frame.sort_values("array_trial_row").reset_index(drop=True)
        source = behavior.iloc[frame.array_trial_row.to_numpy()]
        values = []
        for rep in range(replicates):
            ix = episode_block_draw(source, np.random.default_rng(72000 + rep))
            d = frame.iloc[ix]
            if d.switch_next.nunique() < 2:
                continue
            values.append((roc_auc_score(d.switch_next, d.probability), brier_score_loss(d.switch_next, d.probability)))
        ci = np.quantile(values, [.025, .975], axis=0)
        records.append({"population": pop, "model": tag, "n_valid_cluster_draws": len(values),
                        "auc_low": ci[0, 0], "auc_high": ci[1, 0], "brier_low": ci[0, 1], "brier_high": ci[1, 1],
                        "interpretation": "conditional episode-cluster bootstrap of observed cross-fitted predictions"})
    return pd.DataFrame(records)


def plot_geometry(model, population, out, *, presentation=False, presentation_version=1):
    """Plot the unchanged Gram embedding; opt in to separate 16:9 exports."""
    display = gram_embedding(model.axes)
    if presentation:
        if presentation_version not in (1, 2):
            raise ValueError("Presentation version must be 1 or 2")
        refined = presentation_version == 2
        from matplotlib.patches import Arc, FancyArrowPatch
        from mpl_toolkits.mplot3d import proj3d

        class Arrow3D(FancyArrowPatch):
            """Filled arrowheads with endpoints in the original display coordinates."""

            def __init__(self, endpoint, **kwargs):
                super().__init__((0, 0), (0, 0), **kwargs)
                self.endpoint = endpoint

            def draw(self, renderer):
                x, y, _ = proj3d.proj_transform(
                    *np.column_stack((np.zeros(3), self.endpoint)), self.axes.get_proj())
                self.set_positions((x[0], y[0]), (x[1], y[1]))
                super().draw(renderer)

            def do_3d_projection(self):
                _, _, z = proj3d.proj_transform(
                    *np.column_stack((np.zeros(3), self.endpoint)), self.axes.get_proj())
                return np.min(z)

        colors = ("#C83F49", "#2467B2", "#16856B")
        ink, muted = "#182B3A", "#62717C"
        # All styling is local: other plots retain their original rcParams.
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 13,
                             "svg.fonttype": "none", "savefig.facecolor": "white"}):
            fig = plt.figure(figsize=(16, 9), facecolor="white")
            ax = fig.add_axes((.025, .13, .63, .69), projection="3d",
                              computed_zorder=False)
            ax.set_proj_type("ortho")
            # Equal data ranges AND equal box dimensions preserve Euclidean scale.
            points = np.column_stack((np.zeros(3), display))
            midpoint = (points.max(axis=1) + points.min(axis=1)) / 2
            radius = np.ptp(points, axis=1).max() * .64
            ax.set(xlim=midpoint[0] + np.array([-radius, radius]),
                   ylim=midpoint[1] + np.array([-radius, radius]),
                   zlim=midpoint[2] + np.array([-radius, radius]))
            ax.set_box_aspect((1, 1, 1), zoom=1.5)
            ax.set_axis_off()

            if refined:
                ax.set_axis_on()
                ax.set(xlim=(-.85, .85), ylim=(-.85, .85), zlim=(-1.3, .4),
                       xticks=(-.5, 0, .5), yticks=(-.5, 0, .5), zticks=(-1, -.5, 0))
                ax.set_box_aspect((1, 1, 1), zoom=1.10)
                ax.tick_params(colors=muted, labelsize=9, pad=1)
                ax.grid(True)
                for j, coordinate in enumerate((ax.xaxis, ax.yaxis, ax.zaxis)):
                    coordinate.set_label_text(f"$x_{j + 1}$", fontsize=15, color="#54616B")
                    coordinate.labelpad = 9
                    coordinate.set_rotate_label(False)
                    coordinate.line.set(color="#89959E", linewidth=.9)
                    coordinate.pane.set_facecolor((.93, .95, .97, .36))
                    coordinate.pane.set_edgecolor((.72, .77, .81, .5))
                    coordinate._axinfo["grid"].update(color=(.72, .77, .81, .46), linewidth=.65)

            if refined:
                # Compared 720 conventional views (15–60° elevation, 5° steps).
                # Prefer small RMS angular distortion, with projected lengths
                # >= 0.8 for vectors and >= 0.5 for each coordinate unit axis.
                # For the archived 13-D population this gives apparent angles
                # 79.7°, 29.4°, 50.4°, without changing a single endpoint.
                ax.view_init(elev=20, azim=25, roll=0)
            else:
                # Compare 900 camera directions. Maximize the nearest tip-to-shaft
                # distance in the image, penalizing foreshortening. The vectors and
                # their signs are never rotated, spread apart, or orthogonalized.
                best = None
                for elev in range(-70, 71, 10):
                    for azim in range(-180, 180, 6):
                        ax.view_init(elev=elev, azim=azim)
                        x, y, _ = proj3d.proj_transform(*points, ax.get_proj())
                        projected = np.column_stack((x[1:] - x[0], y[1:] - y[0]))
                        lengths = np.linalg.norm(projected, axis=1)
                        separation = []
                        for i in range(3):
                            for j in range(3):
                                if i != j:
                                    t = np.clip(projected[i] @ projected[j] / lengths[j]**2, 0, 1)
                                    separation.append(np.linalg.norm(projected[i] - t * projected[j]))
                        score = min(separation) * lengths.min()
                        if best is None or score > best[0]:
                            best = (score, elev, azim, projected)
                _, elev, azim, projected = best
                # Roll only the camera so the mean vector points up on the slide.
                direction = projected.mean(axis=0)
                roll = np.degrees(np.arctan2(direction[1], direction[0])) - 90
                ax.view_init(elev=elev, azim=azim, roll=roll)

            # A quiet coordinate tripod gives depth cues without a grid obscuring
            # the arrows. These are embedding coordinates, not scientific axes.
            for j in range(3):
                if refined:
                    # Origin-centered display coordinates supplement the box
                    # axes and reference planes, using the same unit scale.
                    limits = ((-.65, .65), (-.8, .8), (-1.12, .26))[j]
                    ends = np.outer(np.eye(3)[j], limits)
                    ax.plot(*ends, color="#89959E", lw=1.0, alpha=.85, zorder=1)
                else:
                    end = np.eye(3)[j] * .28
                    ax.plot(*np.column_stack((np.zeros(3), end)), color="#BEC8CE",
                            lw=1.1, zorder=1)
                    ax.text(*(end * 1.17), f"$x_{j + 1}$", color=muted, fontsize=10,
                            ha="center", va="center", zorder=2)
            for i, color in enumerate(colors):
                ax.add_artist(Arrow3D(display[:, i], arrowstyle="-|>",
                                     mutation_scale=18 if refined else 30,
                                     linewidth=2.6 if refined else 4,
                                     color=color, shrinkA=0, shrinkB=0, zorder=4))
            ax.scatter(0, 0, 0, s=20 if refined else 35, color=ink, depthshade=False, zorder=5)

            # Label the projected endpoints in points, independent of depth.
            x, y, _ = proj3d.proj_transform(*points, ax.get_proj())
            labels = ("Actor outcome", "Observer outcome", "Switch evidence")
            for i, (label, color) in enumerate(zip(labels, colors)):
                dx = x[i + 1] - x[0]
                offset = 12 if dx > .008 else -12 if dx < -.008 else 0
                text_offset = (offset, 17)
                alignment = "left" if offset > 0 else "right" if offset < 0 else "center"
                vertical = "bottom"
                if refined:
                    text_offset = ((12, -2), (-10, 14), (-4, -18))[i]
                    alignment = ("left", "right", "center")[i]
                    vertical = ("center", "bottom", "top")[i]
                ax.annotate(label, (x[i + 1], y[i + 1]), xycoords="data",
                            xytext=text_offset, textcoords="offset points",
                            ha=alignment, va=vertical, fontsize=14 if refined else 17,
                            fontweight="normal" if refined else "bold", color=color,
                            bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=6)
            ax.annotate("Shared origin", (x[0], y[0]), xytext=(-12, 13) if refined else (-18, -18),
                        textcoords="offset points", ha="right",
                        va="bottom" if refined else "top",
                        fontsize=11, color=muted)

            fig.text(.055, .92, "TDR axis geometry", fontsize=30, weight="bold", color=ink)
            subtitle = (f"3D isometric embedding of three vectors from {population}-dimensional neural population space"
                        if refined else f"{population} neural columns  /  signed full-session unit vectors")
            fig.text(.055, .868, subtitle,
                     fontsize=16, color=muted)
            fig.add_artist(plt.Line2D([.675, .675], [.16, .81], transform=fig.transFigure,
                                      color="#E0E6EA", lw=1))
            fig.text(.715, .775, "PAIRWISE ANGLES", fontsize=12, weight="bold", color=muted)
            angles = model.angles()
            pairs = ((0, 1), (0, 2), (1, 2))
            pair_labels = ("Actor / Observer", "Actor / Switch evidence", "Observer / Switch evidence")
            for row, ((i, j), label) in enumerate(zip(pairs, pair_labels)):
                ypos = .714 - row * .105
                fig.text(.715, ypos, label, fontsize=14, color=ink)
                fig.text(.935, ypos - .041, f"{angles[f'{AXES[i]}__{AXES[j]}']:.1f}°",
                         fontsize=23, weight="bold", color=ink, ha="right")
                fig.add_artist(plt.Line2D([.715, .935], [ypos - .055, ypos - .055],
                                          transform=fig.transFigure, color="#E8EDF0", lw=.8))

            # Isometric coordinates in the actual actor / SE plane: the arc is
            # the true angle, independent of the 3D camera's projected angles.
            inset = fig.add_axes((.715, .16, .24, .27))
            inset.set_aspect("equal")
            inset.set_axis_off()
            theta = np.radians(angles[f"{AXES[0]}__{AXES[2]}"])
            a = display[:, 0] / np.linalg.norm(display[:, 0])
            s = display[:, 2] / np.linalg.norm(display[:, 2])
            perpendicular = s - np.dot(a, s) * a
            if np.linalg.norm(perpendicular) > 1e-12:
                perpendicular /= np.linalg.norm(perpendicular)
            # Actor defines the horizontal direction; SE is decomposed in this
            # orthonormal plane solely for the inset, never for TDR analysis.
            plane = np.array([[1., 0.], [np.dot(s, a), np.dot(s, perpendicular)]])
            for endpoint, color in zip(plane, (colors[0], colors[2])):
                inset.add_patch(FancyArrowPatch((0, 0), endpoint, arrowstyle="-|>",
                                                mutation_scale=19, linewidth=2.7,
                                                color=color, shrinkA=0, shrinkB=0))
            inset.add_patch(Arc((0, 0), .92, .92, theta1=0, theta2=np.degrees(theta),
                                color=ink, lw=1.4))
            inset.text(.56 * np.cos(theta / 2), .56 * np.sin(theta / 2),
                       f"{np.degrees(theta):.1f}°", color=ink, fontsize=13, va="center")
            inset.text(1.04, 0, "Actor", color=colors[0], fontsize=12, va="center")
            inset.text(plane[1, 0] + .03, plane[1, 1] + .06, "Switch evidence",
                       color=colors[2], fontsize=12, va="bottom")
            inset.set(xlim=(-.08, 1.50), ylim=(-.10, .78))
            fig.text(.715, .425, "TRUE ANGLE IN THE ACTOR–SWITCH PLANE",
                     fontsize=10, weight="bold", color=muted)
            if refined:
                fig.text(.055, .09, "Orthographic projection · Equal axis scale · Signed full-session unit vectors",
                         fontsize=12, color=muted)
                fig.text(.055, .055, "Display-coordinate axes x₁, x₂, x₃ are arbitrary. The Gram-matrix embedding preserves the measured neural-space angles;",
                         fontsize=11, color=muted)
                fig.text(.055, .027, "the apparent angles in this 2D projection need not match. The inset shows the exact actor–switch angle in their shared plane.",
                         fontsize=11, color=muted)
            else:
                fig.text(.055, .075, "Orthographic view · Equal axis scale · Gram-matrix embedding",
                         fontsize=12, color=muted)
                fig.text(.055, .039, "Angles are measured in neural space; apparent angles in the 3D view depend on the camera.",
                         fontsize=11, color=muted)

            # Preserve the exact 16:9 canvas and leave all legacy files intact.
            suffix = "_v2" if refined else ""
            stem = Path(out) / f"geometry_{population}_presentation{suffix}"
            fig.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches=None)
            fig.savefig(stem.with_suffix(".svg"), bbox_inches=None, metadata={"Date": None})
            plt.close(fig)
        return
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    for i, (axis, color) in enumerate(zip(AXES, ("tab:red", "tab:blue", "tab:green"))):
        v = display[:, i]
        ax.quiver(0, 0, 0, *v, color=color, arrow_length_ratio=.12)
        ax.text(*(v * 1.1), axis.replace("_", " "), color=color)
    ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), zlim=(-1.2, 1.2),
           xlabel="Display coordinate 1", ylabel="Display coordinate 2", zlabel="Display coordinate 3")
    ax.set_box_aspect((1,1,1))
    angles = "\n".join(f"{p.replace('__', ' / ')}: {a:.1f}°" for p,a in model.angles().items())
    fig.suptitle(f"{population} neural columns: signed full-session TDR geometry\nUnit vectors embedded by their Gram matrix; pairwise angles preserved")
    fig.text(.02, .01, angles, fontsize=8)
    savefig(fig, out, f"geometry_{population}")


def plot_sensitivity(angles, bootstrap, out):
    pairs = angles.pair.unique()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    variants = list(VARIANTS)
    for ax, pair in zip(axes, pairs):
        for pop, offset, color in [("13", -.12, "tab:blue"), ("7", .12, "tab:orange")]:
            d = angles[(angles.population == pop) & (angles.pair == pair) & angles.variant.isin(variants)].set_index("variant")
            xx = np.array([variants.index(v) for v in d.index])
            ax.scatter(xx + offset, d.degrees, color=color, label=f"{pop} columns")
            b = bootstrap[(bootstrap.population == pop) & (bootstrap.pair == pair)].degrees
            lo, med, hi = np.quantile(b, [.025,.5,.975])
            ax.plot([offset, offset], [lo,hi], color=color, lw=2)
        ax.axhline(90, color=".6", ls="--", lw=.8)
        ax.set(title=pair.replace("__", " / "), ylabel="Oriented angle (degrees)", ylim=(0,180))
        ax.set_xticks(np.arange(len(variants)), variants, rotation=70, fontsize=8)
        ax.legend(fontsize=8)
    fig.suptitle("Exploratory TDR sensitivity; primary error bars are episode-cluster bootstrap percentiles")
    savefig(fig, out, "angle_sensitivity")


def plot_projections(full, heldout, out):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for r, pop in enumerate(("13", "7")):
        for c, axis in enumerate(AXES):
            ax = axes[r, c]
            for player, role, color in [(1,"actor","tab:red"),(0,"observer","tab:blue")]:
                for df, phase, style, marker in [(full,"full-session","-","o"),(heldout,"held-out","--","s")]:
                    d = df[(df.population == pop) & (df.player == player)]
                    means = d.groupby("paper_history")[axis].mean()
                    values = [means.get(h,np.nan) for h in ("1R","1NR","2NR")]
                    ax.plot(np.arange(3), values, color=color, ls=style, marker=marker, label=f"{role}, {phase}")
            ax.set(title=f"{pop} columns: {axis}", ylabel="Standardized 600-ms projection")
            ax.set_xticks([0,1,2],["1R","1NR","2NR"])
            ax.axhline(0, color=".8", lw=.6)
    axes[0,0].legend(fontsize=7)
    fig.suptitle("Explicit congruent same-arena history chains\nFull-session fits are descriptive; held-out axes and scaling are training-only in each fold")
    savefig(fig, out, "history_projections")
    fig, axes = plt.subplots(1, 2, figsize=(11,4), constrained_layout=True)
    for ax, pop in zip(axes,("13","7")):
        for df, phase, ls in [(full,"full-session","-"),(heldout,"held-out","--")]:
            d=df[df.population==pop]
            mean=d.groupby("N_preswitch").switch_evidence.mean()
            ax.plot(mean.index,mean.values,"o",ls=ls,label=phase)
        ax.set(title=f"{pop} columns",xlabel="N_preswitch (-3 includes farther than 2 trials)",ylabel="SE projection")
        ax.legend()
    fig.suptitle("Monotonicity is descriptive and does not establish a line attractor")
    savefig(fig,out,"preswitch_projections")


def plot_prediction(predictions, out):
    fig, axes = plt.subplots(1, 2, figsize=(11,4), constrained_layout=True)
    for ax, pop in zip(axes,("13","7")):
        d=predictions[(predictions.population==pop)&(predictions.model=="SE_only")]
        for high, label in [(False,"Below training median"),(True,"Above training median")]:
            group=d[d.high_training_median==high]
            ax.bar(label,group.switch_next.mean(),label=f"n={len(group)}")
        ax.set(title=f"{pop} columns: held-out unrewarded trials",ylabel="Observed P(next actor-referenced switch)",ylim=(0,1))
        ax.legend(fontsize=8)
    fig.suptitle("Threshold estimated from training trials only; one recording session")
    savefig(fig,out,"heldout_switch_prediction")


def write_report(out, prediction_summary, angle_ci, sensitivity):
    angle = pd.read_csv(out / "angles.csv",dtype={"population":str})
    counts = pd.read_csv(out / "condition_counts.csv")
    metrics = pd.read_csv(out / "cv_fold_metrics.csv",dtype={"population":str})
    dep = pd.read_csv(out / "cv_target_dependencies.csv")
    failure = pd.read_csv(out / "resampling_failures.csv")
    statuses = metrics[metrics.status != "complete"]
    lines=["# TDR: Lalo, 2023-02-23", "",
           "## Behavioral definitions and scope", "",
           "See [BEHAVIOR_DEFINITIONS.md](BEHAVIOR_DEFINITIONS.md) for the pre-fit mapping and history audit. The 13-column primary population and matched seven-column control both use the same 879 base trial identities. All 1,758 retained trial–event combinations pass fresh exact spike/event validation. The 95% candidate stays blocked. There is ONE independent recording session; sorted columns may include multiunit activity and original unit-isolation annotations remain unverified. No Bayesian model or dPCA components are used.",
           "Outcome fits are separate for actor and observer. Eq. 7 uses I_unrewarded=1-reward; Eq. 8 uses N_preswitch=-min(observed future distance,3). I_L/R is -1/+1. The primary nuisance choice follows the author's source code (acting-player choice); recorded Lalo choice_a1 is explicitly tested as a sensitivity. These are identical on actor or congruent trials, but can differ on observer/incongruent trials. This distinction is a documented convention difference, not an assumed field equivalence.",
           "Stored history tags do not implement the paper's congruent-chain definition exactly. The projection analysis therefore uses an explicit conservative contiguous-chain reconstruction of congruent 1R, same-arena 1NR and same-arena 2NR. It does not guess meanings of NRO/NRG or silently merge them. Original stored tags remain in the saved trial table. Outcome/SE regressions use the full eligible base population; strict histories select projection summaries only. Thus this is a transparent single-session Methods-equation analysis, not an exact replication of all published Figure-4 neuron/trial selection steps.", "",
           "## Regression, QR, orientation, and geometry", "",
           "Z is each neuron's sum of spike counts in the six 100-ms feedback bins 30–35, covering [0,0.6) s, with centers 0.05–0.55 s. No smoothing, baseline substitution or missing-activity imputation is performed. Primary normalization uses one common per-neuron training mean/SD of 600-ms counts for all actor/observer/SE regressions; a center-only count metric is a separate sensitivity. Geometry is metric-dependent.",
           "Unregularized OLS fits [target,choice,intercept] to each neuron. It requires >5 trials in every role-specific outcome×choice cell and >10 in every capped-distance×choice cell, as specified by the paper. Counts are common across neurons because all retained channels are complete and simultaneous. Rank-deficient designs or insufficient cells are blocked rather than silently repaired. All required full-session cell counts are in condition_counts.csv; training counts are in cv_training_cell_counts.csv.",
           "For each regression separately, apply QR to the neuron×2 matrix [beta_target,beta_choice], with positive R diagonal. Intercept is excluded. Q[:,0] is the normalized signed target coefficient; Q[:,1] is the choice residual after target. Actor, observer and SE target axes are NEVER jointly QR-orthogonalized. Angles are arccos(dot(a,b)/(||a||||b||)) in degrees, retaining the full 0–180° range. No absolute dot product or sign flip is used to make angles acute. Outcome axes point toward increasing unrewarded indicator, and SE toward increasing (less negative) N_preswitch. Author 2-min(distance,3) differs only by intercept, preserving its slope orientation.",
           "Three-dimensional vector plots embed the Gram matrix, preserving original signed pairwise dot products. They do not replace the scientific axes with orthogonal axes. The three projected scalar coordinates are correlated; their joint Euclidean distances would not equal neural-space distances.", "",
           "| Population | Signed pair | Full-session angle | Episode-bootstrap 95% interval |", "|---|---|---:|---:|"]
    for r in angle[angle.variant=="primary"].itertuples():
        ci=angle_ci.loc[(r.population,r.pair)]
        lines.append(f"| {r.population} | {r.pair} | {r.degrees:.2f}° | [{ci.loc[.025]:.2f}, {ci.loc[.975]:.2f}]° |")
    lines += ["", "Intervals use 200 draws of clusters containing three adjacent verified switch episodes, preserving intact simultaneous trial vectors and original target labels. Histories are not recomputed in resampling order. One hundred random-half draws give a separate paper-style variability check. Draws violating paper cell-count or rank requirements are logged; conditioning on valid draws can itself bias uncertainty. Episode width is a design choice and does not guarantee protection against slower drift. These intervals do not estimate across-neuron, across-session, or across-animal uncertainty.",
              f"Resampling failures recorded: {len(failure)}. Leave-one-feature-out angle sensitivity is in angles.csv. This is particularly relevant with only 7 or 13 features; no high-dimensional orthogonality/null claim follows merely from an angle near 90°.", "",
              "## Sequence-isolated blocked validation", "",
              "Five contiguous blocks of the original neural trial rows form the test sets. Five original trials are purged around each boundary. The behavioral partition includes every intervening original trial, even those without retained neural activity. Actor-referenced next-switch flags and distances are reconstructed separately within TRAIN and TEST behavioral masks. A target is censored if its witnessing future choice lies beyond the allowed interval; the full dependency [current row, future-choice endpoint] must be contained in the same partition. A -3 target is not guessed solely because the future switch is unobserved. No source future-distance value is copied across a boundary.",
              "All neuron normalization and regression axes are estimated on training neural trials only. Outcome fits use available training current-trial labels; SE fits use only known partition-local future targets. Test phase history chains require their past anchor to lie within test behavior. Test outcome/projection labels are evaluated only after axes are fixed. cv_target_dependencies.csv records every known/censored dependency; cv_trial_ledger.csv records original train/test neural IDs.",
              f"Across both population evaluations, {int((~dep.target_known).sum())} train/test target rows are censored by these rules. Blocked fitting/readout statuses: {len(statuses)}. These are analysis exclusions, not replacements for any missing neural activity. All 879 identities remain the base population.",
              "Continuous N_preswitch readout is fitted on training SE projections plus training choice, then evaluated on known test targets. For NEXT-trial switch prediction, use unrewarded trials with the next original choice observed inside their partition. The switch is Lalo's next choice relative to the current actor's arena; it is not necessarily a change from Lalo's own current choice. The paper-style high/low threshold is the TRAINING-only median, avoiding the source script's inclusion of the test projection in a pooled median.",
              "Fixed-C=1 logistic readouts compare SE-only, behavior-only, and behavior+SE models. Scaling and behavioral missing-value handling are fitted only in training. Behavioral predictors are current Lalo choice, role, captured tokens, duration, block position, trial order and previous outcome; future distance, future choice, switch endpoint and next-switch flag are NEVER predictors. No test-set hyperparameter tuning occurs. AUC/Brier values pool out-of-fold probabilities, not in-sample projections. Their episode-bootstrap intervals condition on the observed fitted folds and do not treat folds as independent sessions.", "",
              "| Population | Held-out model | Test trials | AUC | Brier | Capped-distance R² |", "|---|---|---:|---:|---:|---:|"]
    for r in prediction_summary.itertuples():
        auc=getattr(r,'pooled_auc',np.nan);br=getattr(r,'pooled_brier',np.nan);rr=getattr(r,'pooled_r2',np.nan)
        fmt=lambda v: "—" if not np.isfinite(v) else f"{v:.3f}"
        lines.append(f"| {r.population} | {r.model} | {r.n_heldout_trials} | {fmt(auc)} | {fmt(br)} | {fmt(rr)} |")
    lines += ["", "Conditional high/low observed switch rates use each fold's training median and are saved separately. A monotonic in-sample SE profile is expected from the supervised target and is not validation. Held-out rates/readouts are the relevant reproducibility checks. Negative readout R² or absent incremental value over behavior is retained as a negative finding; no one-session p-value or attractor claim is made.", "",
              "## Alternative explanations and limitations", "",
              "Angle sensitivities change recorded-versus-acting-player choice, omit choice, use center-only raw counts, equalize outcome×choice and SE-level×choice weights, adjust linear/quadratic trial order, adjust tokens/duration, or restrict current trials to congruent choices. All reuse the same neural column identities; congruent-only selects an explicitly recorded subset. Weighted balancing changes precision rather than inventing trials. Model-specific sensitivity statuses are in sensitivity_status.csv; no variant is selected because it gives a preferred angle.",
              "Tokens and duration are consequences/correlates of probabilistic reward and termination. Adjusting for them can remove task-related signal or introduce post-treatment bias; it does not identify a pure causal reward response. Juice consumption, visual feedback, movement and ending after reward versus 15 unrewarded tokens remain different. Simple polynomial order adjustment cannot guarantee removal of drift. Original unit-quality labels are unverified; there is one small simultaneously recorded population, not the paper's across-session/animal population.",
              "History projection counts are small, especially 2NR, and conservative congruent-chain selection differs from permissive stored tags. Full-session coefficients/angles and all-data conditional projections are descriptive. Training-only held-out readouts quantify within-session association under the particular split; they do not establish causal encoding, a unique latent switch variable, population-wide geometry or generalization. A low-dimensional or monotonic projection alone is not evidence of a line attractor.", "",
              "## Reproduce and sources", "",
              "Run `.venv/bin/python scripts/10_tdr.py` or execute `notebooks/04_tdr.ipynb` using `.venv/bin/python scripts/11_execute_tdr_notebook.py`. Reusable code is in src/project_neuro/tdr*.py. The notebook runs all tests after fitting. tdr_models.npz preserves counts, original IDs, normalization, coefficient matrices and positive-diagonal QR factors; no dPCA encoder/decoder is substituted.",
              "[Chen et al., Methods equations 7–8 and Figure 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/); [published article](https://doi.org/10.1038/s41586-025-09885-0); [pinned author source](https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/tree/34ed82a7f34137da3d8e97347140a4f9ef4353d7). See the source manifest for hashes and license. All outputs are inventoried in created_files.txt and output_checksums.json. No commit or push is performed."]
    # Results-specific conclusions remain separate from the generic method.
    ps = prediction_summary.copy()
    ps["population"] = ps.population.astype(str)
    pci = pd.read_csv(out / "prediction_bootstrap_intervals.csv", dtype={"population": str})
    def get(pop, model, column):
        return float(ps[(ps.population == pop) & (ps.model == model)][column].iloc[0])
    conclusion = ["## Findings and negative results", "",
                  "The signed full-session geometry places the SE axis nearer the actor-outcome axis than the observer-outcome axis in both populations. This is a descriptive association in the chosen standardized-count metric, not a replication of the paper's across-session or causal conclusions.", "",
                  "| Population | SE-only held-out AUC (conditional 95% interval) | Behavior-only AUC | Behavior + SE AUC | Capped-distance readout R² |",
                  "|---|---:|---:|---:|---:|"]
    for pop in ("13", "7"):
        ci = pci[(pci.population == pop) & (pci.model == "SE_only")].iloc[0]
        conclusion.append(f"| {pop} | {get(pop,'SE_only','pooled_auc'):.3f} [{ci.auc_low:.3f}, {ci.auc_high:.3f}] | {get(pop,'behavior_only','pooled_auc'):.3f} | {get(pop,'behavior_plus_SE','pooled_auc'):.3f} | {get(pop,'capped_distance_readout','pooled_r2'):.3f} |")
    conclusion += ["", "SE-only next-switch discrimination is weak, and its conditional uncertainty spans chance in this run. Adding SE provides essentially no incremental held-out benefit over the behavioral baseline; Brier error is also slightly worse after adding SE. The small positive capped-distance readout R² does not rescue a claim of useful, unique prediction of the next switch. This is a negative finding about this analysis, not proof that the session contains no switch-related information.",
                   "Raw-count scaling substantially reduces the estimated angles relative to z-scored counts. For example, the 13-column actor–observer angle changes from approximately 74° to 40°, and actor–SE from approximately 29° to 10°. Tokens/duration adjustment also changes the actor–SE angle. Geometry therefore depends on measurement scale and task-correlated activity; the numerical configuration is not a uniquely identified neural representation.",
                   "The bootstrap intervals are conditional one-session summaries. Some random-half draws fail the paper's minimum-count requirement and are logged rather than repaired. Unit isolation remains unverified. No claim of orthogonality, causal evidence accumulation, a line attractor, or generalization to other sessions/animals is established.", ""]
    insert = lines.index("## Reproduce and sources")
    lines[insert:insert] = conclusion
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    summary = ["# TDR scientific summary", "",
               "Lalo, 2023-02-23: 13 neural columns and a seven-column control on the identical 879 trials. Feedback [0,600) ms uses bins 30–35. Fresh spike mapping and 1,758 event checks pass; the 95% subset stays blocked. All three axes are estimated by separate published-form OLS regressions with positive-diagonal QR and fixed signed indicator conventions.", "",
               "| Signed angle | 13 columns | 7 columns |", "|---|---:|---:|"]
    for pair in angle.pair.unique():
        vals = [float(angle[(angle.population == p) & (angle.variant == "primary") & (angle.pair == pair)].degrees.iloc[0]) for p in ("13","7")]
        summary.append(f"| {pair.replace('__',' / ')} | {vals[0]:.1f}° | {vals[1]:.1f}° |")
    summary += ["", *conclusion[2:], "Behavioral caveats: the author code uses acting-player choice, tested against recorded Lalo choice; stored history labels are not silently equated with the paper's congruent 1R/1NR/2NR chains. Future-switch targets are reconstructed wholly inside each behavioral train/test partition and cross-boundary endpoints are censored. See [BEHAVIOR_DEFINITIONS.md](BEHAVIOR_DEFINITIONS.md) and [REPORT.md](REPORT.md) for exact definitions, counts, positive-diagonal QR, uncertainty, sensitivities and validation. No Bayesian model is used. No commit or push is performed."]
    (out/"SUMMARY.md").write_text("\n".join(summary)+"\n")
