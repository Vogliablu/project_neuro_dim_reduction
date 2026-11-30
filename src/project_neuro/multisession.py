"""Prespecified pilot validation: session estimates remain separate throughout."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .session_analysis import (prepare_session, session_specs, dump,
                                run_session_pca, run_session_dpca)
from .tdr import fit_tdr
from .tdr_statistics import (contrast_bootstrap, finish_lalo_summary,
                              summarize_incremental, prediction_contrast_bootstrap, ACTOR_SE, OBSERVER_SE)
from .tdr_workflow import (blocked_validation, savefig, condition_tables, VARIANTS,
                            plot_geometry, prediction_intervals)


def run_session_tdr(prepared, output_dir, n_bootstrap=200):
    """Same published-form regressions and original-row CV, one audited session."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "run_status.json", {"status": "fitting", "session": prepared.spec.key})
    selected = prepared.behavior.iloc[prepared.rows]
    datasets = {pop: prepared.window_counts(pop) for pop in prepared.populations}
    condition_tables(selected).to_csv(out / "regression_condition_counts.csv", index=False)
    summary, angles, contrast, failures, models = contrast_bootstrap(datasets, selected, n_bootstrap)
    for name, frame in [("paired_contrast_summary", summary), ("bootstrap_angles", angles),
                        ("bootstrap_contrasts", contrast), ("resampling_failures", failures)]:
        frame.insert(0, "session", prepared.spec.key)
        frame.to_csv(out / f"{name}.csv", index=False)
    valid_primary = {p for p, variant in models if variant == "primary"}
    if not valid_primary:
        dump(out / "run_status.json", {"status": "blocked", "session": prepared.spec.key,
                                       "reason": "no primary model passed count/rank criteria; see resampling_failures.csv"})
        return summary.iloc[:0]
    archive, sensitivities, method_status, cv_tables = {}, [], [], [[] for _ in range(7)]
    for population, counts in datasets.items():
        if (population, "primary") not in models:
            method_status.append({"population": population, "method": "tdr", "status": "blocked: primary fit minimum-count/rank criteria"})
            continue
        model = models[(population, "primary")]
        plot_geometry(model, f"{len(prepared.populations[population])}_{population}", out)
        for variant, options in VARIANTS.items():
            use = selected.congruent.to_numpy() if variant == "congruent_only" else np.ones(len(selected), bool)
            try:
                sensitivity = fit_tdr(counts[use], selected.iloc[np.flatnonzero(use)], **options)
                sensitivities.append({"session": prepared.spec.key, "population": population, "variant": variant,
                                      **sensitivity.angles(), "delta_degrees": sensitivity.angles()[OBSERVER_SE] - sensitivity.angles()[ACTOR_SE],
                                      "n_trials": int(use.sum()), "status": "complete"})
            except ValueError as exc:
                sensitivities.append({"session": prepared.spec.key, "population": population, "variant": variant,
                                      "n_trials": int(use.sum()), "status": f"blocked: {exc}"})
        for key, value in {"axes": model.axes, "mean_counts": model.mean, "scale_counts": model.scale,
                           "original_trial_rows": prepared.rows, "window_counts": counts,
                           "array_columns": prepared.populations[population]}.items():
            archive[f"{population}__{key}"] = value
        for axis, regression in model.regressions.items():
            for field in ("coefficients", "q", "r", "training_mask"):
                archive[f"{population}__{axis}__{field}"] = regression[field]
        print(f"{prepared.spec.key} {population}: blocked train-only validation...", flush=True)
        result = blocked_validation(counts, prepared.behavior, prepared.rows, population, out)
        for target, value in zip(cv_tables, result):
            target.extend(value)
        method_status.append({"population": population, "method": "tdr", "status": "complete"})
    names = ["heldout_switch_predictions", "heldout_projections", "cv_fold_metrics", "cv_angles",
             "cv_trial_ledger", "cv_target_dependencies", "cv_training_cell_counts"]
    cv_frames = {}
    for name, rows in zip(names, cv_tables):
        frame = pd.DataFrame(rows)
        frame.insert(0, "session", prepared.spec.key)
        frame.to_csv(out / f"{name}.csv", index=False)
        cv_frames[name] = frame
    np.savez_compressed(out / "tdr_models.npz", **archive)
    predictions = cv_frames["heldout_switch_predictions"]
    prediction_columns = ["population", "n_heldout_trials", "n_switches", "se_auc", "behavior_auc", "combined_auc",
                          "incremental_auc", "incremental_brier_improvement"]
    incremental = summarize_incremental(predictions) if len(predictions) else pd.DataFrame(columns=prediction_columns)
    if len(predictions):
        prediction_ci, prediction_draws = prediction_contrast_bootstrap(predictions, prepared.behavior, n_bootstrap)
        prediction_ci.to_csv(out / "prediction_bootstrap_intervals.csv", index=False)
        prediction_draws.to_csv(out / "prediction_bootstrap_draws.csv", index=False)
        incremental = incremental.merge(prediction_ci, on="population", validate="one_to_one")
    incremental.insert(0, "session", prepared.spec.key)
    incremental.to_csv(out / "prediction_summary.csv", index=False)
    summary = summary[summary.population.isin(valid_primary)].merge(incremental.drop(columns="session"), on="population", how="left", validate="many_to_one")
    summary["n_columns"] = summary.population.map({p: len(c) for p, c in prepared.populations.items()})
    summary["subject"] = prepared.spec.subject
    summary["date"] = prepared.spec.date
    metrics = cv_frames["cv_fold_metrics"]
    summary["n_cv_axis_folds"] = summary.population.map(
        cv_frames["cv_angles"].groupby("population").fold.nunique() if len(cv_frames["cv_angles"]) else {})
    summary["n_cv_prediction_folds"] = summary.population.map(
        predictions.groupby("population").fold.nunique() if len(predictions) else {})
    prediction_fields = [c for c in incremental if c not in ("session", "population")]
    summary.loc[summary.variant != "primary", prediction_fields + ["n_cv_axis_folds", "n_cv_prediction_folds"]] = np.nan
    summary["prediction_axis_variant"] = np.where(summary.variant == "primary", "primary", "not evaluated for adjusted axes")
    summary.to_csv(out / "session_estimates.csv", index=False)
    pd.DataFrame(sensitivities).to_csv(out / "sensitivity_estimates.csv", index=False)
    pd.DataFrame(method_status).to_csv(out / "method_status.csv", index=False)
    dump(out / "run_status.json", {"status": "complete" if len(summary) else "blocked",
                                  "session": prepared.spec.key, "n_base_trials": len(prepared.rows),
                                  "n_fitted_populations": len(set(k[0] for k in models)),
                                  "n_failed_resampling_fits": len(failures), "n_attempted_bootstraps": n_bootstrap,
                                  "censored_base_switch_targets": int((selected.switch_endpoint < 0).sum()),
                                  "inference": "conditional within-session uncertainty; pilot descriptive comparison"})
    return summary


def frozen_artifact_hashes(root):
    """Protect completed notebook/results bytes while new analyses are written."""
    root = Path(root)
    files = [p for d in ("pca", "dpca", "tdr") for p in (root / f"results/{d}/Lalo_20230223").rglob("*") if p.is_file()]
    files += [root / f"notebooks/{n}" for n in ("02_preprocessing_pca.ipynb", "03_dpca.ipynb", "04_tdr.ipynb")]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run_multisession(root, output_dir=None, n_bootstrap=200):
    root = Path(root)
    out = Path(output_dir) if output_dir else root / "results/multisession_validation"
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "run_status.json", {"status": "validating", "population_significance_claim": False})
    before = frozen_artifact_hashes(root)
    dump(out / "prior_artifact_hashes.json", before)
    dump(out / "statistical_design.json", {
        "candidates": [s.key for s in session_specs(root)], "selection": "three smallest plain processed NWBs on distinct additional dates; no neural-effect screening",
        "coverage_rule": "90% columns, joint complete trial/time cases both epochs; nested 98% columns on same rows if >=3",
        "response": "sum feedback [0,.6) counts; bins 30–35 centers .05–.55s; common training normalization",
        "contrast": "signed angle(observer outcome,SE) minus signed angle(actor outcome,SE), same episode draw and fitted model",
        "bootstrap": {"replicates": n_bootstrap, "seed": 2026, "cluster": "three consecutive original switch episodes; intact population trial vectors"},
        "CV": "5 chronological trial blocks, purge 5 original rows; full sequence targets recomputed within each train/test mask; no relaxation of regression cell-count criteria",
        "prediction": "fixed C=1 train-only logistic SE, behavior and behavior+SE; identical OOF trials for AUC difference",
        "inference": "pilot session-level descriptive distributions; no population-level test; no neuron concatenation or Bayesian model",
        "95_percent": "never analyzed; original Lalo block unchanged"})
    statuses, estimates = [], []
    with threadpool_limits(limits=1):
        lalo = finish_lalo_summary(root, out / "Lalo_20230223/paired_summary", n_bootstrap)
        # Fresh audit and fits preserve old results, and make subject handling
        # identical between the legacy reference and the new pilot recordings.
        for spec in session_specs(root):
            destination = out / spec.key
            try:
                prepared = prepare_session(root, spec, destination / "audit")
            except (ValueError, KeyError, AssertionError) as exc:
                statuses.append({"session": spec.key, "stage": "audit", "status": "blocked", "reason": str(exc)})
                continue
            statuses.append({"session": spec.key, "stage": "audit", "status": "complete", "reason": ""})
            for method, runner in [("pca", run_session_pca), ("dpca", run_session_dpca)]:
                if spec.key == "Lalo_20230223":
                    statuses.append({"session": spec.key, "stage": method, "status": "retained_existing", "reason": "completed artifacts preserved"})
                    continue
                try:
                    result = runner(prepared, destination / method)
                    statuses.append({"session": spec.key, "stage": method, "status": "complete" if len(result) else "blocked", "reason": "see per-method failures" if not len(result) else ""})
                except ValueError as exc:
                    statuses.append({"session": spec.key, "stage": method, "status": "blocked", "reason": str(exc)})
            result = run_session_tdr(prepared, destination / "tdr", n_bootstrap)
            if len(result):
                estimates.append(result)
            statuses.append({"session": spec.key, "stage": "tdr", "status": "complete" if len(result) else "blocked", "reason": "see regression/fold status files"})
    frame = pd.concat(estimates, ignore_index=True) if estimates else pd.DataFrame()
    frame.to_csv(out / "session_results.csv", index=False)
    status = pd.DataFrame(statuses)
    status.to_csv(out / "analysis_status.csv", index=False)
    qc_rows = []
    for spec in session_specs(root):
        audit = out / spec.key / "audit"
        state = json.loads((audit / "audit_status.json").read_text())
        retained = pd.read_csv(audit / "retained_trials.csv") if (audit / "retained_trials.csv").exists() else pd.DataFrame()
        condition_counts = retained.groupby(["player", "reward"]).size() if len(retained) else {}
        n_candidate_columns = np.nan
        if (audit / "inclusion_criteria.csv").exists():
            eligibility = pd.read_csv(audit / "inclusion_criteria.csv")
            candidate = eligibility[np.isclose(eligibility.minimum_column_coverage, .90)].iloc[0]
            n_candidate_columns = int(candidate.n_columns)
        qc_rows.append({"session": spec.key, "subject": spec.subject, "recorded_agent": spec.agent,
                        "audit_status": state["status"], "candidate_columns_90": n_candidate_columns,
                        "candidate_complete_trials": len(retained),
                        "actor_rewarded": condition_counts.get((1, 1), 0), "actor_unrewarded": condition_counts.get((1, 0), 0),
                        "observer_rewarded": condition_counts.get((0, 1), 0), "observer_unrewarded": condition_counts.get((0, 0), 0),
                        "included_trials": len(retained) if state["status"] == "complete" else 0})
    pd.DataFrame(qc_rows).to_csv(out / "session_qc_summary.csv", index=False)
    after = frozen_artifact_hashes(root)
    if before != after:
        raise ValueError("A completed single-session artifact was modified")
    plot_pilot(frame, out)
    write_report(root, out, frame, status, lalo)
    provenance = {"prior_artifacts_unchanged": True, "n_prior_hashes": len(before),
                  "code_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "src/project_neuro").glob("*.py")},
                  "packages": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "h5py", "matplotlib")}}
    dump(out / "provenance.json", provenance)
    result = {"status": "complete", "n_candidate_sessions": 4, "n_audit_valid": int(((status.stage == "audit") & (status.status == "complete")).sum()),
              "n_tdr_sessions": int(frame.session.nunique()) if len(frame) else 0,
              "n_recorded_animals": int(frame.subject.nunique()) if len(frame) else 0,
              "prior_artifacts_unchanged": True, "population_significance_claim": False}
    dump(out / "run_status.json", result)
    return result


def plot_pilot(frame, out):
    import matplotlib.pyplot as plt
    if not len(frame):
        return
    sessions = list(frame.session.unique())
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for j, session in enumerate(sessions):
        d = frame[frame.session == session]
        for row in d.itertuples():
            offset = -.1 if row.population == "coverage90" else .1
            x = j + offset
            color = "#2878b5" if row.variant == "primary" else "#c86420"
            marker = "o" if row.population == "coverage90" else "s"
            axes[0].plot([x, x], [row.delta_ci_low, row.delta_ci_high], color=color, alpha=.65)
            axes[0].scatter(x, row.delta_degrees, color=color, marker=marker, s=38)
            if row.variant == "primary" and np.isfinite(getattr(row, "se_auc", np.nan)):
                axes[1].scatter(x, row.se_auc, color="#2878b5", marker=marker)
                axes[1].scatter(x, row.behavior_auc, color="0.35", marker=marker)
                axes[1].scatter(x, row.combined_auc, color="#c86420", marker=marker)
                axes[2].scatter(x, row.incremental_auc, color="#2878b5", marker=marker)
    axes[0].axhline(0, color="0.5", ls="--")
    axes[1].axhline(.5, color="0.5", ls="--")
    axes[2].axhline(0, color="0.5", ls="--")
    axes[0].set(ylabel="Δθ (degrees)", title="Paired episode bootstrap\nBlue: primary; orange: tokens/duration")
    axes[1].set(ylabel="Pooled held-out AUC", ylim=(.3, 1), title="Blue: neural SE; gray: behavior\nOrange: behavior + SE")
    axes[2].set(ylabel="AUC(behavior + SE) − AUC(behavior)", title="Incremental prediction\nPositive values favor adding SE")
    for ax in axes:
        ax.set_xticks(range(len(sessions)), [s.replace("_", "\n") for s in sessions], rotation=25, ha="right", fontsize=8)
    fig.suptitle("Pilot sessions fitted separately; circles: 90% coverage, squares: matched 98% subset\nIntervals are conditional within session; no population-level significance test")
    savefig(fig, out, "session_comparison")


def write_report(root, out, frame, status, lalo):
    def table(data, cols):
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, row in data.iterrows():
            lines.append("| " + " | ".join(f"{row[c]:.3f}" if isinstance(row[c], (float, np.floating)) else str(row[c]) for c in cols) + " |")
        return "\n".join(lines)
    text = ["# Independent-recording pilot validation of existing TDR", "",
            "## Prespecified design and provenance", "",
            "Candidates were chosen before estimating neural effects from the existing DANDI manifest: Lalo 20230228 (59.2 MB), Offenbach 20230109 (60.8 MB), Offenbach 20221220 (70.7 MB). All are processed plain NWBs on distinct dates, with DANDI spike-sorting metadata, not small raw ecephys or behavior-only assets. Remote asset SHA256 values and pinned behavioral sources are in data/reference/multisession. The reference Lalo 20230223 session is retained. Download commands are in data/reference/multisession/SELECTION.md.", "",
            "Each recording is audited independently using the NWB subject/date, pinned per-date probe-subject table, original behavioral CSV and author subject/agent conventions (Offenbach agent 0; Lalo agent 1). Source player is preserved as source_player; analysis player=1 consistently means recorded subject actor. Choice is the original acting-player choice for the paper-code convention, with recorded-subject choice tested separately. Both animals' actor- and self-referenced switch flags and observed future distances must reproduce. Histories are reconstructed on full original sequences; conservative congruent same-arena 1R/1NR/2NR labels remain distinct from stored labels.", "",
            "Coverage90 selects columns with >=90% finite bins in each epoch, then requires complete trial activity across all selected columns and all 60 bins in both epochs. A >=98% subset is evaluated on exactly the same trials if it has at least three columns. No per-session threshold tuning, missing-to-zero replacement, neuron pooling across sessions, or rescue of failed alignment is allowed. Exact spike fingerprints identify each selected column independently; common event starts and recorded-subject reaction times validate trial order. Sorted row identity does not certify isolation quality. The original blocked Lalo 95% subset remains blocked and unused.", "",
            "## Paired Lalo summary", "",
            table(lalo, ["population", "variant", "delta_degrees", "delta_ci_low", "delta_ci_high", "fraction_gt_zero", "n_valid"]), "",
            "Δθ = angle(observer outcome, switch evidence) − angle(actor outcome, switch evidence). Both angles use the same fitted model on each draw, retaining their dependence; 200 draws of three consecutive switch-episode clusters preserve intact simultaneous neural vectors and original histories. The very same draws are used for tokens/duration adjustment and matched populations. The primary Lalo draws reproduce the archived bootstrap angles numerically. Fraction above zero is a descriptive bootstrap fraction, not a population p-value. Intervals are conditional on the selected neurons and this one recording. Unknown terminal future endpoints cannot define an episode and are excluded from bootstrap sampling only, with counts saved; full outcome fits retain base trials.", "",
            "## Inclusion and failures", "", table(status, ["session", "stage", "status", "reason"]), "",
            table(pd.read_csv(out / "session_qc_summary.csv"), ["session", "audit_status", "candidate_columns_90", "candidate_complete_trials", "actor_rewarded", "actor_unrewarded", "observer_rewarded", "observer_unrewarded", "included_trials"]), "",
            "See each audit directory for missingness/coverage and original trial IDs, condition counts, unit mappings, event checks, behavioral definitions and explicit failure stage. No failed session or fold is silently replaced by a smaller favorable population. Coverage98 exclusions are saved separately. The PCA and canonical dPCA implementations are reused through session-parameterized functions, with shared-epoch PCA and nested trial-level dPCA regularization. Existing completed notebook/result bytes are hash-checked and preserved.", "",
            "## Session-level estimates", ""]
    if len(frame):
        text += [table(frame, ["session", "population", "variant", "n_columns", "n_base_trials", "actor_outcome__observer_outcome", ACTOR_SE, OBSERVER_SE,
                               "delta_degrees", "delta_ci_low", "delta_ci_high", "fraction_gt_zero"]), "",
                 table(frame[frame.variant == "primary"], ["session", "population", "n_heldout_trials", "n_cv_axis_folds", "n_cv_prediction_folds", "se_auc", "behavior_auc", "combined_auc", "incremental_auc", "incremental_brier_improvement"]), ""]
        primary = frame[frame.variant == "primary"]
        valid_sessions = list(primary.session.unique())
        text += ["## Findings and negative results", "",
                 f"Only **{len(valid_sessions)} recording sessions** passed all prespecified audits: " + ", ".join(valid_sessions) +
                 ". Thus only one of the three additional candidates supplies a valid new population. The two timing-failed candidates remain excluded; this pilot does not establish dataset-wide replication.", ""]
        for session in valid_sessions:
            d = primary[(primary.session == session) & (primary.population == "coverage90")].iloc[0]
            adjusted_rows = frame[(frame.session == session) & (frame.population == "coverage90") & (frame.variant == "tokens_duration_adjusted")]
            adjusted_text = "adjusted fit blocked (see per-session fit failures). "
            if len(adjusted_rows):
                adjusted = adjusted_rows.iloc[0]
                adjusted_text = f"adjusted Δθ={adjusted.delta_degrees:.2f}° [{adjusted.delta_ci_low:.2f}, {adjusted.delta_ci_high:.2f}]. "
            control = primary[(primary.session == session) & (primary.population == "coverage98_matched")]
            text.append(f"- **{session}, {int(d.n_columns)} columns/{int(d.n_base_trials)} trials:** primary Δθ={d.delta_degrees:.2f}° "
                        f"[{d.delta_ci_low:.2f}, {d.delta_ci_high:.2f}], fraction >0={d.fraction_gt_zero:.3f}; " +
                        adjusted_text +
                        f"Held-out SE AUC={d.se_auc:.3f}, behavior={d.behavior_auc:.3f}, combined={d.combined_auc:.3f}; "
                        f"incremental AUC={d.incremental_auc:+.4f}.")
            if len(control):
                r = control.iloc[0]
                text.append(f"  Matched {int(r.n_columns)}-column control: Δθ={r.delta_degrees:.2f}° "
                            f"[{r.delta_ci_low:.2f}, {r.delta_ci_high:.2f}], fraction >0={r.fraction_gt_zero:.3f}; "
                            f"SE AUC={r.se_auc:.3f}, incremental AUC={r.incremental_auc:+.4f}.")
        text += ["", "The primary angular contrast is positive in both full coverage90 populations. "
                 "However, the Lalo contrast loses its positive interval after token/duration adjustment, "
                 "and the smaller Offenbach population has broad uncertainty spanning zero. Geometry is "
                 "therefore sensitive to task-correlated activity and neuron inclusion. The new session "
                 "does not provide positive held-out neural SE discrimination, and neither primary population "
                 "shows incremental predictive benefit over the behavioral baseline. These negative findings "
                 "are retained; no test-score-based axis inversion is used to repair AUC below chance. "
                 "Prediction values refer to primary axes only; adjusted-axis predictions were not fitted.", ""]
        for session in ("Lalo_20230228", "Offenbach_20230109"):
            conflict_file = out / session / "audit/alignment_failures.csv"
            if conflict_file.exists():
                conflicts = pd.read_csv(conflict_file)
                complete = conflicts[conflicts.interval_diagnostic_complete]
                individual = int(conflicts.n_individually_infeasible_columns.sum())
                text.append(f"{session}: {len(conflicts)} trial–event intersections fail among the candidate complete rows. "
                            f"There are {individual} column–trial count sequences with no individually feasible start. "
                            f"{len(complete)} failed events have unique individual intervals for all columns but an empty common intersection. "
                            "Numerically small boundary conflicts are still failures of the exact validated model; "
                            "partial-column intersections are not presented as whole-population contradiction bounds. "
                            "No tolerance widening or row removal was used. See alignment_conflict_bounds.csv.")
        text += [""]
    text += ["## Validation and interpretation", "",
             "TDR independently fits target + choice + intercept OLS for recorded-subject actor outcome, observer outcome and switch evidence in every valid simultaneous population. Responses are sums of six 100-ms feedback bins [0,600) ms (indices 30–35, centers 50–550 ms). One pooled per-neuron training mean/SD is shared across regressions. Separate positive-diagonal QR on [target,choice] preserves signed orientations: increasing unrewarded indicator and increasing −min(future distance,3). Axes are never jointly orthogonalized, made acute, or relabeled dPCA components.", "",
             "Five chronological original-trial blocks with a five-row purge fit axes and fixed-C=1 logistic readouts from training data only. Future switch targets and past histories are reconstructed independently inside each behavioral partition, including rows lacking neural data. Every future dependency must stay entirely inside its partition. Held-out unrewarded-trial SE, behavioral and combined predictions use identical trial identities. AUC increments are combined minus behavior baseline; Brier improvement is baseline error minus combined error. Folds lacking the paper's >5 outcome×choice or >10 SE-level×choice cells are blocked, with coverage reported; omitted folds do not count as successful validation. No held-out tuning is performed.", "",
             "Prediction bootstrap intervals resample the same held-out original switch-episode clusters across all three readouts, conditional on the observed fitted folds; they do not refit axes or represent new sessions. Terminal rows without a known full-sequence future endpoint are excluded only from those uncertainty draws, with eligible/excluded counts saved. Reported point AUC still uses all eligible held-out predictions. Both five-fold coverage and the smaller predictive trial count after selecting unrewarded trials are explicit in session_results.csv.", "",
             "The behavioral baseline includes current-trial captured tokens and total duration. These are complete-trial covariates and are not guaranteed to be available by exactly 600 ms after feedback. Thus the comparison evaluates retrospective within-session association, not an online forecast using a strictly time-limited information set. No subsequent-trial target, next choice, or switch endpoint is used as a predictor.", "",
             "The paired contrast is a metric-dependent descriptive relation, not evidence of uniquely identified accumulation. Token/duration adjustment can remove task-related signal or introduce post-treatment bias and does not remove reward/termination sensory or motor confounding. Raw-count, cell-balanced, drift-adjusted, choice and congruence sensitivities are retained per session. Predictive claims require held-out performance and incremental value, not a monotonic in-sample supervised projection.", "",
             "Pilot dates are distinct behavioral recordings; repeated recordings from the same animal are not independent animals, and stable cells could recur across dates without verified longitudinal identity. Session estimates are compared descriptively without concatenating neurons or treating neuron count/bootstrap trials as the number of independent sessions. No population-level significance, causal interpretation, line attractor, or generalization beyond these selected pilots is established. Candidate selection favors small processed files and may not represent the dataset.", "",
             "## Reproduction", "",
             "Run scripts/12_download_pilot_sessions.py once, then scripts/14_execute_multisession_notebook.py to execute notebooks/05_multisession_validation.ipynb. Reusable SessionSpec/PreparedSession audits and PCA/dPCA adapters are in session_analysis.py; paired inference is in tdr_statistics.py; session TDR and reporting are in multisession.py. All existing notebooks and results are retained. No new dimensionality-reduction method, Bayesian model, commit or push is used.", "",
             "Sources: [DANDI 001435](https://dandiarchive.org/dandiset/001435); [Chen et al. Methods and Figure 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/); [pinned author source](https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/tree/34ed82a7f34137da3d8e97347140a4f9ef4353d7)."]
    (out / "REPORT.md").write_text("\n".join(text) + "\n")
