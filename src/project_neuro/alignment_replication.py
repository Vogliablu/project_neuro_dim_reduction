"""Transparent neural trial QC and reuse of the validated population methods.

Old results are immutable inputs. New fits use only independently verified
remaining simultaneous observations, with full original behavioral identities.
"""
from dataclasses import replace
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .alignment_diagnostics import diagnose_six, audit_localization
from .session_analysis import (session_specs, prepare_session, run_session_pca,
                                run_session_dpca, dump)
from .trial_qc import quality_trial_selection, rebuild_qc_behavior, dependency_audit
from .multisession import run_session_tdr, plot_pilot, frozen_artifact_hashes
from .tdr_workflow import savefig
from .tdr_statistics import ACTOR_SE, OBSERVER_SE


def protected_hashes(root):
    root = Path(root)
    hashes = frozen_artifact_hashes(root)
    files = [p for p in (root / "results/multisession_validation").rglob("*") if p.is_file()]
    files.append(root / "notebooks/05_multisession_validation.ipynb")
    hashes.update({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    return hashes


def annotate(frame, origin, n_excluded, target_policy):
    frame = frame.copy()
    frame["analysis_origin"], frame["n_neural_qc_excluded"], frame["target_policy"] = origin, n_excluded, target_policy
    return frame


def mark_episode_subset_intervals(frame):
    """Do not label subset-refit percentiles as CIs for a full-cohort estimator.

    The inherited resampler cannot cluster unknown future endpoints. Preserve
    its descriptive distributions explicitly, while withholding full-cohort
    interval claims when resampling eligibility changes the fitted cohort.
    Point fits and cross-validated predictions are never changed.
    """
    result = frame.copy()
    if "n_bootstrap_eligible_trials" in result:
        subset = result.n_bootstrap_eligible_trials < result.n_base_trials
        for column in ("delta_ci_low", "delta_ci_high", "fraction_gt_zero"):
            if column in result:
                result[f"episode_eligible_{column}"] = result[column].where(subset)
                result.loc[subset, column] = np.nan
        result.loc[subset, "interval_scope"] = "episode-eligible subset percentiles only; full-cohort angle CI not estimated"
    if "n_prediction_bootstrap_excluded" in result:
        subset = result.n_prediction_bootstrap_excluded > 0
        for column in list(result.columns):
            if column.endswith(("_ci_low", "_ci_high")) and not column.startswith("episode_eligible_") and column not in ("delta_ci_low", "delta_ci_high"):
                result[f"episode_eligible_{column}"] = result[column].where(subset)
                result.loc[subset, column] = np.nan
    return result


def run_alignment_replication(root, output_dir=None, n_bootstrap=200):
    root = Path(root)
    out = Path(output_dir) if output_dir else root / "results/alignment_qc_replication"
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "run_status.json", {"status": "validating", "population_level_inference": False})
    before = protected_hashes(root)
    dump(out / "prior_artifact_hashes.json", before)
    policy = root / "config/alignment_qc_policy.md"
    (out / "QC_POLICY.md").write_bytes(policy.read_bytes())
    dump(out / "statistical_design.json", {
        "policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
        "selection": "unchanged 90% coverage and complete cases, union of exact failed rows dropped from both epochs/all analyses",
        "localization_gate": "<=1% failures, original identities and every remaining exact alignment/behavioral clock independently verified",
        "behavior": "full original verified sequence; neural absence does not imply behavioral absence",
        "sensitivity": "same neural rows/units, additionally censor behavior at QC excluded original rows",
        "methods": "existing shared-epoch PCA, feedback canonical dPCA with nested regularization, published-form TDR",
        "TDR": "same 0–600ms feedback counts, training-only normalization, separate signed QR, 5 chronological folds with 5-row purge",
        "bootstrap": {"replicates": n_bootstrap, "seed": 2026, "unit": "three represented switch-episode clusters, paired angles on identical draws"},
        "earlier_results": "include existing Lalo20230223 and Offenbach20221220 estimates without rerunning or overwriting neural results",
        "inference": "four distinct dates if recovered, two monkeys; conditional within-session intervals only"})
    statuses, new_estimates, censored_estimates, exclusions, target_summaries = [], [], [], [], []
    with threadpool_limits(limits=1):
        diagnostics = diagnose_six(root, out / "diagnostics")
        localization = audit_localization(root, out / "localization")
        previous = pd.read_csv(root / "results/multisession_validation/session_results.csv")
        for spec in session_specs(root):
            destination = out / spec.key
            gate = localization[localization.session == spec.key].iloc[0]
            if not gate.eligible_for_trial_qc:
                statuses.append({"session": spec.key, "method": "QC", "status": "blocked", "reason": gate.reason})
                continue
            if gate.n_failed_trials == 0:
                statuses.append({"session": spec.key, "method": "all", "status": "retained_existing", "reason": "fresh QC passes; saved neural results untouched"})
                continue
            failures = pd.read_csv(out / "localization" / spec.key / "alignment_failures.csv")
            candidate = pd.read_csv(out / "localization" / spec.key / "retained_trials.csv").array_trial_row.to_numpy(int)
            rows, excluded = quality_trial_selection(candidate, failures)
            try:
                prepared = prepare_session(root, spec, destination / "audit", neural_exclusions=excluded)
            except (ValueError, AssertionError) as exc:
                statuses.append({"session": spec.key, "method": "QC", "status": "blocked", "reason": str(exc)})
                continue
            np.testing.assert_array_equal(prepared.rows, rows)
            primary_behavior = rebuild_qc_behavior(prepared.behavior, excluded)
            barrier_behavior = rebuild_qc_behavior(prepared.behavior, excluded, conservative=True)
            prepared = replace(prepared, behavior=primary_behavior)
            primary_behavior.to_csv(destination / "audit/full_behavioral_targets.csv", index=False)
            primary_behavior.iloc[rows].to_csv(destination / "audit/retained_trials.csv", index=False)
            barrier_behavior.to_csv(destination / "audit/barrier_behavioral_targets.csv", index=False)
            audit = dependency_audit(primary_behavior, barrier_behavior, rows, excluded)
            audit.to_csv(destination / "audit/switch_dependency_qc.csv", index=False)
            target_summaries.append({"session": spec.key, "n_neural_trials": len(rows), "n_qc_excluded": len(excluded),
                                     "primary_known_distance": int(audit.primary_N_preswitch.notna().sum()),
                                     "barrier_known_distance": int(audit.censored_N_preswitch.notna().sum()),
                                     "distance_targets_censored": int((audit.primary_N_preswitch.notna() & audit.censored_N_preswitch.isna()).sum()),
                                     "next_switch_targets_censored": int((audit.primary_switch_next.notna() & audit.censored_switch_next.isna()).sum()),
                                     "history_labels_changed": int((audit.primary_history != audit.censored_history).sum()),
                                     "previous_reward_censored": int((audit.primary_previous_reward.notna() & audit.censored_previous_reward.isna()).sum())})
            e = pd.read_csv(destination / "audit/neural_exclusions.csv")
            exclusions.extend(e.to_dict("records"))
            statuses.append({"session": spec.key, "method": "QC", "status": "recovered_with_exclusions", "reason": f"{len(excluded)} failed neural rows excluded; all {2 * len(rows)} retained events pass"})
            for name, runner in (("pca", run_session_pca), ("dpca", run_session_dpca)):
                try:
                    result = runner(prepared, destination / name)
                    statuses.append({"session": spec.key, "method": name, "status": "complete" if len(result) else "blocked", "reason": "per-population results/failures saved"})
                except ValueError as exc:
                    statuses.append({"session": spec.key, "method": name, "status": "blocked", "reason": str(exc)})
            result = run_session_tdr(prepared, destination / "tdr", n_bootstrap)
            statuses.append({"session": spec.key, "method": "tdr", "status": "complete" if len(result) else "blocked", "reason": "all fold statuses retained"})
            if len(result):
                new_estimates.append(annotate(result, "new_trial_QC_analysis", len(excluded), "verified_behavior_preserved"))
            # No additional neural rows or neurons are removed for this policy.
            sensitivity = run_session_tdr(replace(prepared, behavior=barrier_behavior), destination / "barrier_sensitivity", n_bootstrap)
            if len(sensitivity):
                sensitivity = mark_episode_subset_intervals(sensitivity)
                sensitivity.to_csv(destination / "barrier_sensitivity/session_estimates.csv", index=False)
                for name in ("paired_contrast_summary.csv", "prediction_summary.csv", "prediction_bootstrap_intervals.csv"):
                    path = destination / "barrier_sensitivity" / name
                    if path.exists():
                        value = pd.read_csv(path)
                        mark_episode_subset_intervals(value).to_csv(path, index=False)
                dump(destination / "barrier_sensitivity/interval_scope.json", {
                    "geometry": "full-cohort point fits retained; unknown endpoints excluded by inherited bootstrap; subset percentiles separated from unestimated full-cohort CI",
                    "prediction": "all observed next-switch OOF point scores retained; full-cohort CIs withheld when bootstrap excludes any of those observations",
                    "raw_draws": "bootstrap_angles.csv, bootstrap_contrasts.csv and prediction_bootstrap_draws.csv are descriptive episode-eligible subset draws"})
                censored_estimates.append(annotate(sensitivity, "new_trial_QC_analysis", len(excluded), "QC_rows_as_behavioral_barriers"))
            statuses.append({"session": spec.key, "method": "barrier_sensitivity", "status": "complete" if len(sensitivity) else "blocked", "reason": "known-distance targets censored at original QC rows and CV boundaries"})
    earlier = annotate(previous, "retained_notebook05_estimates", 0, "verified_behavior_preserved")
    combined = pd.concat([earlier, *new_estimates], ignore_index=True)
    sensitivity = pd.concat(censored_estimates, ignore_index=True) if censored_estimates else pd.DataFrame()
    combined.to_csv(out / "session_results.csv", index=False)
    sensitivity.to_csv(out / "switch_censor_sensitivity.csv", index=False)
    pd.DataFrame(statuses).to_csv(out / "analysis_status.csv", index=False)
    pd.DataFrame(exclusions).to_csv(out / "excluded_trials.csv", index=False)
    target_columns = ["session", "n_neural_trials", "n_qc_excluded", "primary_known_distance", "barrier_known_distance",
                      "distance_targets_censored", "next_switch_targets_censored", "history_labels_changed", "previous_reward_censored"]
    pd.DataFrame(target_summaries, columns=target_columns).to_csv(out / "target_censoring_summary.csv", index=False)
    characteristics = []
    for spec in session_specs(root):
        path = out / "localization" / spec.key / "retained_trials.csv"
        if not path.exists():
            continue
        candidates = pd.read_csv(path)
        failed_file = out / "localization" / spec.key / "alignment_failures.csv"
        failed_rows = pd.read_csv(failed_file).trial_row.unique() if failed_file.exists() else []
        candidates["qc_excluded"] = candidates.array_trial_row.isin(failed_rows)
        for (role, reward), cell in candidates.groupby(["player", "reward"]):
            characteristics.append({"session": spec.key, "role": "actor" if role else "observer", "rewarded": int(reward),
                                    "n_candidate": len(cell), "n_excluded": int(cell.qc_excluded.sum()),
                                    "exclusion_fraction": float(cell.qc_excluded.mean()),
                                    "excluded_trial_numbers": ";".join(str(v) for v in cell.loc[cell.qc_excluded, "trial_num"]),
                                    "candidate_token_mean": float(cell.captured_tokens.mean()),
                                    "candidate_duration_mean": float(cell.trial_duration.mean())})
    pd.DataFrame(characteristics).to_csv(out / "exclusion_characteristics.csv", index=False)
    # Keep a stable session/date order, without averaging different populations.
    order = {s.key: j for j, s in enumerate(session_specs(root))}
    combined = combined.sort_values("session", key=lambda s: s.map(order), kind="stable")
    combined.to_csv(out / "session_results.csv", index=False)
    plot_pilot(combined, out)
    plot_qc(diagnostics, localization, out)
    plot_target_policy(combined, sensitivity, out)
    write_reports(root, out, diagnostics, localization, combined, sensitivity, pd.DataFrame(statuses))
    if before != protected_hashes(root):
        raise ValueError("A completed notebook or prior result was modified")
    dump(out / "provenance.json", {
        "prior_artifacts_unchanged": True, "n_protected_files": len(before),
        "code_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "src/project_neuro").glob("*.py")},
        "policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
        "packages": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "h5py", "matplotlib")},
        "note": "Data and existing models remain separate per session; source/input SHA256 are in audit directories and prior protected provenance."})
    result = {"status": "complete", "n_distinct_recording_sessions": int(combined.session.nunique()),
              "n_animals": int(combined.subject.nunique()), "n_recovered_sessions": len(new_estimates),
              "n_excluded_neural_trials": len(exclusions), "prior_artifacts_unchanged": True,
              "population_level_inference": False}
    dump(out / "run_status.json", result)
    return result


def markdown_table(frame, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for _, row in frame.iterrows():
        fmt = lambda v: "—" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(fmt(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def write_reports(root, out, diagnostics, localization, estimates, sensitivity, status):
    constraints = pd.read_csv(out / "diagnostics/boundary_constraints.csv")
    pairs = pd.read_csv(out / "diagnostics/column_checks.csv")
    neighbors = pd.read_csv(out / "diagnostics/neighbor_checks.csv")
    lines = ["# Exact alignment failures and trial-level QC", "",
             "## Six diagnosed failures", "",
             "Trial rows are zero-based original NWB array identities; trial_num is the one-based author behavioral identity. Columns are array columns, separately mapped to spike rows in the audit tables. No timestamp, count or accepted timing interval is altered.", "",
             markdown_table(diagnostics, ["session", "trial_row", "trial_num", "conflicting_pairs", "individual_infeasible_columns", "lower_limiting_columns", "upper_limiting_columns"]), ""]
    for row in diagnostics.itertuples():
        c = constraints[(constraints.session == row.session) & (constraints.trial_row == row.trial_row)]
        lower = c[(c.constraint == "lower_exclusive") & c.is_active]
        upper = c[(c.constraint == "upper_inclusive") & c.is_active]
        lo = lower[lower.bound_seconds == lower.bound_seconds.max()]
        hi = upper[upper.bound_seconds == upper.bound_seconds.min()]
        bounds = "; ".join(f"column {int(r.array_column)} / spike row {int(r.spike_row)}, {r.constraint}, boundary {int(r.boundary_index)}" for r in pd.concat([lo, hi]).itertuples())
        removable = pairs[(pairs.session == row.session) & (pairs.trial_row == row.trial_row) & pairs.remaining_columns_pass_when_removed].array_column.tolist()
        lines += [f"### {row.session}, feedback row {row.trial_row}", "",
                  f"Active constraints: {bounds}. Removing any single column in {removable} lets the remaining columns pass for this event; this is a diagnostic, not a unit-exclusion rule. Paired conflicts do not uniquely identify which member's original bin assignment is wrong.",
                  f"Binary64 local intersection width: {row.binary64_intersection_width_seconds:.6g} s; exact-rational width using stored binary64 spikes and exact 100-ms duration: {row.rational_intersection_width_seconds:.6g} s. Maximum rounding error in the diagnostic boundary subtraction: {row.maximum_binary64_bound_roundoff_seconds:.6g} s. Rational diagnostics never substitute a new event or rescue the failed observation.", ""]
    lines += ["## Cause, neighboring observations, and original author code", "",
              "The six conflicts occur at initial/interior bin boundaries, not the closed final histogram edge. All six original choice-aligned observations pass. Every fully observed neighboring trial within two original rows passes both alignments; three neighboring rows instead fail the pre-existing missing-data criterion and are not newly recovered. neighbor_checks.csv lists each case, including missing observations. All other candidate trials/columns are independently checked in localization, not assumed valid from a few examples.",
              "The listed limiting boundaries also fall outside the 0–600 ms TDR response window (boundary indices 30–36). The policy nevertheless drops each entire failed trial from both full epochs and every method; no response-window-only exception is selected to retain preferred TDR samples.",
              "Two local intersections are positive under rational arithmetic but collapse to zero in binary64; floating-point cancellation is sufficient to explain that diagnostic discrepancy. Four remain nonpositive with exact arithmetic on the stored timestamps, so intermediate subtraction alone does not account for their inconsistency. Rounding/quantization before NWB export, relative-versus-absolute arithmetic order, or differing historical boundary assignments remain possible. A unique upstream cause is not established.",
              "The checksum-pinned author file data/reference/chen_2026/pyTdr/tdrLoadSessionData.py:get_rates_per_unit uses np.arange(window[0],window[1]+bin_size,bin_size), subtracts event_time from spikes, and calls np.histogram. Choice event time uses the recorded subject's reaction time, while feedback uses relative_phase_times[2]+t_start. These are relevant to boundary-sensitive floating arithmetic. The inspected pinned repository tree contains no NWB exporter, and does not establish which operation/version generated these six stored counts. The public source explains a plausible mechanism, not a confirmed converter bug. No new event times were inferred for analysis.", "",
              "## Localization and exclusion policy", "",
              markdown_table(localization, ["session", "n_candidate_trials", "n_failed_trials", "n_retained_trials", "fraction_failed", "eligible_for_trial_qc"]), "",
              "QC_POLICY.md was specified after count diagnostics and before recovered-session fitting. The fixed 90% coverage columns are selected on the original arrays; all exact failed rows are excluded from both epochs, every column, every neural method and held-out neural evaluation. Coverage is not recomputed to choose a preferred population. Recovery requires <=1% failed candidate rows and independently passing remaining starts and original behavioral-clock correspondence. This is a localization gate, not a relaxed timing tolerance. Source role/outcome/history or TDR values are never exclusion criteria.",
              "Full original rows, NWB IDs, trial numbers, role, reward, choices, tokens and duration for the exclusions are in excluded_trials.csv. Each recovered audit verifies every retained event/column afresh and confirms that every proposed excluded row actually fails the unchanged verifier. The earlier original Lalo 95% subset remains blocked and unused.", "",
              markdown_table(pd.read_csv(out / "exclusion_characteristics.csv"), ["session", "role", "rewarded", "n_candidate", "n_excluded", "exclusion_fraction", "excluded_trial_numbers"]), "",
              "These are data-quality exclusions, not a random missingness mechanism. Boundary conflicts may depend on spike timing/rate, and three exclusions per affected session cannot establish absence of selection bias. All conclusions are conditional on the retained cohort; no excluded-trial characteristic is used to optimize selection.", "",
              "## Behavior and censoring", "",
              "A neural count discrepancy does not itself erase a separately verified behavioral choice. Primary histories and switch targets are rebuilt on the full original behavioral sequence including QC-neural-excluded rows; they are not rebuilt on compressed retained neural trials. Outcomes on removed neural rows remain known behavior. Such rows never supply neural responses, PCA observations, dPCA means, regression samples or held-out neural scores.",
              "Blocked CV uses original row identities, five chronological folds and a five-original-row purge. Phase-specific targets are reconstructed using only that partition's full behavioral observations; every future dependency crossing a held-out or purge boundary is censored. A separate conservative sensitivity additionally treats QC-excluded original rows as unavailable behavioral barriers, censoring future distances, next-switch labels, histories and previous-outcome covariates. The same neural rows/columns are used. Exact label changes are in each switch_dependency_qc.csv and target_censoring_summary.csv.", "",
              "The inherited episode bootstrap excludes unknown future endpoints from its sampling pool. All primary recovered trials have known endpoints, so their paired primary/adjusted contrast intervals use the full retained cohorts. Barrier sensitivity creates unknown endpoints: its bootstrap refits therefore use a smaller episode-eligible subset than its full-cohort point fits. Those subset percentiles and fractions remain archived under episode_eligible_* fields; full-cohort confidence intervals for the barrier sensitivity are explicitly unestimated. The same restriction applies to readout intervals if any scored OOF observations are excluded by bootstrap eligibility. No point fit, prediction, count or row identity is changed to conceal this limitation.", "",
              markdown_table(pd.read_csv(out / "target_censoring_summary.csv"), ["session", "n_neural_trials", "n_qc_excluded", "distance_targets_censored", "next_switch_targets_censored", "history_labels_changed", "previous_reward_censored"]), "",
              "## Analysis statuses", "", markdown_table(status, ["session", "method", "status", "reason"]), "",
              "No spike count, neuron identity, bin width, timestamp tolerance, indicator sign, TDR equation, QR convention, regularization criterion or CV cell-count minimum is modified. This validates a reduced observed subset; it does not repair or validate the excluded count sequences.", "",
              "[Pinned author loader](https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/blob/34ed82a7f34137da3d8e97347140a4f9ef4353d7/pyTdr/tdrLoadSessionData.py). See the existing source manifest for checksum and license."]
    (out / "QC_REPORT.md").write_text("\n".join(lines) + "\n")
    primary = estimates[estimates.variant == "primary"]
    main = primary[primary.population == "coverage90"]
    adjusted = estimates[(estimates.variant == "tokens_duration_adjusted") & (estimates.population == "coverage90")]
    summary = ["# QC-conditioned multi-session replication", "",
               f"There are **{estimates.session.nunique()} distinct recording sessions from {estimates.subject.nunique()} monkeys** in this comparison. Repeated sessions from the same animal are not independent animal-level observations; stable neurons across dates have not been longitudinally identified. No across-session neural concatenation or population-level significance test is used.", "",
               "## Results", "",
               markdown_table(estimates, ["session", "population", "variant", "n_columns", "n_base_trials", "n_neural_qc_excluded", "actor_outcome__observer_outcome", ACTOR_SE, OBSERVER_SE, "delta_degrees", "delta_ci_low", "delta_ci_high", "fraction_gt_zero", "n_valid"]), "",
               markdown_table(primary, ["session", "population", "n_heldout_trials", "n_cv_axis_folds", "n_cv_prediction_folds", "se_auc", "behavior_auc", "combined_auc", "incremental_auc", "incremental_auc_ci_low", "incremental_auc_ci_high"]), "",
               "All Δθ intervals use the same episode draw for the observer–SE and actor–SE angles. The 200-draw distributions are conditional on each session and selected neural population. Fraction above zero is a bootstrap fraction, not a population p-value or probability of a scientific hypothesis. All prior notebook-05 estimates are imported unchanged, with analysis_origin identifying their provenance.", "",
               "## Scientific interpretation", "",
               f"The primary coverage90 point contrast is positive in {int((main.delta_degrees > 0).sum())}/{len(main)} sessions. Its conditional interval is wholly positive in {int((main.delta_ci_low > 0).sum())}/{len(main)}; after tokens/duration adjustment, {int((adjusted.delta_ci_low > 0).sum())}/{len(adjusted)} remain wholly positive. These counts describe the pilots and do not establish an animal-population effect.", ""]
    for row in main.itertuples():
        summary.append(f"- {row.session}: Δθ={row.delta_degrees:.2f}° [{row.delta_ci_low:.2f}, {row.delta_ci_high:.2f}]; held-out SE AUC={row.se_auc:.3f} [{row.se_auc_ci_low:.3f}, {row.se_auc_ci_high:.3f}], incremental AUC={row.incremental_auc:+.4f} [{row.incremental_auc_ci_low:+.4f}, {row.incremental_auc_ci_high:+.4f}].")
    recovered_main = main[main.analysis_origin == "new_trial_QC_analysis"]
    if len(recovered_main):
        reversed_sessions = recovered_main[recovered_main.delta_degrees < 0].session.tolist()
        summary += ["", f"Recovered sessions with a negative primary contrast: {', '.join(reversed_sessions) if reversed_sessions else 'none'}. "
                    "A reversed point estimate weakens a universal geometry claim, even when its conditional interval spans zero. "
                    "Different neuron populations and trial cohorts across dates also prevent attributing that variation uniquely to a change in the animal's neural computation."]
    summary += ["", "Positive geometry is a descriptive association in the chosen normalization. It does not demonstrate a uniquely identified accumulator or causal representation. Covariate adjustment, raw-count scaling, balancing, choice and drift sensitivities are all retained, including disagreements with the paper. Reward-related sensory input, movement and trial termination remain confounded; adjusting downstream tokens/duration does not isolate a causal reward signal. Small populations and weak or negative held-out prediction remain material limitations. Monotonic supervised projections do not establish a line attractor.", "",
                "## Neural-exclusion versus behavioral-barrier sensitivity", ""]
    if len(sensitivity):
        summary += [markdown_table(sensitivity, ["session", "population", "variant", "n_base_trials", "n_bootstrap_eligible_trials", "delta_degrees", "n_heldout_trials", "se_auc", "incremental_auc"]), ""]
    summary += ["The primary analysis uses known behavior across neural-only gaps. The barrier sensitivity deliberately censors more information. Compare the saved cohort sizes, cell counts, CV success and confidence intervals rather than choosing whichever policy yields preferred geometry.", "",
                "Full-cohort confidence intervals for the barrier sensitivity are not estimated: the inherited resampler drops unknown-endpoint observations and thus changes its fitting cohort. Its resulting episode-eligible subset percentiles are saved separately as descriptive diagnostics, not CIs for the reported full-cohort point estimator. Primary and token/duration-adjusted intervals under the verified-behavior policy retain their full original eligible cohorts. Corresponding prediction interval restrictions and eligible/excluded counts are explicit in interval_scope.json and saved tables.", "",
                "## Retrospective and time-available predictors", "",
                "TDR uses verified 600-ms feedback spike counts and training-only neural normalization. Held-out prediction follows the previously validated fixed-C logistic SE, behavior and combined models. Behavioral features include the recorded animal's current choice, role, current captured-token count, total trial duration, block position, trial order and previous reward. Total-duration/token covariates are retrospective complete-trial fields whose availability by exactly 600 ms after feedback is not independently certified. Therefore these comparisons quantify retrospective association, not an online forecast constrained to that measurement time. Current choices, role and previous observed outcome precede the relevant future switch; no next choice, future-distance target or switch endpoint is a predictor. Missing behavioral covariates are imputed with training-only means plus missingness indicators and training-only scaling. Neural missing activity is never imputed.", "",
                "Prediction uncertainty is conditional on the observed cross-fitted models; bootstrap draws reuse paired trial clusters across readout models. Neither trial-level CIs nor repeated sessions from the same monkey supply independent animal-population evidence. Neural response timing, behavioral history and model fitting remain distinct validation steps.", "",
                "## Reproduce and provenance", "",
                "Execute notebooks/06_alignment_qc_and_replication.ipynb with scripts/16_execute_alignment_notebook.py, or run scripts/15_alignment_qc_and_replication.py. All inputs are local and checksum-pinned; no additional downloads, Bayesian model or new dimensionality-reduction method are used. Reusable code is alignment_diagnostics.py, trial_qc.py and alignment_replication.py, using the existing session/PCA/dPCA/TDR implementations. See QC_REPORT.md, QC_POLICY.md, session_results.csv, analysis_status.csv and the comparison figures. All completed notebooks 02–05 and results remain hash-protected. No commit or push is performed."]
    (out / "REPORT.md").write_text("\n".join(summary) + "\n")
    short = ["# Scientific summary", "",
             f"{estimates.session.nunique()} recording sessions, {estimates.subject.nunique()} animals; six failed neural trials excluded solely by exact QC. Earlier results are unchanged.", "",
             markdown_table(main, ["session", "n_columns", "n_base_trials", "delta_degrees", "delta_ci_low", "delta_ci_high", "se_auc", "incremental_auc"]), "",
             f"Primary point contrasts are positive in {int((main.delta_degrees > 0).sum())}/{len(main)} sessions; "
             f"{int((main.delta_ci_low > 0).sum())}/{len(main)} primary conditional intervals and "
             f"{int((adjusted.delta_ci_low > 0).sum())}/{len(adjusted)} token/duration-adjusted intervals are wholly positive. "
             "These are descriptive counts of pilot fits, not population-level significance. New-session held-out predictions and all negative/incremental results remain in the table.", "",
             "Recovery validates the remaining simultaneous observations, not the six discrepant counts or their exact upstream cause. Conditional angular contrasts, covariate dependence, neuron-selection sensitivity and held-out readouts are reported separately. No population-level replication, unique neural accumulator, causal encoding or line attractor is established. See REPORT.md and QC_REPORT.md for exact definitions, excluded trial characteristics, conservative behavioral-barrier sensitivity and limitations."]
    (out / "SUMMARY.md").write_text("\n".join(short) + "\n")


def plot_qc(diagnostics, localization, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    labels = [f"{r.session}\nrow {r.trial_row}" for r in diagnostics.itertuples()]
    x = np.arange(len(diagnostics))
    axes[0].scatter(x - .08, diagnostics.binary64_intersection_width_seconds * 1e12, label="Binary64 constraints")
    axes[0].scatter(x + .08, diagnostics.rational_intersection_width_seconds * 1e12, label="Stored spikes, exact 100 ms")
    axes[0].axhline(0, color="0.6", lw=1)
    axes[0].set_xticks(x, labels, rotation=50, ha="right", fontsize=7)
    axes[0].set(ylabel="Diagnostic intersection width (ps)", title="No failed event is rescued by these calculations")
    axes[0].legend(fontsize=8)
    axes[1].bar(localization.session, localization.fraction_failed * 100)
    axes[1].axhline(1, color="0.5", ls="--", label="Prespecified localization gate")
    axes[1].set(ylabel="Failed candidate neural trials (%)", title="Union of failed rows removed from both epochs", ylim=(0, 1.2))
    axes[1].tick_params(axis="x", rotation=40, labelsize=8)
    axes[1].legend(fontsize=8)
    savefig(fig, out, "alignment_qc")


def plot_target_policy(primary, sensitivity, out):
    import matplotlib.pyplot as plt
    if not len(sensitivity):
        return
    a = primary[(primary.analysis_origin == "new_trial_QC_analysis") & (primary.variant == "primary")]
    b = sensitivity[sensitivity.variant == "primary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    labels = []
    for j, row in enumerate(a.itertuples()):
        other = b[(b.session == row.session) & (b.population == row.population)]
        labels.append(f"{row.session}\n{row.population}")
        if not len(other):
            continue
        for offset, r, color, label in [(-.08, row, "tab:blue", "Known behavior preserved"), (.08, other.iloc[0], "tab:orange", "Behavioral barriers")]:
            x = j + offset
            axes[0].plot([x, x], [r.delta_ci_low, r.delta_ci_high], color=color)
            axes[0].scatter(x, r.delta_degrees, color=color, label=label if j == 0 else None)
            axes[1].scatter(x, r.incremental_auc, color=color)
    for ax in axes:
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=8)
        ax.axhline(0, color="0.5", ls="--")
    axes[0].set(ylabel="Δθ and conditional interval (degrees)")
    axes[0].set_title("Whiskers for full-cohort primary bootstrap only\nBehavioral-barrier fits: point estimates")
    axes[1].set(ylabel="Incremental held-out AUC over behavior")
    axes[0].legend(fontsize=8)
    fig.suptitle("Identical retained neural observations; two explicit behavioral availability policies")
    savefig(fig, out, "target_policy_sensitivity")
