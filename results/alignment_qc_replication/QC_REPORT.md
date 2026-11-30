# Exact alignment failures and trial-level QC

## Six diagnosed failures

Trial rows are zero-based original NWB array identities; trial_num is the one-based author behavioral identity. Columns are array columns, separately mapped to spike rows in the audit tables. No timestamp, count or accepted timing interval is altered.

| session | trial_row | trial_num | conflicting_pairs | individual_infeasible_columns | lower_limiting_columns | upper_limiting_columns |
|---|---|---|---|---|---|---|
| Lalo_20230228 | 175 | 176 | 8:10 |  | 10 | 8 |
| Lalo_20230228 | 306 | 307 | 3:37 |  | 37 | 3 |
| Lalo_20230228 | 846 | 847 | 32:38 |  | 32 | 38 |
| Offenbach_20230109 | 243 | 244 |  | 42 | 42 | 42 |
| Offenbach_20230109 | 358 | 359 | 1:16 |  | 1 | 16 |
| Offenbach_20230109 | 415 | 416 | 14:16 |  | 14 | 16 |

### Lalo_20230228, feedback row 175

Active constraints: column 10 / spike row 16, lower_exclusive, boundary 40; column 8 / spike row 14, upper_inclusive, boundary 17. Removing any single column in [8, 10] lets the remaining columns pass for this event; this is a diagnostic, not a unit-exclusion rule. Paired conflicts do not uniquely identify which member's original bin assignment is wrong.
Binary64 local intersection width: 0 s; exact-rational width using stored binary64 spikes and exact 100-ms duration: -1.81899e-13 s. Maximum rounding error in the diagnostic boundary subtraction: 1.81899e-13 s. Rational diagnostics never substitute a new event or rescue the failed observation.

### Lalo_20230228, feedback row 306

Active constraints: column 37 / spike row 56, lower_exclusive, boundary 14; column 3 / spike row 7, upper_inclusive, boundary 0. Removing any single column in [3, 37] lets the remaining columns pass for this event; this is a diagnostic, not a unit-exclusion rule. Paired conflicts do not uniquely identify which member's original bin assignment is wrong.
Binary64 local intersection width: 0 s; exact-rational width using stored binary64 spikes and exact 100-ms duration: -9.09495e-14 s. Maximum rounding error in the diagnostic boundary subtraction: 1.81899e-13 s. Rational diagnostics never substitute a new event or rescue the failed observation.

### Lalo_20230228, feedback row 846

Active constraints: column 32 / spike row 45, lower_exclusive, boundary 21; column 38 / spike row 57, upper_inclusive, boundary 47. Removing any single column in [32, 38] lets the remaining columns pass for this event; this is a diagnostic, not a unit-exclusion rule. Paired conflicts do not uniquely identify which member's original bin assignment is wrong.
Binary64 local intersection width: 0 s; exact-rational width using stored binary64 spikes and exact 100-ms duration: 3.63798e-13 s. Maximum rounding error in the diagnostic boundary subtraction: 7.27596e-13 s. Rational diagnostics never substitute a new event or rescue the failed observation.

### Offenbach_20230109, feedback row 243

Active constraints: column 42 / spike row 55, lower_exclusive, boundary 37; column 42 / spike row 55, upper_inclusive, boundary 43. Removing any single column in [42] lets the remaining columns pass for this event; this is a diagnostic, not a unit-exclusion rule. Paired conflicts do not uniquely identify which member's original bin assignment is wrong.
Binary64 local intersection width: -4.54747e-13 s; exact-rational width using stored binary64 spikes and exact 100-ms duration: -9.09495e-14 s. Maximum rounding error in the diagnostic boundary subtraction: 1.81899e-13 s. Rational diagnostics never substitute a new event or rescue the failed observation.

### Offenbach_20230109, feedback row 358

Active constraints: column 1 / spike row 1, lower_exclusive, boundary 52; column 16 / spike row 25, upper_inclusive, boundary 4. Removing any single column in [1, 16] lets the remaining columns pass for this event; this is a diagnostic, not a unit-exclusion rule. Paired conflicts do not uniquely identify which member's original bin assignment is wrong.
Binary64 local intersection width: 0 s; exact-rational width using stored binary64 spikes and exact 100-ms duration: 2.72848e-13 s. Maximum rounding error in the diagnostic boundary subtraction: 1.81899e-13 s. Rational diagnostics never substitute a new event or rescue the failed observation.

### Offenbach_20230109, feedback row 415

Active constraints: column 14 / spike row 21, lower_exclusive, boundary 17; column 16 / spike row 25, upper_inclusive, boundary 18. Removing any single column in [14, 16] lets the remaining columns pass for this event; this is a diagnostic, not a unit-exclusion rule. Paired conflicts do not uniquely identify which member's original bin assignment is wrong.
Binary64 local intersection width: -9.09495e-13 s; exact-rational width using stored binary64 spikes and exact 100-ms duration: -5.45697e-13 s. Maximum rounding error in the diagnostic boundary subtraction: 3.63798e-13 s. Rational diagnostics never substitute a new event or rescue the failed observation.

## Cause, neighboring observations, and original author code

The six conflicts occur at initial/interior bin boundaries, not the closed final histogram edge. All six original choice-aligned observations pass. Every fully observed neighboring trial within two original rows passes both alignments; three neighboring rows instead fail the pre-existing missing-data criterion and are not newly recovered. neighbor_checks.csv lists each case, including missing observations. All other candidate trials/columns are independently checked in localization, not assumed valid from a few examples.
The listed limiting boundaries also fall outside the 0–600 ms TDR response window (boundary indices 30–36). The policy nevertheless drops each entire failed trial from both full epochs and every method; no response-window-only exception is selected to retain preferred TDR samples.
Two local intersections are positive under rational arithmetic but collapse to zero in binary64; floating-point cancellation is sufficient to explain that diagnostic discrepancy. Four remain nonpositive with exact arithmetic on the stored timestamps, so intermediate subtraction alone does not account for their inconsistency. Rounding/quantization before NWB export, relative-versus-absolute arithmetic order, or differing historical boundary assignments remain possible. A unique upstream cause is not established.
The checksum-pinned author file data/reference/chen_2026/pyTdr/tdrLoadSessionData.py:get_rates_per_unit uses np.arange(window[0],window[1]+bin_size,bin_size), subtracts event_time from spikes, and calls np.histogram. Choice event time uses the recorded subject's reaction time, while feedback uses relative_phase_times[2]+t_start. These are relevant to boundary-sensitive floating arithmetic. The inspected pinned repository tree contains no NWB exporter, and does not establish which operation/version generated these six stored counts. The public source explains a plausible mechanism, not a confirmed converter bug. No new event times were inferred for analysis.

## Localization and exclusion policy

| session | n_candidate_trials | n_failed_trials | n_retained_trials | fraction_failed | eligible_for_trial_qc |
|---|---|---|---|---|---|
| Lalo_20230223 | 879 | 0 | 879 | 0.000 | True |
| Lalo_20230228 | 982 | 3 | 979 | 0.003 | True |
| Offenbach_20230109 | 812 | 3 | 809 | 0.004 | True |
| Offenbach_20221220 | 814 | 0 | 814 | 0.000 | True |

QC_POLICY.md was specified after count diagnostics and before recovered-session fitting. The fixed 90% coverage columns are selected on the original arrays; all exact failed rows are excluded from both epochs, every column, every neural method and held-out neural evaluation. Coverage is not recomputed to choose a preferred population. Recovery requires <=1% failed candidate rows and independently passing remaining starts and original behavioral-clock correspondence. This is a localization gate, not a relaxed timing tolerance. Source role/outcome/history or TDR values are never exclusion criteria.
Full original rows, NWB IDs, trial numbers, role, reward, choices, tokens and duration for the exclusions are in excluded_trials.csv. Each recovered audit verifies every retained event/column afresh and confirms that every proposed excluded row actually fails the unchanged verifier. The earlier original Lalo 95% subset remains blocked and unused.

| session | role | rewarded | n_candidate | n_excluded | exclusion_fraction | excluded_trial_numbers |
|---|---|---|---|---|---|---|
| Lalo_20230223 | observer | 0 | 129 | 0 | 0.000 | — |
| Lalo_20230223 | observer | 1 | 296 | 0 | 0.000 | — |
| Lalo_20230223 | actor | 0 | 157 | 0 | 0.000 | — |
| Lalo_20230223 | actor | 1 | 297 | 0 | 0.000 | — |
| Lalo_20230228 | observer | 0 | 174 | 0 | 0.000 | — |
| Lalo_20230228 | observer | 1 | 323 | 1 | 0.003 | 307 |
| Lalo_20230228 | actor | 0 | 152 | 1 | 0.007 | 176 |
| Lalo_20230228 | actor | 1 | 333 | 1 | 0.003 | 847 |
| Offenbach_20230109 | observer | 0 | 128 | 0 | 0.000 | — |
| Offenbach_20230109 | observer | 1 | 264 | 1 | 0.004 | 359 |
| Offenbach_20230109 | actor | 0 | 166 | 0 | 0.000 | — |
| Offenbach_20230109 | actor | 1 | 254 | 2 | 0.008 | 244;416 |
| Offenbach_20221220 | observer | 0 | 129 | 0 | 0.000 | — |
| Offenbach_20221220 | observer | 1 | 282 | 0 | 0.000 | — |
| Offenbach_20221220 | actor | 0 | 153 | 0 | 0.000 | — |
| Offenbach_20221220 | actor | 1 | 250 | 0 | 0.000 | — |

These are data-quality exclusions, not a random missingness mechanism. Boundary conflicts may depend on spike timing/rate, and three exclusions per affected session cannot establish absence of selection bias. All conclusions are conditional on the retained cohort; no excluded-trial characteristic is used to optimize selection.

## Behavior and censoring

A neural count discrepancy does not itself erase a separately verified behavioral choice. Primary histories and switch targets are rebuilt on the full original behavioral sequence including QC-neural-excluded rows; they are not rebuilt on compressed retained neural trials. Outcomes on removed neural rows remain known behavior. Such rows never supply neural responses, PCA observations, dPCA means, regression samples or held-out neural scores.
Blocked CV uses original row identities, five chronological folds and a five-original-row purge. Phase-specific targets are reconstructed using only that partition's full behavioral observations; every future dependency crossing a held-out or purge boundary is censored. A separate conservative sensitivity additionally treats QC-excluded original rows as unavailable behavioral barriers, censoring future distances, next-switch labels, histories and previous-outcome covariates. The same neural rows/columns are used. Exact label changes are in each switch_dependency_qc.csv and target_censoring_summary.csv.

The inherited episode bootstrap excludes unknown future endpoints from its sampling pool. All primary recovered trials have known endpoints, so their paired primary/adjusted contrast intervals use the full retained cohorts. Barrier sensitivity creates unknown endpoints: its bootstrap refits therefore use a smaller episode-eligible subset than its full-cohort point fits. Those subset percentiles and fractions remain archived under episode_eligible_* fields; full-cohort confidence intervals for the barrier sensitivity are explicitly unestimated. The same restriction applies to readout intervals if any scored OOF observations are excluded by bootstrap eligibility. No point fit, prediction, count or row identity is changed to conceal this limitation.

| session | n_neural_trials | n_qc_excluded | distance_targets_censored | next_switch_targets_censored | history_labels_changed | previous_reward_censored |
|---|---|---|---|---|---|---|
| Lalo_20230228 | 979 | 3 | 49 | 3 | 0 | 2 |
| Offenbach_20230109 | 809 | 3 | 16 | 3 | 0 | 2 |

## Analysis statuses

| session | method | status | reason |
|---|---|---|---|
| Lalo_20230223 | all | retained_existing | fresh QC passes; saved neural results untouched |
| Lalo_20230228 | QC | recovered_with_exclusions | 3 failed neural rows excluded; all 1958 retained events pass |
| Lalo_20230228 | pca | complete | per-population results/failures saved |
| Lalo_20230228 | dpca | complete | per-population results/failures saved |
| Lalo_20230228 | tdr | complete | all fold statuses retained |
| Lalo_20230228 | barrier_sensitivity | complete | known-distance targets censored at original QC rows and CV boundaries |
| Offenbach_20230109 | QC | recovered_with_exclusions | 3 failed neural rows excluded; all 1618 retained events pass |
| Offenbach_20230109 | pca | complete | per-population results/failures saved |
| Offenbach_20230109 | dpca | complete | per-population results/failures saved |
| Offenbach_20230109 | tdr | complete | all fold statuses retained |
| Offenbach_20230109 | barrier_sensitivity | complete | known-distance targets censored at original QC rows and CV boundaries |
| Offenbach_20221220 | all | retained_existing | fresh QC passes; saved neural results untouched |

No spike count, neuron identity, bin width, timestamp tolerance, indicator sign, TDR equation, QR convention, regularization criterion or CV cell-count minimum is modified. This validates a reduced observed subset; it does not repair or validate the excluded count sequences.

[Pinned author loader](https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/blob/34ed82a7f34137da3d8e97347140a4f9ef4353d7/pyTdr/tdrLoadSessionData.py). See the existing source manifest for checksum and license.
