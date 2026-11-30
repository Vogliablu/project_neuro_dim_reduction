# QC-conditioned multi-session replication

There are **4 distinct recording sessions from 2 monkeys** in this comparison. Repeated sessions from the same animal are not independent animal-level observations; stable neurons across dates have not been longitudinally identified. No across-session neural concatenation or population-level significance test is used.

## Results

| session | population | variant | n_columns | n_base_trials | n_neural_qc_excluded | actor_outcome__observer_outcome | actor_outcome__switch_evidence | observer_outcome__switch_evidence | delta_degrees | delta_ci_low | delta_ci_high | fraction_gt_zero | n_valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lalo_20230223 | coverage90 | primary | 13 | 879 | 0 | 73.990 | 29.178 | 53.055 | 23.877 | 6.296 | 42.018 | 1.000 | 200 |
| Lalo_20230223 | coverage90 | tokens_duration_adjusted | 13 | 879 | 0 | 68.092 | 49.305 | 50.810 | 1.504 | -21.573 | 30.114 | 0.670 | 200 |
| Lalo_20230223 | coverage98_matched | primary | 7 | 879 | 0 | 75.976 | 31.554 | 50.383 | 18.830 | 0.925 | 37.905 | 0.980 | 200 |
| Lalo_20230223 | coverage98_matched | tokens_duration_adjusted | 7 | 879 | 0 | 70.331 | 53.427 | 48.599 | -4.828 | -29.689 | 30.970 | 0.480 | 200 |
| Lalo_20230228 | coverage90 | primary | 20 | 979 | 3 | 65.349 | 64.073 | 41.937 | -22.137 | -39.486 | 8.333 | 0.105 | 200 |
| Lalo_20230228 | coverage90 | tokens_duration_adjusted | 20 | 979 | 3 | 75.037 | 83.808 | 47.659 | -36.149 | -48.605 | 8.465 | 0.075 | 200 |
| Lalo_20230228 | coverage98_matched | primary | 15 | 979 | 3 | 65.419 | 65.106 | 41.466 | -23.639 | -42.554 | 4.789 | 0.085 | 200 |
| Lalo_20230228 | coverage98_matched | tokens_duration_adjusted | 15 | 979 | 3 | 74.532 | 87.968 | 44.166 | -43.802 | -54.306 | 0.799 | 0.035 | 200 |
| Offenbach_20230109 | coverage90 | primary | 12 | 809 | 3 | 69.780 | 58.109 | 94.930 | 36.821 | -21.323 | 66.997 | 0.850 | 200 |
| Offenbach_20230109 | coverage90 | tokens_duration_adjusted | 12 | 809 | 3 | 66.753 | 74.078 | 81.199 | 7.121 | -24.687 | 45.495 | 0.670 | 200 |
| Offenbach_20221220 | coverage90 | primary | 11 | 814 | 0 | 97.191 | 25.509 | 79.343 | 53.834 | 24.168 | 72.842 | 1.000 | 200 |
| Offenbach_20221220 | coverage90 | tokens_duration_adjusted | 11 | 814 | 0 | 67.151 | 30.122 | 58.622 | 28.499 | 7.299 | 58.081 | 0.990 | 200 |
| Offenbach_20221220 | coverage98_matched | primary | 5 | 814 | 0 | 81.883 | 43.947 | 58.818 | 14.871 | -37.989 | 58.959 | 0.705 | 200 |
| Offenbach_20221220 | coverage98_matched | tokens_duration_adjusted | 5 | 814 | 0 | 64.049 | 57.804 | 99.141 | 41.337 | -32.444 | 87.039 | 0.855 | 200 |

| session | population | n_heldout_trials | n_cv_axis_folds | n_cv_prediction_folds | se_auc | behavior_auc | combined_auc | incremental_auc | incremental_auc_ci_low | incremental_auc_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| Lalo_20230223 | coverage90 | 285.000 | 5.000 | 5.000 | 0.537 | 0.717 | 0.716 | -0.001 | -0.020 | 0.017 |
| Lalo_20230223 | coverage98_matched | 285.000 | 5.000 | 5.000 | 0.559 | 0.717 | 0.718 | 0.001 | -0.016 | 0.018 |
| Lalo_20230228 | coverage90 | 324.000 | 5.000 | 5.000 | 0.530 | 0.648 | 0.640 | -0.008 | -0.041 | 0.024 |
| Lalo_20230228 | coverage98_matched | 324.000 | 5.000 | 5.000 | 0.541 | 0.648 | 0.654 | 0.006 | -0.024 | 0.038 |
| Offenbach_20230109 | coverage90 | 291.000 | 5.000 | 5.000 | 0.506 | 0.688 | 0.688 | 0.000 | -0.024 | 0.027 |
| Offenbach_20221220 | coverage90 | 280.000 | 5.000 | 5.000 | 0.463 | 0.639 | 0.635 | -0.004 | -0.022 | 0.014 |
| Offenbach_20221220 | coverage98_matched | 280.000 | 5.000 | 5.000 | 0.459 | 0.639 | 0.629 | -0.010 | -0.025 | 0.008 |

All Δθ intervals use the same episode draw for the observer–SE and actor–SE angles. The 200-draw distributions are conditional on each session and selected neural population. Fraction above zero is a bootstrap fraction, not a population p-value or probability of a scientific hypothesis. All prior notebook-05 estimates are imported unchanged, with analysis_origin identifying their provenance.

## Scientific interpretation

The primary coverage90 point contrast is positive in 3/4 sessions. Its conditional interval is wholly positive in 2/4; after tokens/duration adjustment, 1/4 remain wholly positive. These counts describe the pilots and do not establish an animal-population effect.

- Lalo_20230223: Δθ=23.88° [6.30, 42.02]; held-out SE AUC=0.537 [0.467, 0.601], incremental AUC=-0.0009 [-0.0200, +0.0169].
- Lalo_20230228: Δθ=-22.14° [-39.49, 8.33]; held-out SE AUC=0.530 [0.468, 0.594], incremental AUC=-0.0082 [-0.0410, +0.0237].
- Offenbach_20230109: Δθ=36.82° [-21.32, 67.00]; held-out SE AUC=0.506 [0.424, 0.586], incremental AUC=+0.0001 [-0.0242, +0.0273].
- Offenbach_20221220: Δθ=53.83° [24.17, 72.84]; held-out SE AUC=0.463 [0.394, 0.529], incremental AUC=-0.0041 [-0.0224, +0.0143].

Recovered sessions with a negative primary contrast: Lalo_20230228. A reversed point estimate weakens a universal geometry claim, even when its conditional interval spans zero. Different neuron populations and trial cohorts across dates also prevent attributing that variation uniquely to a change in the animal's neural computation.

Positive geometry is a descriptive association in the chosen normalization. It does not demonstrate a uniquely identified accumulator or causal representation. Covariate adjustment, raw-count scaling, balancing, choice and drift sensitivities are all retained, including disagreements with the paper. Reward-related sensory input, movement and trial termination remain confounded; adjusting downstream tokens/duration does not isolate a causal reward signal. Small populations and weak or negative held-out prediction remain material limitations. Monotonic supervised projections do not establish a line attractor.

## Neural-exclusion versus behavioral-barrier sensitivity

| session | population | variant | n_base_trials | n_bootstrap_eligible_trials | delta_degrees | n_heldout_trials | se_auc | incremental_auc |
|---|---|---|---|---|---|---|---|---|
| Lalo_20230228 | coverage90 | primary | 979 | 930 | -20.528 | 323.000 | 0.532 | -0.008 |
| Lalo_20230228 | coverage90 | tokens_duration_adjusted | 979 | 930 | -35.016 | — | — | — |
| Lalo_20230228 | coverage98_matched | primary | 979 | 930 | -21.482 | 323.000 | 0.543 | 0.005 |
| Lalo_20230228 | coverage98_matched | tokens_duration_adjusted | 979 | 930 | -41.996 | — | — | — |
| Offenbach_20230109 | coverage90 | primary | 809 | 793 | 40.374 | 289.000 | 0.499 | -0.000 |
| Offenbach_20230109 | coverage90 | tokens_duration_adjusted | 809 | 793 | 7.986 | — | — | — |

The primary analysis uses known behavior across neural-only gaps. The barrier sensitivity deliberately censors more information. Compare the saved cohort sizes, cell counts, CV success and confidence intervals rather than choosing whichever policy yields preferred geometry.

Full-cohort confidence intervals for the barrier sensitivity are not estimated: the inherited resampler drops unknown-endpoint observations and thus changes its fitting cohort. Its resulting episode-eligible subset percentiles are saved separately as descriptive diagnostics, not CIs for the reported full-cohort point estimator. Primary and token/duration-adjusted intervals under the verified-behavior policy retain their full original eligible cohorts. Corresponding prediction interval restrictions and eligible/excluded counts are explicit in interval_scope.json and saved tables.

## Retrospective and time-available predictors

TDR uses verified 600-ms feedback spike counts and training-only neural normalization. Held-out prediction follows the previously validated fixed-C logistic SE, behavior and combined models. Behavioral features include the recorded animal's current choice, role, current captured-token count, total trial duration, block position, trial order and previous reward. Total-duration/token covariates are retrospective complete-trial fields whose availability by exactly 600 ms after feedback is not independently certified. Therefore these comparisons quantify retrospective association, not an online forecast constrained to that measurement time. Current choices, role and previous observed outcome precede the relevant future switch; no next choice, future-distance target or switch endpoint is a predictor. Missing behavioral covariates are imputed with training-only means plus missingness indicators and training-only scaling. Neural missing activity is never imputed.

Prediction uncertainty is conditional on the observed cross-fitted models; bootstrap draws reuse paired trial clusters across readout models. Neither trial-level CIs nor repeated sessions from the same monkey supply independent animal-population evidence. Neural response timing, behavioral history and model fitting remain distinct validation steps.

## Reproduce and provenance

Execute notebooks/06_alignment_qc_and_replication.ipynb with scripts/16_execute_alignment_notebook.py, or run scripts/15_alignment_qc_and_replication.py. All inputs are local and checksum-pinned; no additional downloads, Bayesian model or new dimensionality-reduction method are used. Reusable code is alignment_diagnostics.py, trial_qc.py and alignment_replication.py, using the existing session/PCA/dPCA/TDR implementations. See QC_REPORT.md, QC_POLICY.md, session_results.csv, analysis_status.csv and the comparison figures. All completed notebooks 02–05 and results remain hash-protected. No commit or push is performed.
