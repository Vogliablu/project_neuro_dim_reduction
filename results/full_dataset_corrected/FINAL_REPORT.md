# Corrected neural population analyses

The corrected export matched the behavioral sources for all **47 recordings from two animals**. Good + MUA supported **20 PCA, 9 dPCA and 43 descriptive TDR fits**. The median observer–SE minus actor–SE angle was positive in each animal, with substantial differences across sessions and after behavioral adjustment. Held-out forecasts showed little evidence that adding switch-evidence activity improved prediction over behavior.

## Eligibility

| population | method | Lalo | Offenbach | Total |
|---|---|---|---|---|
| good | dpca | 2 | 5 | 7 |
| good | pca | 9 | 14 | 23 |
| good | tdr | 18 | 21 | 39 |
| good_mua | dpca | 3 | 6 | 9 |
| good_mua | pca | 9 | 11 | 20 |
| good_mua | tdr | 19 | 24 | 43 |

Each count is a recording satisfying that method and population's gates. Dates shared by both animals can contain the same behavior. All models use simultaneous, session-specific units. Session summaries are unweighted within-animal descriptions. No animal-population test was performed. [All 282 eligibility decisions, cell counts and exclusion reasons](session_eligibility.csv)

- **Input and windows.** Require unique subject/date/NWB/CSV matches, exact identifiers and behavioral labels, verified ragged arrays, known recording extent, valid activity and complete half-open physical support. The next HDF5 navigation must be known and occur after the window ends or at its end. Navigation [0, 0.5) s must end by navigation offset and feedback. Feedback [0, 0.6) s uses six source-spike intervals or one direct count. PCA intersects the two trial sets. dPCA and TDR use feedback trials. Chronology and behavioral targets retain the original rows through neural exclusions. Offenbach December 23 lacks coverage for every method. [Validation report](validation_report.md)
- **Shared fitting gates.** Require ≥12 trials in each current role × outcome cell and all four cells in five chronological outer partitions. Purge five original rows adjacent to each held-out block and check train/test recording intervals for overlap. Fit good-only and good + MUA independently, retaining the full quality-selected unit set. A zero-variance unit blocks any fit whose normalization needs it. Eligibility never depends on the direction of an effect.
- **PCA.** Require ≥2 units and nonconstant features for the full fit and all five training folds. Standardize each unit across all trial-bin observations in the fitting set. Use one basis for all four means and both epochs. Retain all eigenvalues. Participation ratio is (Σλ)²/Σλ². The 95% percentile intervals redraw contiguous ten-original-trial blocks 200 times, refitting the standardized covariance.
- **dPCA.** Require ≥3 units and all four role × outcome cells in all training and validation partitions. Use the canonical ridge reduced-rank solver, equal-weight cell means and the seven time, role, outcome and interaction marginalizations. Nested blocked CV tunes λ on three inner folds from 0, .001, .01, .1, 1 and 10. Normalization and templates are fitted on training trials only. A separate equal-count sensitivity subsamples all four cells within each outer train and test block. It requires ≥3 trials per cell after partitioning. The primary held-out template R² is 1 − summed test SSE / summed test baseline SS. Per-session variance shares have 100 ten-trial-block bootstrap draws with new normalization and cell means. Fold ranges describe score variability.
- **TDR.** Require ≥3 units, nonconstant full-fit counts, full-rank designs and identifiable coefficient columns. Within each role require >5 observations per outcome × acting-player choice cell. Require >10 per capped switch distance × choice cell. The outcome coefficient points from reward (0) toward omission (1). The switch-evidence target is −min(observed actor-referenced distance, 3), increasing toward a switch. It uses each recorded animal's next choice relative to the preceding acting player's choice. Unobserved endpoints are censored. Fit three separate OLS models on common z-scored direct counts, with acting-player left/right choice (−1/+1) and intercept. Use positive-diagonal QR of target and choice within each regression. Compare the three target directions directly. Δ = observer–SE angle − actor–SE angle. A positive Δ places the actor-outcome direction closer to SE. Five purged chronological fold fits reconstruct switch labels within training partitions. Descriptive eligibility uses the full fit. Fold failures are reported separately.
- **Within-session uncertainty.** TDR uses 200 draws of adjacent three-switch-episode clusters, preserving trial vectors. Both Δ angles use the same fit and draw. Unknown endpoints leave the bootstrap but remain eligible for full-fit outcome regressions. Conditional percentile intervals use the successful draws, with valid/attempted counts and failed fits published. 2 primary recordings had fewer than 150 successful draws, with a minimum of 41. Those intervals deserve particular caution. Seeds start at 2026.

## Session estimates by animal

Cells below are medians across eligible recordings of each animal. Δ is calculated within each recording before taking its median.

| Animal | PC1 (%) | Participation ratio | Template R² | Balanced R² | Actor–observer (°) | Actor–SE (°) | Observer–SE (°) | Δ (°) |
|---|---|---|---|---|---|---|---|---|
| Lalo | 6.545 | 39.961 | 0.111 | 0.101 | 71.090 | 38.862 | 51.663 | 11.534 |
| Offenbach | 14.468 | 14.988 | 0.078 | 0.056 | 80.210 | 32.394 | 68.507 | 35.878 |

For feedback dPCA, held-out template R² ranged from 0.016 to 0.306 across primary recordings. Equal-count validation was available for 9/9. The seven columns below give median fractions of centered condition-mean variance in percent. A session's fractions sum to 100%. Separately computed medians need not. Task-related separation is descriptive and does not establish causality. [PCA results](pca/session_results.csv) · [dPCA results](dpca/session_results.csv)

| subject | role | outcome | time | role × outcome | role × time | outcome × time | role × outcome × time |
|---|---|---|---|---|---|---|---|
| Lalo | 10.283 | 19.486 | 23.966 | 9.629 | 10.621 | 14.613 | 10.148 |
| Offenbach | 12.047 | 13.146 | 29.920 | 8.079 | 14.496 | 13.438 | 6.999 |

## TDR robustness

| Animal | Model | Sessions | Median Δ (°) | Δ > 0 | 95% interval above 0 | 95% interval below 0 |
|---|---|---|---|---|---|---|
| Lalo | primary | 19 | 11.534 | 16 | 8 | 0 |
| Lalo | tokens_duration_adjusted | 19 | 12.822 | 17 | 3 | 0 |
| Offenbach | primary | 24 | 35.878 | 24 | 18 | 0 |
| Offenbach | tokens_duration_adjusted | 24 | 25.270 | 23 | 11 | 0 |

The good-only and good + MUA primary Δ signs differed in 4/39 matched recordings. Across both animals, median absolute changes from adding touched tokens alone or duration alone were 8.1° and 7.4°, respectively. The joint adjustment is shown above. Tokens and duration can themselves depend on behavior and reward. Adjustment measures sensitivity and leaves movement, sensory and outcome-related confounding unresolved. Quality labels come from the source sorting metadata. Low trial counts or intermittent unit activity can affect which sessions pass each method. [All three pairwise angles and within-session intervals](multisession/session_angles.csv) · [Separate covariate sensitivities](multisession/individual_covariates.csv)

## Held-out next-choice prediction

Predictions were scored only on unrewarded trials where feedback +600 ms fell within a comparable NWB trial interval and before the next trial start. Each fit trained on earlier blocks only, with five original rows of separation. The switch axis, scaling and all three logistic readouts used training trials only. Future choices and distances entered supervised labels only. Behavior used current recorded and acting choices, recorded role and tokens touched during navigation. Final trial duration was excluded from forecasting. Test labels were censored at block boundaries. At least two training classes and ten training switches were required, together with the training TDR cell/rank criteria. The first block has no preceding training data.

| Animal | Sessions | Scored trials | SE AUC | Behavior AUC | Combined AUC | Incremental AUC | Δ Brier improvement |
|---|---|---|---|---|---|---|---|
| Lalo | 11 | 1223 | 0.505 | 0.568 | 0.547 | -0.016 | -0.007 |
| Offenbach | 14 | 1602 | 0.545 | 0.641 | 0.623 | -0.006 | -0.003 |

The AUC entries are within-animal medians of per-session estimates, each pooling that recording's available forward predictions. 13/25 evaluated primary recordings contributed only one test block. Uncertainty redraws ten-original-trial blocks of the scored predictions 200 times, conditional on fitted models. Differences use the same held-out trials for both models. Sample counts, failed folds, probabilities, incremental AUC and Brier changes are saved per session. The clock-conflict sessions cannot support the additional pre-next-trial gate. [TDR and forecast results](tdr/session_results.csv)

## Comparison with the prior four-session analysis

| Session | Previous Δ (°) | Corrected Δ (°) | Corrected 95% lower | Corrected 95% upper |
|---|---|---|---|---|
| Lalo_20230223 | 23.877 | — | — | — |
| Lalo_20230228 | -22.137 | -1.610 | -12.470 | 16.003 |
| Offenbach_20230109 | 36.821 | — | — | — |
| Offenbach_20221220 | 53.834 | 26.636 | 6.842 | 37.510 |

The prior primary angles were positive in three of four recordings and their bootstrap intervals were wholly positive in two. Lalo February 23 and Offenbach January 9 have no corrected HDF5 input. For the two shared recordings, the earlier analysis used coverage-selected columns and a joint choice/feedback cohort. The corrected analysis uses source good + MUA labels and all eligible feedback trials. The December 20 feedback formula also changed on 277 trials. These differences prevent attributing a change in angle uniquely to clock correction. The older incremental AUC intervals all included zero. The new analysis uses forward-only training, a forecast-time gate and different available behavioral covariates. [Prior results](../alignment_qc_replication/REPORT.md) · [Matched comparison](multisession/prior_comparison.csv)

## Figures for the presentation

1. Open with the January 20 trajectories. Each row is a different recording, with a shared basis across the two columns. [PCA trajectories](pca/january20_trajectories.png)
2. Show the Lalo January 20 feedback components beside the variance partition. The whiskers are conditional bootstrap intervals. [dPCA components and variance](dpca/january20_components.png)
3. Introduce the three directions with the actual pairwise plane angles. Each plane uses arbitrary display coordinates and the original neural inner product. [TDR geometry](tdr/january20_geometry.png)
4. Use the by-animal Δ plot for the main cross-recording result. Then show the changes under unit selection and covariate adjustment. [Session angles](multisession/delta_by_recording.png) · [Sensitivity](multisession/sensitivity.png)
5. Use the walk-forward prediction plot to distinguish a descriptive angular association from prediction of a later choice. [Held-out prediction](multisession/heldout_prediction.png)

Every figure has a matching SVG and 320 dpi PNG. [Pilot report](pilot_report.md) · [Within-animal medians and interquartile ranges](multisession/animal_summaries.csv) · [Model reproduction checks](multisession/model_checks.csv)

The experiment has two biological subjects. Repeated sessions, paired dates, changing recorded populations, sparse training features and partial forward-fold coverage limit generalization. Provider timing provenance supports the chosen event clock. Independent acquisition-TTL timing precision and within-recording gaps beyond the supplied coverage evidence remain unresolved.
