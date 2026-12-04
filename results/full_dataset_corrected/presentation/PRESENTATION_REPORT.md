# ACC population analysis presentation

## Scientific scope and data

PCA describes dominant covariance and dimensionality. dPCA partitions condition-mean variance. Static and time-resolved TDR compare oriented outcome and retrospective switch-distance coefficients. Held-out fixed-SE projections assess temporal modulation after feedback. All numerical results use the corrected release, with recording populations kept separate. There are two animals.

The corrected HDF5 files, raw NWB spike archive and released features are present. The pre-existing 300 ms-step temporal analysis supplies exact choice-contact fingerprint ledgers. Several superseded result folders and raw pilot NWBs were already deleted from the working tree at the start of this task. Legacy artifact tests depending on those folders therefore cannot complete. New outputs reside only in this presentation directory.

| epoch | subject | fitted_windows | recordings | with_any_fit |
|---|---|---|---|---|
| feedback | Lalo | 471 | 19 | 19.000 |
| feedback | Offenbach | 578 | 28 | 24.000 |
| nextchoice | Lalo | 0 | 19 | nan |
| nextchoice | Offenbach | 10 | 28 | 3.000 |
| prefeedback | Lalo | 446 | 19 | 19.000 |
| prefeedback | Offenbach | 575 | 28 | 23.000 |

The recording inventory column includes excluded candidates. The last column counts recordings with at least one valid window. Offenbach December 23 remains excluded for unknown recording bounds. Full per-window reasons, trial counts, unit counts and regression design checks accompany the models.

## PCA structure

| subject | participation_ratio | normalized_pr | k80 | k90 |
|---|---|---|---|---|
| Lalo | 39.961 | 0.917 | 33.000 | 37.000 |
| Offenbach | 14.988 | 0.757 | 17.000 | 22.000 |

The eigenvalues come from the released joint navigation/feedback PCA of single-trial 100 ms observations. They contain trial variability and counting noise, so participation ratio describes this standardized covariance and does not estimate noise-free intrinsic dimensionality. It is distinct from dimensionality of four condition means. The spectrum panel uses only recordings supporting each component index. Its median curves and 25–75% bands change contributors at higher indices. Every index's sample size is published in pca/spectra_summary.csv. No padding or truncation entered the summaries.

Epoch subspace comparisons use the same units and released scaling, with five randomly selected feedback bins to match five navigation bins. Role comparisons match trial counts separately within each reward level with seed 2026. Each covariance is centered within its group. Top-three principal angles and reciprocal captured variance are descriptive within recording. They are in-sample and include finite-sample effects. No covariance matrix is compared across different recording populations.

## dPCA decomposition

| subject | template_r2 | balanced_r2 |
|---|---|---|
| Lalo | 0.111 | 0.101 |
| Offenbach | 0.078 | 0.056 |

The variance panels show equal-cell factorial marginalization variance from the existing corrected fits. Black bars are arithmetic means across recordings, whose seven shares sum to 100%. The decoder component trajectories illustrate fitted demixed axes and have their own score units. Held-out template R² evaluates training templates on unseen trials under nested regularization. These quantities have distinct definitions. Only the nine primary recordings passing the original nested QC enter the figure, so selection and sparse units limit generalization.

## Static geometry and temporal analysis

The primary static median Δ is 11.53° in Lalo and 35.88° in Offenbach. Δ is observer–SE minus actor–SE, with positive values indicating the actor-outcome direction is closer to SE. The switch regressor is negative capped distance to the next recorded-animal switch relative to preceding actor choice. It is a retrospective future-choice label. It has a different definition from captured tokens or past outcome history.

The new default windows are 600 ms long, advanced by 100 ms. Direct source spikes are counted with half-open physical endpoints. The existing 300 ms schedule is an exact subset of the new schedule and is saved as sensitivity_300ms.csv. Each epoch uses common trials and units, and one 0–600 ms feedback scale on those trials at every time. Because the epoch-specific trial intersections differ, scaling can differ between disconnected epochs. The geometry displays re-express their axes in the representative recording's common feedback metric. All per-epoch values retain their native documented metric in the numerical tables.

Prefeedback windows span the final 3 s before feedback, requiring every response on the common trial set to fall after navigation onset. This selects longer navigation trials. Its current reward and future-distance labels are retrospective. Next-choice windows range from [-1.2,-.6) to [-.9,-.3), anchored on the following trial's independently fingerprinted contact. Labels refer to the completed preceding trial. Guarded contact windows and reaction-time gates preserve the pre-choice interpretation, select slow choices and can leave sparse cells. Curves for the three epochs are plotted separately. Token-level capture timestamps were unavailable.

At matched first-window trial and unit identities, 82 session/population fits reproduce the corrected static axes to numerical precision. The remaining decisions appear explicitly in replication.csv and eligibility.csv.

| subject | initial_delta | late_delta |
|---|---|---|
| Lalo | 11.534 | 14.266 |
| Offenbach | 35.878 | 23.425 |

These endpoint rows are medians of available recording estimates at each time, whose contributors can change when an intermediate window fails QC. The individual curves and per-time sample counts expose that variation. The previous fixed-complete-cohort 300 ms-step analysis remains available under results/tdr_time_resolved. Overlapping windows share spikes and cannot serve as independent observations.

Two hundred episode-cluster bootstrap resamples preserve all units, windows and attached history labels. Failure codes and valid-draw counts are archived. Instantaneous axes are fitted independently per window with the legacy OLS outcome and SE definitions, acting-choice nuisance term and positive-diagonal QR separately per regression. All three target axes retain their mutual angles. Regression vector norms, condition numbers, ranks and chronological split-half agreement are reported separately. Reliability uses the first versus second chronological half, with SE labels rebuilt within each half and endpoints censored at the boundary. Axes are compared in the common session metric. Sparse cells may make reliability unavailable. Unsupported late coefficients can generate noisy apparent rotations. No temporal significance tests or animal-population p-values are claimed.

## Fixed-subspace evidence analysis

| subject | recordings | median_role_slope | nominal_positive_intervals | nominal_negative_intervals |
|---|---|---|---|---|
| Lalo | 19 | 0.323 | 16 | 0 |
| Offenbach | 24 | 0.147 | 14 | 0 |

The initial SE direction is fitted only on purged training trial blocks. Held-out feedback responses are projected in that training metric at every time. Test outcome-history chains must stay within their held-out phase. The plots compare actor/observer and rewarded/omission conditions, with machine-readable 1R, 1NR and 2NR groups and token-count tertiles in history_and_tokens. History strata receive equal weight in the display.

For each held-out trial, a linear slope is fitted across window-center times spanning 0.3–2.7 s. Across those trial slopes, the regression contains recorded role, current reward, a 2NR indicator, captured-token count, acting choice, duration and intercept. Reward plus 2NR spans the three retained history categories without redundant dummies. The role coefficient compares actor minus observer temporal slope, conditional on these variables. It describes post-feedback time evolution and may reflect decay or sensory/motor activity. Tokens and duration can be downstream of task outcomes. It cannot by itself establish within-navigation token accumulation, causal integration, across-trial belief updating, or a line attractor.

The 200 ten-original-trial-block resamples give within-session intervals conditional on the out-of-fold projections. They do not refit the neural axis. Each whole trial's time course stays together. Session variability and two-animal biological replication are separate limitations. Nominal interval counts are descriptive, with no multiple-comparison claim.

## Recommended presentation order

| File stem (SVG, PDF and 300 dpi PNG) | Scientific question and suggested slide title | Method and observed interpretation | Main limitation |
|---|---|---|---|
| pca/spectra | How distributed is ACC activity? | Released eigenvalues, cumulative variance, median and quartile curves with contributor counts | Higher PCs have fewer sessions |
| pca/dimensionality | Dimensionality depends on recorded population size | PR, PR/N and 80/90% component counts | Includes single-trial counting noise |
| pca/subspaces | Do epochs and roles share dominant directions? | Matched-unit top-three principal angles | Descriptive in-sample covariances |
| dpca/variance_and_validation | Time, role and outcome contribute distinct variance | Factorial variance shares and nested held-out template R² | Nine primary recordings |
| dpca/representative_components | Condition structure in demixed components | Released Lalo January 20 condition trajectories | Illustrative recording |
| tdr_static/angles | Outcome and switch-distance directions overlap | Released three angles and Δ by animal | Angular association |
| tdr_temporal/feedback_angles | Geometry changes across the post-outcome interval | 100 ms-step fits, medians and quartiles | Weak late directions and shared spikes |
| tdr_temporal/prefeedback_angles | Retrospective geometry before feedback | Navigation-supported prefeedback counts | Outcome unavailable at that time |
| tdr_temporal/nextchoice_angles | Previous-trial geometry before the next contact | Independently verified contact and preceding-trial labels | Slow-choice cohort and sparse cells |
| tdr_temporal/direction_stability | Separate direction change from reliability | Reference angles and chronological split-half cosines | Some folds lack identifiable axes |
| tdr_temporal/*_geometry | A common view of changing encoding directions | Fixed SVD basis across available epochs, original-space angle labels | Three dimensions lose vector energy |
| evidence_accumulation/heldout_trajectories | Held-out activity along initial SE | Training-only axes, session quartiles and history strata | Descriptive temporal modulation |
| evidence_accumulation/accumulation_slopes | Is actor temporal modulation steeper? | Within-recording controlled slope contrast and conditional block intervals | Does not isolate evidence accumulation |

Representative geometry recordings are sub-Lalo_ses-20230215, sub-Offenbach_ses-20221220. Within each animal, selection first maximizes complete feedback temporal coverage and then minimizes distance to the median mean Δ among those candidates. Their basis-energy fractions are stored in *_display.npz. Animations use observed windows with fixed camera and limits. Transitions between disconnected event epochs are explicit frame cuts. GIF and MP4 exports accompany snapshots.

## Main limitations and verification status

The new instantaneous curves describe retrospective encoding. Prefeedback reward labels can expose correlates of an upcoming outcome without establishing a reward representation available to the animal. Next-choice estimates describe previous-trial variables in three Offenbach recordings, with no eligible Lalo model under the same gates. The next-choice endpoint therefore remains inconclusive for a general claim of preferential actor alignment. Token-locked changes are blocked by absent validated capture timestamps. Late-axis instability and low split-half agreement limit claims of representational reorganization.

The held-out role-slope coefficients have medians of +0.323 standardized counts/s in Lalo and +0.147 in Offenbach, conditional on the specified confounds. These are observed post-feedback trajectory slopes and cannot establish stronger experiential evidence accumulation. Their conditional intervals omit uncertainty from estimating the training projection axis. Both animals show generally positive Δ in the available feedback recording medians, with variation across time and recordings.

The focused suite passed 21 tests with one artifact-dependent skip and three saved-artifact tests deselected. The full suite passed 79 tests, skipped six and failed 18 due to pre-existing missing legacy outputs or NWBs. The failure log is retained rather than changing old test expectations.

## Execution and verification

Full fitting and figure regeneration are separate commands.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/22_presentation.py pilot
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/22_presentation.py fit --workers 4
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/22_presentation.py plot
.venv/bin/python -m pytest -q
```

The plot command regenerates all figures from cached numerical results and released PCA/dPCA features, including subspace covariance calculations. The smoke stage uses one recording and ten bootstrap draws and writes into presentation/smoke/. Width, step and bootstrap count are configurable through --width, --step and --draws. configuration.json records the fitting configuration. Tests use synthetic inputs only for known-value regressions. Experimental outputs contain actual recordings exclusively. regression_tests.txt records passed and unavailable-legacy-artifact failures.

Completed work includes PCA spectra and dimensionality, within-recording subspaces, dPCA summaries, static TDR, 100 ms-step and 300 ms-step temporal geometry, fixed-basis snapshots and animation, and held-out trial-level SE modulation. Token-locked accumulation is blocked by missing capture timestamps. Fully continuous activity through every task stage remains unavailable under the validated event and trial-support rules.
