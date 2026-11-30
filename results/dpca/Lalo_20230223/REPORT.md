# Exploratory canonical dPCA: Lalo, 2023-02-23

## Design and preprocessing

One recording session (one subject); 879 original trials are shared by the primary 13-column and sensitivity 7-column populations. All features are simultaneous, as checked against raw NWB spike trains. Original unit isolation/quality annotations remain unverified; features may include multiunit activity. No Bayesian model or TDR is used. The 95% population stays blocked, without count repair, timing relaxation, or post hoc rescue.

Feedback uses array bins 30–35, left edges 0.0–0.5 s, centers 0.05–0.55 s, covering [0,0.6) s. Choice is separate: bins 24–35, centers -0.55 to +0.55 s, covering [-0.6,0.6). Stored coordinates are verified LEFT edges, not centers or absolute timestamps. Event clock correspondence establishes trial identity, not sub-millisecond behavioral synchronization. Data are counts / 0.1 s, without smoothing, baseline subtraction, or missing-value imputation.

Tensor ordering: neurons × role × outcome × time. Role index 0=actor (player 1), 1=observer (player 0); outcome index 0=rewarded (reward 1), 1=unrewarded (reward 0). Current-trial labels are never shifted. Counts:

| Role | Outcome | Trials |
|---|---|---:|
| actor | rewarded | 297 |
| actor | unrewarded | 157 |
| observer | rewarded | 296 |
| observer | unrewarded | 129 |

## Canonical model and exact reconstruction conventions

The implementation follows the augmented-data regularized reduced-rank regression in the official Python dPCA source, pinned at commit 1def5b15854638811a25257dc0b68074ab5a1be0. For each ANOVA target X_phi it minimizes ||X_phi - F D X||² + gamma ||D||² with FᵀF=I; gamma=(lambda*||X||²)². C=X_phi Xᵀ(XXᵀ+gamma I)^(-1); the left subspace is obtained from C[ X, sqrt(gamma) I ], then D=FᵀC. This is a joint-neural-input demixing regression, not independent PCA of marginal tensors. Exact deterministic eigendecomposition replaces randomized SVD. The unregularized case uses a documented pseudoinverse. Tests compare the fit against a separate augmented-design SVD calculation.
All seven nonempty factorial subsets are separate: time, role, outcome, role×outcome, role×time, outcome×time, and role×outcome×time. No time-dependent terms are merged into main effects. The per-neuron grand mean is an intercept, not a demixed component. Equal-cell ANOVA sums exactly to the input, with orthogonal target variances. Each temporal target has two fixed components; binary non-temporal targets have one. These ranks were fixed before evaluating test trials.
Every fit uses one neuron mean and SD from its fitting trials in its selected epoch/window only. dPCA then subtracts the equal-weight condition/time grand mean, also from fitting data. Test data retain these training parameters. Four condition means have equal weights in the loss; unequal trial counts therefore affect precision rather than factorial weights. Separate balanced downsampling checks use equal counts per cell in training and test separately. Twenty descriptive balanced subsamples retain 129 trials per condition, with the final regularizer held fixed.
ANOVA target fractions sum to one. Encoder/decoder subspaces from different marginalizations generally overlap, so component reconstruction energies and individual full-data variance reductions must NOT be summed as explained-variance percentages. component_demixing.csv reports each decoded component's exact score-variance partition and its target fraction. Full reconstruction is grand + sum(F_phi D_phi X); its residual is saved. Adding that residual reconstructs the input exactly. Reconstruction is generally approximate before adding the residual.

## Descriptive fits

| Analysis | Columns | Bins | Lambda | Joint train R² | Hz RMSE |
|---|---:|---:|---:|---:|---:|
| feedback_13 | 13 | 6 | 0.01 | 0.944 | 0.396 |
| feedback_7 | 7 | 6 | 0.01 | 0.971 | 0.393 |
| choice_13 | 13 | 12 | 0.1 | 0.662 | 0.481 |
| choice_7 | 7 | 12 | 0.1 | 0.756 | 0.530 |

Complete marginal fractions, target reconstruction errors, and conditional bootstrap intervals are in marginal_variance.csv and bootstrap_variance_intervals.csv. The intervals resample 10-original-trial blocks, keeping every neuron's entire time course together; they condition on the final selected regularizer. Shaded component intervals additionally condition on the final fitted axes and scaling. They do not incorporate axis-selection uncertainty, establish significance of a selected axis, or estimate across-session variability.

## Held-out validation

Five contiguous outer trial folds, with five original trials purged at each train/test boundary, evaluate within-session transfer over trial order. Three blocked inner folds tune lambda on outer TRAINING trials only, using summed prediction errors for all seven marginal targets. Normalization and model fitting are repeated within each inner fold. Test trials never choose lambda, normalization, rank, or neuron inclusion. A shuffled stratified-fold comparison exposes sensitivity to nearby-trial dependence; a blocked count-balanced sensitivity separately down-samples train/test cells.
The primary validation metric predicts held-out CONDITION MEANS from reconstructed TRAINING templates without using test neural activity as input. The separate projection/reconstruction metric feeds held-out activity into the fitted decoder and is not forecasting or independent neural prediction. Scores are pooled from SSEs across folds; zero is the appropriate no-structure baseline for a target, negative scores are retained. Fold spread is descriptive because folds share training observations; five folds are not five independent sessions.

| Analysis | Validation | Total template R² | Role family R² | Outcome family R² |
|---|---|---:|---:|---:|
| feedback_13 | blocked | 0.363 | 0.421 | 0.369 |
| feedback_13 | stratified | 0.585 | 0.442 | 0.391 |
| feedback_13 | blocked_balanced | 0.310 | 0.313 | 0.325 |
| feedback_7 | blocked | 0.407 | 0.344 | 0.285 |
| feedback_7 | stratified | 0.610 | 0.349 | 0.309 |
| feedback_7 | blocked_balanced | 0.338 | 0.218 | 0.283 |
| choice_13 | blocked | 0.107 | -0.004 | 0.012 |
| choice_13 | stratified | 0.218 | -0.003 | 0.010 |
| choice_13 | blocked_balanced | 0.083 | -0.006 | 0.004 |
| choice_7 | blocked | 0.133 | -0.014 | 0.015 |
| choice_7 | stratified | 0.274 | -0.013 | 0.028 |
| choice_7 | blocked_balanced | 0.100 | -0.011 | -0.006 |

Role-family scores combine role and role×time, and outcome-family scores combine outcome and outcome×time. The mixed role×outcome terms are reported individually in cv_marginal_errors.csv and are not double-counted in these families. Final all-trial fits and their inner-selected lambdas are descriptive; they are separate from untouched outer-test evaluations.

## Restricted shuffle controls and limits on statistical support

Only feedback has label-shuffle controls. For each population and tested factor, whole-trial labels are shuffled within original-trial blocks of 50 × the other factor × recorded-subject choice × previous outcome × token bins (0–5, 6–10, >=11). Each shuffle reruns the SAME nested blocked evaluation, including training-only lambda selection. Neural rows, neuron covariance, within-trial time structure, chronological folds and the other factor stay intact. Original condition counts are preserved globally. Mobility of labels is reported, since homogeneous strata weaken the control.
This is an observational conditional-exchangeability negative control. Exchangeability within these coarse strata is not established by the dataset; unmeasured task state, sequence structure and residual token differences can remain. Reference tail fractions use (1 + null values >= observed)/(1+B); they are NOT presented as confirmatory p-values, and no claim of statistically significant role/outcome encoding is made. There is no per-bin significance search, no bin-level shuffle, and no cross-session inference.

| Analysis | Family | Observed blocked R² | Shuffle reference tail | Mean fraction labels changed |
|---|---|---:|---:|---:|
| feedback_13 | outcome | 0.369 | 0.0099 | 10.12% |
| feedback_13 | role | 0.421 | 0.0099 | 31.95% |
| feedback_7 | outcome | 0.285 | 0.0198 | 10.12% |
| feedback_7 | role | 0.344 | 0.0099 | 31.95% |

## Task confounding and trial-order drift

Covariates are read at ORIGINAL trial rows. Previous outcome/player are computed on the full 1,022-trial sequence before neural filtering, so removed trials do not become false adjacent trials. Unknown first-trial history remains unknown and gets its own shuffle stratum; only the nuisance classifier imputes behavioral covariates using training-fold medians/missing indicators. Neural NaNs are never imputed.
Both choice columns, recent outcome/player history, captured-token count, task-block position, difficulty, trial duration and trial order are summarized by condition. Captured tokens, duration and block position are strongly associated with outcome; they can be downstream task/event correlates rather than pre-existing causal confounders. Adding them to a nuisance-only classifier is an association diagnostic, not a claim that adjusting them identifies a causal reward effect. No targeted neural regression axes are estimated.

| Nuisance predictor set | Target | Mean blocked-fold AUC |
|---|---|---:|
| choice_history_order | outcome | 0.615 |
| choice_history_order | role | 0.504 |
| plus_tokens_duration_block_difficulty | outcome | 0.983 |
| plus_tokens_duration_block_difficulty | role | 0.557 |

feedback: maximum absolute order correlation after descriptive condition-mean subtraction = 0.494. This is QC, not a multiple-comparison-corrected drift test.

choice: maximum absolute order correlation after descriptive condition-mean subtraction = 0.597. This is QC, not a multiple-comparison-corrected drift test.

Choice-window bin/trial availability: {'before_feedback': 10548}. These classifications use the freshly reconstructed choice/feedback event intervals. Current-trial outcome labels at choice are retrospective grouping; they are not evidence that reward information was available before feedback. Even if a choice bin is after feedback, the models do not identify what information the animal used.
Reward feedback, sensory cues, movement, consumption, termination and trial duration may covary. dPCA does not distinguish these mechanisms, and explained variance is neither causal evidence nor a uniquely identified representation. Population/window-specific scaling changes variance denominators; axes from separate 13- and 7-column fits are not automatically aligned. Both populations use the identical 879 trial IDs and outer/inner split policies.

## Scientific conclusion

Descriptive results: regularized demixed projections and exact ANOVA target partitions characterize one simultaneous session in the selected windows. Supported validation results are the explicitly reported held-out template/projection scores, sampling-balance comparisons and conditional resampling summaries; they do not by themselves establish significance of task coding. Negative template R² means training templates do not predict the held-out target better than its zero-structure baseline. A positive score indicates measured within-session predictability under that evaluation, not unique task encoding or generalization.
No confirmatory role/outcome significance, causal representation, or across-animal/session generalization is established. There is ONE independent recording session. Further work would require additional sessions, a justified observational/randomization design, time/behavior controls, and independent validation of unit isolation and event semantics. No TDR was begun.

## Reproduce and sources

Run `.venv/bin/python scripts/08_dpca.py`, or execute `notebooks/03_dpca.ipynb` using `.venv/bin/python scripts/09_execute_dpca_notebook.py`. Relevant tests run in the notebook's final cell. statistical_design.json records the design before fitting; cv_trial_ledger.csv preserves all original trial identities through inner and outer splits. demixed_models.npz contains tensors in Hz and standardized units, intercepts, encoders, decoders, scores, reconstructions and residuals. created_files.txt and output_checksums.json inventory the completed run.

Canonical method: [Kobak et al. (2016)](https://doi.org/10.7554/eLife.10989); [official source at the pinned commit](https://github.com/machenslab/dPCA/tree/1def5b15854638811a25257dc0b68074ab5a1be0). The independently implemented augmented-design solution is numerically tested against the source formulation; no external auto-CV/shuffle routine that could break simultaneous trial structure is used. [Dataset](https://dandiarchive.org/dandiset/001435); [Chen et al. (2026)](https://doi.org/10.1038/s41586-025-09885-0). Cached canonical and author sources include checksums and license information.
