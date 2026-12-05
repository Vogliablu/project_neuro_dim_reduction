# TDR: Lalo, 2023-02-23

## Behavioral definitions and scope

See [BEHAVIOR_DEFINITIONS.md](BEHAVIOR_DEFINITIONS.md) for the pre-fit mapping and history audit. The 13-column primary population and matched seven-column control both use the same 879 base trial identities. All 1,758 retained trial–event combinations pass fresh exact spike/event validation. The 95% candidate stays blocked. There is ONE independent recording session; sorted columns may include multiunit activity and original unit-isolation annotations remain unverified. No Bayesian model or dPCA components are used.
Outcome fits are separate for actor and observer. Eq. 7 uses I_unrewarded=1-reward; Eq. 8 uses N_preswitch=-min(observed future distance,3). I_L/R is -1/+1. The primary nuisance choice follows the author's source code (acting-player choice); recorded Lalo choice_a1 is explicitly tested as a sensitivity. These are identical on actor or congruent trials, but can differ on observer/incongruent trials. This distinction is a documented convention difference, not an assumed field equivalence.
Stored history tags do not implement the paper's congruent-chain definition exactly. The projection analysis therefore uses an explicit conservative contiguous-chain reconstruction of congruent 1R, same-arena 1NR and same-arena 2NR. It does not guess meanings of NRO/NRG or silently merge them. Original stored tags remain in the saved trial table. Outcome/SE regressions use the full eligible base population; strict histories select projection summaries only. Thus this is a transparent single-session Methods-equation analysis, not an exact replication of all published Figure-4 neuron/trial selection steps.

## Regression, QR, orientation, and geometry

Z is each neuron's sum of spike counts in the six 100-ms feedback bins 30–35, covering [0,0.6) s, with centers 0.05–0.55 s. No smoothing, baseline substitution or missing-activity imputation is performed. Primary normalization uses one common per-neuron training mean/SD of 600-ms counts for all actor/observer/SE regressions; a center-only count metric is a separate sensitivity. Geometry is metric-dependent.
Unregularized OLS fits [target,choice,intercept] to each neuron. It requires >5 trials in every role-specific outcome×choice cell and >10 in every capped-distance×choice cell, as specified by the paper. Counts are common across neurons because all retained channels are complete and simultaneous. Rank-deficient designs or insufficient cells are blocked rather than silently repaired. All required full-session cell counts are in condition_counts.csv; training counts are in cv_training_cell_counts.csv.
For each regression separately, apply QR to the neuron×2 matrix [beta_target,beta_choice], with positive R diagonal. Intercept is excluded. Q[:,0] is the normalized signed target coefficient; Q[:,1] is the choice residual after target. Actor, observer and SE target axes are NEVER jointly QR-orthogonalized. Angles are arccos(dot(a,b)/(||a||||b||)) in degrees, retaining the full 0–180° range. No absolute dot product or sign flip is used to make angles acute. Outcome axes point toward increasing unrewarded indicator, and SE toward increasing (less negative) N_preswitch. Author 2-min(distance,3) differs only by intercept, preserving its slope orientation.
Three-dimensional vector plots embed the Gram matrix, preserving original signed pairwise dot products. They do not replace the scientific axes with orthogonal axes. The three projected scalar coordinates are correlated; their joint Euclidean distances would not equal neural-space distances.

| Population | Signed pair | Full-session angle | Episode-bootstrap 95% interval |
|---|---|---:|---:|
| 13 | actor_outcome__observer_outcome | 73.99° | [63.77, 89.37]° |
| 13 | actor_outcome__switch_evidence | 29.18° | [24.01, 41.34]° |
| 13 | observer_outcome__switch_evidence | 53.05° | [43.79, 70.01]° |
| 7 | actor_outcome__observer_outcome | 75.98° | [61.87, 93.51]° |
| 7 | actor_outcome__switch_evidence | 31.55° | [24.63, 44.05]° |
| 7 | observer_outcome__switch_evidence | 50.38° | [37.67, 69.66]° |

Intervals use 200 draws of clusters containing three adjacent verified switch episodes, preserving intact simultaneous trial vectors and original target labels. Histories are not recomputed in resampling order. One hundred random-half draws give a separate paper-style variability check. Draws violating paper cell-count or rank requirements are logged; conditioning on valid draws can itself bias uncertainty. Episode width is a design choice and does not guarantee protection against slower drift. These intervals do not estimate across-neuron, across-session, or across-animal uncertainty.
Resampling failures recorded: 8. Leave-one-feature-out angle sensitivity is in angles.csv. This is particularly relevant with only 7 or 13 features; no high-dimensional orthogonality/null claim follows merely from an angle near 90°.

## Sequence-isolated blocked validation

Five contiguous blocks of the original neural trial rows form the test sets. Five original trials are purged around each boundary. The behavioral partition includes every intervening original trial, even those without retained neural activity. Actor-referenced next-switch flags and distances are reconstructed separately within TRAIN and TEST behavioral masks. A target is censored if its witnessing future choice lies beyond the allowed interval; the full dependency [current row, future-choice endpoint] must be contained in the same partition. A -3 target is not guessed solely because the future switch is unobserved. No source future-distance value is copied across a boundary.
All neuron normalization and regression axes are estimated on training neural trials only. Outcome fits use available training current-trial labels; SE fits use only known partition-local future targets. Test phase history chains require their past anchor to lie within test behavior. Test outcome/projection labels are evaluated only after axes are fixed. cv_target_dependencies.csv records every known/censored dependency; cv_trial_ledger.csv records original train/test neural IDs.
Across both population evaluations, 142 train/test target rows are censored by these rules. Blocked fitting/readout statuses: 0. These are analysis exclusions, not replacements for any missing neural activity. All 879 identities remain the base population.
Continuous N_preswitch readout is fitted on training SE projections plus training choice, then evaluated on known test targets. For NEXT-trial switch prediction, use unrewarded trials with the next original choice observed inside their partition. The switch is Lalo's next choice relative to the current actor's arena; it is not necessarily a change from Lalo's own current choice. The paper-style high/low threshold is the TRAINING-only median, avoiding the source script's inclusion of the test projection in a pooled median.
Fixed-C=1 logistic readouts compare SE-only, behavior-only, and behavior+SE models. Scaling and behavioral missing-value handling are fitted only in training. Behavioral predictors are current Lalo choice, role, captured tokens, duration, block position, trial order and previous outcome; future distance, future choice, switch endpoint and next-switch flag are NEVER predictors. No test-set hyperparameter tuning occurs. AUC/Brier values pool out-of-fold probabilities, not in-sample projections. Their episode-bootstrap intervals condition on the observed fitted folds and do not treat folds as independent sessions.

| Population | Held-out model | Test trials | AUC | Brier | Capped-distance R² |
|---|---|---:|---:|---:|---:|
| 13 | SE_only | 285 | 0.537 | 0.212 | — |
| 13 | behavior_only | 285 | 0.717 | 0.189 | — |
| 13 | behavior_plus_SE | 285 | 0.716 | 0.189 | — |
| 7 | SE_only | 285 | 0.559 | 0.212 | — |
| 7 | behavior_only | 285 | 0.717 | 0.189 | — |
| 7 | behavior_plus_SE | 285 | 0.718 | 0.189 | — |
| 13 | capped_distance_readout | 829 | — | — | 0.078 |
| 7 | capped_distance_readout | 829 | — | — | 0.076 |

Conditional high/low observed switch rates use each fold's training median and are saved separately. A monotonic in-sample SE profile is expected from the supervised target and is not validation. Held-out rates/readouts are the relevant reproducibility checks. Negative readout R² or absent incremental value over behavior is retained as a negative finding; no one-session p-value or attractor claim is made.

## Alternative explanations and limitations

Angle sensitivities change recorded-versus-acting-player choice, omit choice, use center-only raw counts, equalize outcome×choice and SE-level×choice weights, adjust linear/quadratic trial order, adjust tokens/duration, or restrict current trials to congruent choices. All reuse the same neural column identities; congruent-only selects an explicitly recorded subset. Weighted balancing changes precision rather than inventing trials. Model-specific sensitivity statuses are in sensitivity_status.csv; no variant is selected because it gives a preferred angle.
Tokens and duration are consequences/correlates of probabilistic reward and termination. Adjusting for them can remove task-related signal or introduce post-treatment bias; it does not identify a pure causal reward response. Juice consumption, visual feedback, movement and ending after reward versus 15 unrewarded tokens remain different. Simple polynomial order adjustment cannot guarantee removal of drift. Original unit-quality labels are unverified; there is one small simultaneously recorded population, not the paper's across-session/animal population.
History projection counts are small, especially 2NR, and conservative congruent-chain selection differs from permissive stored tags. Full-session coefficients/angles and all-data conditional projections are descriptive. Training-only held-out readouts quantify within-session association under the particular split; they do not establish causal encoding, a unique latent switch variable, population-wide geometry or generalization. A low-dimensional or monotonic projection alone is not evidence of a line attractor.

## Findings and negative results

The signed full-session geometry places the SE axis nearer the actor-outcome axis than the observer-outcome axis in both populations. This is a descriptive association in the chosen standardized-count metric, not a replication of the paper's across-session or causal conclusions.

| Population | SE-only held-out AUC (conditional 95% interval) | Behavior-only AUC | Behavior + SE AUC | Capped-distance readout R² |
|---|---:|---:|---:|---:|
| 13 | 0.537 [0.467, 0.601] | 0.717 | 0.716 | 0.078 |
| 7 | 0.559 [0.494, 0.627] | 0.717 | 0.718 | 0.076 |

SE-only next-switch discrimination is weak, and its conditional uncertainty spans chance in this run. Adding SE provides essentially no incremental held-out benefit over the behavioral baseline; Brier error is also slightly worse after adding SE. The small positive capped-distance readout R² does not rescue a claim of useful, unique prediction of the next switch. This is a negative finding about this analysis, not proof that the session contains no switch-related information.
Raw-count scaling substantially reduces the estimated angles relative to z-scored counts. For example, the 13-column actor–observer angle changes from approximately 74° to 40°, and actor–SE from approximately 29° to 10°. Tokens/duration adjustment also changes the actor–SE angle. Geometry therefore depends on measurement scale and task-correlated activity; the numerical configuration is not a uniquely identified neural representation.
The bootstrap intervals are conditional one-session summaries. Some random-half draws fail the paper's minimum-count requirement and are logged rather than repaired. Unit isolation remains unverified. No claim of orthogonality, causal evidence accumulation, a line attractor, or generalization to other sessions/animals is established.

## Reproduce and sources

Run `.venv/bin/python scripts/10_tdr.py` or execute `notebooks/04_tdr.ipynb` using `.venv/bin/python scripts/11_execute_tdr_notebook.py`. Reusable code is in src/project_neuro/tdr*.py. The notebook runs all tests after fitting. tdr_models.npz preserves counts, original IDs, normalization, coefficient matrices and positive-diagonal QR factors; no dPCA encoder/decoder is substituted.
[Chen et al., Methods equations 7–8 and Figure 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/); [published article](https://doi.org/10.1038/s41586-025-09885-0); [pinned author source](https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/tree/34ed82a7f34137da3d8e97347140a4f9ef4353d7). See the source manifest for hashes and license. All outputs are inventoried in created_files.txt and output_checksums.json. No commit or push is performed.
