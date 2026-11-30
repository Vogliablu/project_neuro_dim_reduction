# Independent-recording pilot validation of existing TDR

## Prespecified design and provenance

Candidates were chosen before estimating neural effects from the existing DANDI manifest: Lalo 20230228 (59.2 MB), Offenbach 20230109 (60.8 MB), Offenbach 20221220 (70.7 MB). All are processed plain NWBs on distinct dates, with DANDI spike-sorting metadata, not small raw ecephys or behavior-only assets. Remote asset SHA256 values and pinned behavioral sources are in data/reference/multisession. The reference Lalo 20230223 session is retained. Download commands are in data/reference/multisession/SELECTION.md.

Each recording is audited independently using the NWB subject/date, pinned per-date probe-subject table, original behavioral CSV and author subject/agent conventions (Offenbach agent 0; Lalo agent 1). Source player is preserved as source_player; analysis player=1 consistently means recorded subject actor. Choice is the original acting-player choice for the paper-code convention, with recorded-subject choice tested separately. Both animals' actor- and self-referenced switch flags and observed future distances must reproduce. Histories are reconstructed on full original sequences; conservative congruent same-arena 1R/1NR/2NR labels remain distinct from stored labels.

Coverage90 selects columns with >=90% finite bins in each epoch, then requires complete trial activity across all selected columns and all 60 bins in both epochs. A >=98% subset is evaluated on exactly the same trials if it has at least three columns. No per-session threshold tuning, missing-to-zero replacement, neuron pooling across sessions, or rescue of failed alignment is allowed. Exact spike fingerprints identify each selected column independently; common event starts and recorded-subject reaction times validate trial order. Sorted row identity does not certify isolation quality. The original blocked Lalo 95% subset remains blocked and unused.

## Paired Lalo summary

| population | variant | delta_degrees | delta_ci_low | delta_ci_high | fraction_gt_zero | n_valid |
|---|---|---|---|---|---|---|
| 13 | primary | 23.877 | 6.296 | 42.018 | 1.000 | 200 |
| 13 | tokens_duration_adjusted | 1.504 | -21.573 | 30.114 | 0.670 | 200 |
| 7 | primary | 18.830 | 0.925 | 37.905 | 0.980 | 200 |
| 7 | tokens_duration_adjusted | -4.828 | -29.689 | 30.970 | 0.480 | 200 |

Δθ = angle(observer outcome, switch evidence) − angle(actor outcome, switch evidence). Both angles use the same fitted model on each draw, retaining their dependence; 200 draws of three consecutive switch-episode clusters preserve intact simultaneous neural vectors and original histories. The very same draws are used for tokens/duration adjustment and matched populations. The primary Lalo draws reproduce the archived bootstrap angles numerically. Fraction above zero is a descriptive bootstrap fraction, not a population p-value. Intervals are conditional on the selected neurons and this one recording. Unknown terminal future endpoints cannot define an episode and are excluded from bootstrap sampling only, with counts saved; full outcome fits retain base trials.

## Inclusion and failures

| session | stage | status | reason |
|---|---|---|---|
| Lalo_20230223 | audit | complete |  |
| Lalo_20230223 | pca | retained_existing | completed artifacts preserved |
| Lalo_20230223 | dpca | retained_existing | completed artifacts preserved |
| Lalo_20230223 | tdr | complete | see regression/fold status files |
| Lalo_20230228 | audit | blocked | Simultaneity unverified: fdbk, trial row 175, 0 starts |
| Offenbach_20230109 | audit | blocked | Simultaneity unverified: fdbk, trial row 243, 0 starts |
| Offenbach_20221220 | audit | complete |  |
| Offenbach_20221220 | pca | complete |  |
| Offenbach_20221220 | dpca | complete |  |
| Offenbach_20221220 | tdr | complete | see regression/fold status files |

| session | audit_status | candidate_columns_90 | candidate_complete_trials | actor_rewarded | actor_unrewarded | observer_rewarded | observer_unrewarded | included_trials |
|---|---|---|---|---|---|---|---|---|
| Lalo_20230223 | complete | 13 | 879 | 297 | 157 | 296 | 129 | 879 |
| Lalo_20230228 | blocked | 20 | 982 | 333 | 152 | 323 | 174 | 0 |
| Offenbach_20230109 | blocked | 12 | 812 | 254 | 166 | 264 | 128 | 0 |
| Offenbach_20221220 | complete | 11 | 814 | 250 | 153 | 282 | 129 | 814 |

See each audit directory for missingness/coverage and original trial IDs, condition counts, unit mappings, event checks, behavioral definitions and explicit failure stage. No failed session or fold is silently replaced by a smaller favorable population. Coverage98 exclusions are saved separately. The PCA and canonical dPCA implementations are reused through session-parameterized functions, with shared-epoch PCA and nested trial-level dPCA regularization. Existing completed notebook/result bytes are hash-checked and preserved.

## Session-level estimates

| session | population | variant | n_columns | n_base_trials | actor_outcome__observer_outcome | actor_outcome__switch_evidence | observer_outcome__switch_evidence | delta_degrees | delta_ci_low | delta_ci_high | fraction_gt_zero |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Lalo_20230223 | coverage90 | primary | 13 | 879 | 73.990 | 29.178 | 53.055 | 23.877 | 6.296 | 42.018 | 1.000 |
| Lalo_20230223 | coverage90 | tokens_duration_adjusted | 13 | 879 | 68.092 | 49.305 | 50.810 | 1.504 | -21.573 | 30.114 | 0.670 |
| Lalo_20230223 | coverage98_matched | primary | 7 | 879 | 75.976 | 31.554 | 50.383 | 18.830 | 0.925 | 37.905 | 0.980 |
| Lalo_20230223 | coverage98_matched | tokens_duration_adjusted | 7 | 879 | 70.331 | 53.427 | 48.599 | -4.828 | -29.689 | 30.970 | 0.480 |
| Offenbach_20221220 | coverage90 | primary | 11 | 814 | 97.191 | 25.509 | 79.343 | 53.834 | 24.168 | 72.842 | 1.000 |
| Offenbach_20221220 | coverage90 | tokens_duration_adjusted | 11 | 814 | 67.151 | 30.122 | 58.622 | 28.499 | 7.299 | 58.081 | 0.990 |
| Offenbach_20221220 | coverage98_matched | primary | 5 | 814 | 81.883 | 43.947 | 58.818 | 14.871 | -37.989 | 58.959 | 0.705 |
| Offenbach_20221220 | coverage98_matched | tokens_duration_adjusted | 5 | 814 | 64.049 | 57.804 | 99.141 | 41.337 | -32.444 | 87.039 | 0.855 |

| session | population | n_heldout_trials | n_cv_axis_folds | n_cv_prediction_folds | se_auc | behavior_auc | combined_auc | incremental_auc | incremental_brier_improvement |
|---|---|---|---|---|---|---|---|---|---|
| Lalo_20230223 | coverage90 | 285.000 | 5.000 | 5.000 | 0.537 | 0.717 | 0.716 | -0.001 | -0.000 |
| Lalo_20230223 | coverage98_matched | 285.000 | 5.000 | 5.000 | 0.559 | 0.717 | 0.718 | 0.001 | -0.000 |
| Offenbach_20221220 | coverage90 | 280.000 | 5.000 | 5.000 | 0.463 | 0.639 | 0.635 | -0.004 | -0.003 |
| Offenbach_20221220 | coverage98_matched | 280.000 | 5.000 | 5.000 | 0.459 | 0.639 | 0.629 | -0.010 | -0.005 |

## Findings and negative results

Only **2 recording sessions** passed all prespecified audits: Lalo_20230223, Offenbach_20221220. Thus only one of the three additional candidates supplies a valid new population. The two timing-failed candidates remain excluded; this pilot does not establish dataset-wide replication.

- **Lalo_20230223, 13 columns/879 trials:** primary Δθ=23.88° [6.30, 42.02], fraction >0=1.000; adjusted Δθ=1.50° [-21.57, 30.11]. Held-out SE AUC=0.537, behavior=0.717, combined=0.716; incremental AUC=-0.0009.
  Matched 7-column control: Δθ=18.83° [0.93, 37.91], fraction >0=0.980; SE AUC=0.559, incremental AUC=+0.0010.
- **Offenbach_20221220, 11 columns/814 trials:** primary Δθ=53.83° [24.17, 72.84], fraction >0=1.000; adjusted Δθ=28.50° [7.30, 58.08]. Held-out SE AUC=0.463, behavior=0.639, combined=0.635; incremental AUC=-0.0041.
  Matched 5-column control: Δθ=14.87° [-37.99, 58.96], fraction >0=0.705; SE AUC=0.459, incremental AUC=-0.0101.

The primary angular contrast is positive in both full coverage90 populations. However, the Lalo contrast loses its positive interval after token/duration adjustment, and the smaller Offenbach population has broad uncertainty spanning zero. Geometry is therefore sensitive to task-correlated activity and neuron inclusion. The new session does not provide positive held-out neural SE discrimination, and neither primary population shows incremental predictive benefit over the behavioral baseline. These negative findings are retained; no test-score-based axis inversion is used to repair AUC below chance. Prediction values refer to primary axes only; adjusted-axis predictions were not fitted.

Lalo_20230228: 3 trial–event intersections fail among the candidate complete rows. There are 0 column–trial count sequences with no individually feasible start. 0 failed events have unique individual intervals for all columns but an empty common intersection. Numerically small boundary conflicts are still failures of the exact validated model; partial-column intersections are not presented as whole-population contradiction bounds. No tolerance widening or row removal was used. See alignment_conflict_bounds.csv.
Offenbach_20230109: 3 trial–event intersections fail among the candidate complete rows. There are 1 column–trial count sequences with no individually feasible start. 1 failed events have unique individual intervals for all columns but an empty common intersection. Numerically small boundary conflicts are still failures of the exact validated model; partial-column intersections are not presented as whole-population contradiction bounds. No tolerance widening or row removal was used. See alignment_conflict_bounds.csv.

## Validation and interpretation

TDR independently fits target + choice + intercept OLS for recorded-subject actor outcome, observer outcome and switch evidence in every valid simultaneous population. Responses are sums of six 100-ms feedback bins [0,600) ms (indices 30–35, centers 50–550 ms). One pooled per-neuron training mean/SD is shared across regressions. Separate positive-diagonal QR on [target,choice] preserves signed orientations: increasing unrewarded indicator and increasing −min(future distance,3). Axes are never jointly orthogonalized, made acute, or relabeled dPCA components.

Five chronological original-trial blocks with a five-row purge fit axes and fixed-C=1 logistic readouts from training data only. Future switch targets and past histories are reconstructed independently inside each behavioral partition, including rows lacking neural data. Every future dependency must stay entirely inside its partition. Held-out unrewarded-trial SE, behavioral and combined predictions use identical trial identities. AUC increments are combined minus behavior baseline; Brier improvement is baseline error minus combined error. Folds lacking the paper's >5 outcome×choice or >10 SE-level×choice cells are blocked, with coverage reported; omitted folds do not count as successful validation. No held-out tuning is performed.

Prediction bootstrap intervals resample the same held-out original switch-episode clusters across all three readouts, conditional on the observed fitted folds; they do not refit axes or represent new sessions. Terminal rows without a known full-sequence future endpoint are excluded only from those uncertainty draws, with eligible/excluded counts saved. Reported point AUC still uses all eligible held-out predictions. Both five-fold coverage and the smaller predictive trial count after selecting unrewarded trials are explicit in session_results.csv.

The behavioral baseline includes current-trial captured tokens and total duration. These are complete-trial covariates and are not guaranteed to be available by exactly 600 ms after feedback. Thus the comparison evaluates retrospective within-session association, not an online forecast using a strictly time-limited information set. No subsequent-trial target, next choice, or switch endpoint is used as a predictor.

The paired contrast is a metric-dependent descriptive relation, not evidence of uniquely identified accumulation. Token/duration adjustment can remove task-related signal or introduce post-treatment bias and does not remove reward/termination sensory or motor confounding. Raw-count, cell-balanced, drift-adjusted, choice and congruence sensitivities are retained per session. Predictive claims require held-out performance and incremental value, not a monotonic in-sample supervised projection.

Pilot dates are distinct behavioral recordings; repeated recordings from the same animal are not independent animals, and stable cells could recur across dates without verified longitudinal identity. Session estimates are compared descriptively without concatenating neurons or treating neuron count/bootstrap trials as the number of independent sessions. No population-level significance, causal interpretation, line attractor, or generalization beyond these selected pilots is established. Candidate selection favors small processed files and may not represent the dataset.

## Reproduction

Run scripts/12_download_pilot_sessions.py once, then scripts/14_execute_multisession_notebook.py to execute notebooks/05_multisession_validation.ipynb. Reusable SessionSpec/PreparedSession audits and PCA/dPCA adapters are in session_analysis.py; paired inference is in tdr_statistics.py; session TDR and reporting are in multisession.py. All existing notebooks and results are retained. No new dimensionality-reduction method, Bayesian model, commit or push is used.

Sources: [DANDI 001435](https://dandiarchive.org/dandiset/001435); [Chen et al. Methods and Figure 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/); [pinned author source](https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/tree/34ed82a7f34137da3d8e97347140a4f9ef4353d7).
