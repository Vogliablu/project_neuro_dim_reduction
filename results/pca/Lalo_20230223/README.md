# Lalo 2023-02-23: NWB audit and initial PCA

## Schema and missingness (before PCA)

NWB 2.7.0; subject Lalo; 1022 behavioral trials; 52 stored spike-train rows.
`processing/ecephys/choice` and `fdbk` are BinnedAlignedSpikes arrays of shape (1022, 60, 30).
The embedded extension declares [unit,event,bin], but the file uses [trial,bin,column]. `event_timestamps` stores relative bin left edges, not absolute event times. No units_region is stored.
The actual layout and count units were verified through exact count fingerprints against raw spikes, not inferred from shape.

Each array has 409,800 NaNs (22.2766%). The masks match exactly. Missingness is by trial–column block across all 60 bins; zero partial time courses. Rows 1003–1021 (trial numbers 1004–1022) are entirely missing. All 30 columns together yield zero complete trials.

| Minimum column coverage | Columns | Joint complete trials | Excluded trials |
|---|---:|---:|---:|
| 100% | 0 | 0 | 1022 |
| 98% | 7 | 1003 | 19 |
| 95% | 11 | 952 | 70 |
| 90% | 13 | 879 | 143 |
| 80% | 17 | 534 | 488 |
| 50% | 27 | 0 | 1022 |
| 0% | 30 | 0 | 1022 |

## Verification before fitting

For each of 30 columns: three distinct high-count trials per epoch were searched against every raw spike train over the entire recording, with unrestricted event offset and sub-bin phase. All six matches uniquely identified the same NWB spike row. All 30 mappings were distinct; see verified_column_mapping.csv and spike_fingerprints.csv.
Primary columns: [0, 2, 12, 13, 18, 21, 27]; NWB spike rows/IDs: [1, 6, 19, 20, 28, 34, 44]. All 2006 retained trial–epoch combinations have one nonempty exact window-start interval shared by every selected neural column. Thus this subset contains simultaneous activity.
The same 1,003 trials are retained in both epochs. All shared behavioral-source columns (including trial number, player, reward, choices) and trial start times match row for row. Separate affine clock checks map each inferred neural trial to the identical behavioral row as its unique nearest match. Maximum residuals are recorded in behavior_alignment.json; clocks are not synchronized to millisecond precision.
Author source defines Lalo as agent 1: player=1 is actor and player=0 observer. Original labels are preserved. Extended condition plots use the current trial's role and reward labels for both alignments; see EXPLORATORY_PCA_VALIDATION.md.
Author get_rates_per_unit uses numpy.histogram and returns counts without division; timepoints=timebins[:-1]. Raw-spike fingerprints independently reproduce the 100 ms counts. Convert to Hz by dividing by 0.1; zero counts remain zero and NaNs are never imputed. The window is [-3,+3) seconds, with plotted bin centers -2.95 to +2.95 seconds.

## PCA specification and results

7 nonconstant sorted neural channels and 1003 trials; 120,360 joint single-trial observations. A column is eligible if at least 98% of trial-bin entries are finite in each epoch. Retain only trials finite for every selected bin/channel in both epochs. No baseline subtraction, smoothing, or imputation.
Fit one neuron mean and SD (ddof=0) across concatenated choice/fdbk single-trial activity. Standardize both epochs with those same parameters; fit centered full-SVD PCA once. Project both single-trial arrays and their grand means using the identical transform. Saved PCA center is retained, even though standardized means are numerically near zero.
PC1 explains 15.55%; PC1+PC2 explain 30.17% of standardized SINGLE-TRIAL variance. These percentages do not describe variance of the mean trajectories. See pca_sensitivity.csv for the 95%/90% inclusion audits and unscaled, centered-rate comparison. A sensitivity fit is blocked if any exact event-alignment check fails; its variance fractions remain empty. Completed sensitivity fits each use their own shared basis.

## Limitations and interpretation

- Sorted channels include possible multiunit activity. All 52 n_spikes annotations disagree with actual spike-train lengths. Cluster names, quality, and other per-row annotations are retained as unverified; no good-only filter or anatomical claim uses them. Verified identities here are NWB spike-train rows/IDs, not independently certified original cluster identities.
- Checking all available columns gives 2 exact shared-event failures (feedback rows 686 and 897 in this run), outside the selected population. The 95% failure has been localized to opposite bin-boundary assignments; its upstream cause remains unverified. No timestamps or counts were repaired. The seven-column analysis passes exact checks on those trials too. The 13-column population receives its own complete timing validation.
- Coverage selection may bias toward stable channels; it retains 7/30 exported channels and 1003/1022 behavioral trials. No claim that the other 22 NWB spike rows occur in these arrays. See original_label_retention.csv for selection by original player/reward codes.
- Choice and feedback windows can overlap in physical recording time. Their concatenation weights both alignments equally for a descriptive fit; it does not create independent observations for a statistical test.
- Grand-mean trajectories are exploratory. Separation, PC magnitude, or explained variance is not statistical evidence of a condition effect. No behavioral Bayesian model, dPCA, TDR, significance test, or cross-session pooling is used.
- Data are from one subject/session; no generalization or held-out performance claim. Independent cluster-quality and precise hardware-event metadata remain limitations.

## Reproduce

From the repository root:

```bash
.venv/bin/python scripts/06_preprocessing_pca.py
.venv/bin/python -m pytest -q
.venv/bin/python scripts/07_execute_pca_notebook.py
```

References are cached in data/reference/chen_2026 with SHA256 checksums and pinned author commit 34ed82a7f34137da3d8e97347140a4f9ef4353d7. No author model code is imported or run.
Source: https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/tree/34ed82a7f34137da3d8e97347140a4f9ef4353d7 ; dataset: https://dandiarchive.org/dandiset/001435 ; paper: https://doi.org/10.1038/s41586-025-09885-0

## Extended sensitivity and condition analysis

See [EXPLORATORY_PCA_VALIDATION.md](EXPLORATORY_PCA_VALIDATION.md) for all populations, four-condition counts, participation ratios, the 95% failure investigation, and dPCA readiness.

## Output files

Exact created-file inventory: `created_files.txt`. Output checksums: `output_checksums.json`.

- `EXPLORATORY_PCA_VALIDATION.md`
- `README.md`
- `alignment_failure_95.json`
- `alignment_failure_95_bounds.csv`
- `alignment_failure_95_float_tests.csv`
- `alignment_failure_95_reconstruction.csv`
- `all_columns_event_audit.csv`
- `behavior_alignment.json`
- `behavior_alignment_coverage_90.json`
- `behavior_clock_residuals.csv`
- `behavior_clock_residuals_coverage_90.csv`
- `column_qc.csv`
- `condition_counts.csv`
- `condition_curve_distances.csv`
- `condition_label_verification.json`
- `condition_pca_models.npz`
- `condition_trajectories.csv`
- `condition_trajectories_coverage_90.png`
- `condition_trajectories_coverage_90.svg`
- `condition_trajectories_coverage_98.png`
- `condition_trajectories_coverage_98.svg`
- `condition_trajectories_coverage_98_matched_trials.png`
- `condition_trajectories_coverage_98_matched_trials.svg`
- `condition_trial_membership.csv`
- `created_files.txt`
- `environment.txt`
- `event_validation_coverage_90.csv`
- `event_validation_coverage_95.csv`
- `event_validation_coverage_98.csv`
- `excluded_trials.csv`
- `explained_variance.csv`
- `inclusion_criteria.csv`
- `mean_trajectories.csv`
- `missingness_summary.json`
- `normalization_qc.csv`
- `notebook_validation.json`
- `nwb_schema.json`
- `original_label_retention.csv`
- `output_checksums.json`
- `pca_choice_fdbk_trajectories.png`
- `pca_choice_fdbk_trajectories.svg`
- `pca_explained_variance.png`
- `pca_explained_variance.svg`
- `pca_model.npz`
- `pca_selection_sensitivity.png`
- `pca_selection_sensitivity.svg`
- `pca_sensitivity.csv`
- `pca_trial_scores.npz`
- `provenance.json`
- `qc_bins_retention.png`
- `qc_bins_retention.svg`
- `qc_event_alignment.png`
- `qc_event_alignment.svg`
- `qc_missingness.png`
- `qc_missingness.svg`
- `retained_event_validation.csv`
- `retained_event_validation_coverage_90.csv`
- `retained_rates_hz.npz`
- `retained_trials.csv`
- `retained_units.csv`
- `run_status.json`
- `selection_comparison.json`
- `sensitivity_explained_variance.csv`
- `sensitivity_population_identities.csv`
- `sensitivity_summary.csv`
- `spike_fingerprints.csv`
- `time_bin_qc.csv`
- `trial_qc.csv`
- `unit_annotation_audit.csv`
- `verified_column_mapping.csv`
