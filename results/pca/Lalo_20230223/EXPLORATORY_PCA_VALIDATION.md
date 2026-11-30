# Exploratory PCA validation and condition comparison

## Retained populations and covariance dimensionality

All results below are from Lalo, 2023-02-23, with freshly verified array-to-spike-row mappings. No sessions or independent recordings are pooled. Each trial must contain all 60 bins for every chosen column in BOTH events. NaNs are never imputed.

| Analysis | Columns | Trials | Event checks | PC1 | PC1 + PC2 | Participation ratio | PR / columns |
|---|---:|---:|---:|---:|---:|---:|---:|
| coverage_98 | 7 | 1003 | 2006 | 15.55% | 30.17% | 6.9824 | 0.9975 |
| coverage_90 | 13 | 879 | 1758 | 8.81% | 17.45% | 12.9028 | 0.9925 |
| coverage_98_matched_trials | 7 | 879 | 1758 | 15.49% | 30.12% | 6.9834 | 0.9976 |

PR = (sum of all covariance eigenvalues)^2 / sum of squared eigenvalues. The spectrum and cumulative explained variance are in sensitivity_explained_variance.csv. PR measures full single-trial covariance including noise; it is not a noise-corrected dimension of task-related signal.
The spectra are comparatively flat and PR is close to feature count. These data do not support summarizing most single-trial activity with PC1-PC2. A smaller two-PC fraction with 13 columns is partly expected because its denominator includes more neural dimensions. Nearly equal eigenvalues also make individual PC directions sensitive to population/trial selection; equal PC names across fits do not identify a common neural axis.

## Four current-trial conditions

The checksum-pinned author get_rates_per_unit identifies Lalo (L) as agent 1. get_task_vars flips the player code for L, while get_condition_spike_times explicitly treats player == agent_idx as actor and reward == 1 as rewarded. Therefore player 1 = actor, player 0 = observer; reward 1 = rewarded, reward 0 = unrewarded. Source file/line evidence is saved in condition_label_verification.json. All 14 shared NWB behavioral columns and trial-start times are checked against the cached author CSV before assigning conditions.

| Analysis | Actor rewarded | Actor unrewarded | Observer rewarded | Observer unrewarded |
|---|---:|---:|---:|---:|
| coverage_98 | 337 | 174 | 341 | 151 |
| coverage_90 | 297 | 157 | 296 | 129 |
| coverage_98_matched_trials | 297 | 157 | 296 | 129 |

Each population has one pooled neuron mean/SD (ddof=0) and ONE full-SVD PCA fitted to all retained single-trial vectors from both events, weighted by observed trial frequencies. The four conditions are used only to compute mean trajectories after fitting. There is no condition-specific fit, centering, normalization, or trial resampling. Cell sizes are unequal and are reported rather than silently balanced.
Use the SAME current-trial labels at choice and feedback: there is no label shift at block boundaries or after missing trials. Some author raster code labels choice with previous-trial outcomes; that is a different comparison and is not reproduced here. Outcome-conditioned activity before delivery is retrospective stratification, not evidence of a reward response before reward. The plot star marks the [0,0.1) s bin, not an instantaneous sample; bin centers range from -2.95 to +2.95 s. There is no smoothing, baseline subtraction, or temporal cropping.
Trajectory coordinates and all fitted normalizers/loadings are saved in condition_trajectories.csv and condition_pca_models.npz. condition_trial_membership.csv preserves array row, NWB trial ID, original trial number, player, and reward. sensitivity_population_identities.csv records feature positions and matched NWB spike rows. Within one population, both event panels use a shared coordinate range and identical basis. Between populations, PC axes/signs may differ.

## Selection control and interpretation

The 13-column population has 879 trials, all contained in the 7-column population's 1,003 trials. Six added columns and 124 excluded trials both change covariance. The extra seven-column/879-trial fit holds neural columns fixed while changing the trial set. Comparing it with the 13-column/879-trial fit holds trial identities fixed while adding columns. This is a descriptive control, not a statistical decomposition or cross-population axis alignment.
Condition means trace event-related paths and can separate in the first two PCs. These are full-session exploratory averages. Differences in paths or their descriptive RMS distances are not held-out prediction, a significance test, or evidence of role/outcome encoding independent of behavior, trial history, motion, imbalance, or drift. Per-trial/bin observations and overlapping choice/feedback windows are not independent statistical replicates.

## Investigation of the 95% candidate

The 11-column/952-trial candidate fails on fdbk row 686 (trial number 687). Column 6 requires window start > 8842.8138000000 s, while column 2 requires start <= 8842.8138000000 s. Their exact intersection has width 0 s.

For row 686, the contradiction is column 6 (NWB spike row 11), boundary 11, versus column 2 (spike row 6), boundary 17. Adjusted endpoints coincide at tick 265284414 on the verified numerical 30,000-Hz timestamp lattice. Reconstructing one tick below/above transfers one spike between adjacent bins in the respective column. Direct author-style relative-time histogram tests at the boundary and ±20 floating-point ULPs do not reproduce all columns jointly. This localizes the discrepancy to a bin boundary rather than a whole-trial mismatch. It does not establish whether original timestamp quantization or upstream preprocessing caused it.
The 95% PCA remains blocked. No tolerance widening, count repair, zero filling, or post hoc trial deletion is used to rescue it. The 90% complete-case rule independently excludes row 686 because an additional selected column is missing there, explaining why a larger 13-column population can pass. See alignment_failure_95*.csv/json for inequalities, bin differences, and numerical tests.

## Readiness for subsequent dPCA

The gated 7- and 13-column populations have verified simultaneous activity, identified trials, four nonempty role/outcome cells, and reproducible condition means. They are technically ready for a separately validated EXPLORATORY dPCA pilot. The 95% candidate is excluded while its timing discrepancy remains unresolved.
They are not ready for confirmatory claims about demixed representations. Original cluster isolation/quality annotations remain unverified (all 52 stored n_spikes annotations disagree with actual spike-train lengths); sorted channels may include multiunit activity. Behavioral/neural clocks match trial identities but not millisecond precision. A future dPCA must define label timing and weighting, estimate scaling/regularization on training trials only, evaluate held-out trials, assess component stability and appropriate null comparisons, and consider session drift and behavioral confounds. PCA variance fractions or visual separation do not validate these steps. No dPCA, TDR, or behavioral Bayesian model has been run.

## Files and reproducibility

Notebook: notebooks/02_preprocessing_pca.ipynb; CLI: scripts/06_preprocessing_pca.py. The workflow reruns identity, completeness, and event-alignment gates. Tests run in the notebook's final cell. Cached author sources are unchanged; their manifest pins commit 34ed82a7f34137da3d8e97347140a4f9ef4353d7. provenance.json records input/code checksums, package versions, and preprocessing. See README.md and created_files.txt for the complete output inventory.
