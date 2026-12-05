# Full feedback-centered PCA methods and interpretation

Regenerate all outputs from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/28_pca_full_feedback.py

Script 27 already exists for the timing verification, so this generator uses number 28. --output chooses an alternate directory and --draws sets the conditional bootstrap count (default 500, seed 2026).

## Inputs and preserved basis

Supply the source archive data/drive/neural_preprocessed_data-001.zip, both January 20 corrected HDF5 files under data/binned_47_corrected/, and each recording's released good_mua PCA model plus corrected features, units, audit and behavior tables. results/presentation_final/pca/<recording>_timecourses.csv supplies the original displayed means for the zoom verification. The original NWB-array diagnostic additionally uses the previously spike-fingerprinted choice_identities.csv under results/tdr_time_resolved/sessions/<recording>/ when available. Missing mapping is reported rather than guessed.

Saved PCA unit IDs map to exact source spike trains via the loader. Original trial IDs, source players, reward and corrected feedback anchors are rechecked. Source HDF5 SHA-256 and archive member CRC match the corrected audit. The model's original means, scales, eigenvalues and archived trajectories are independently verified against the released joint features by verify_covariance. Every source count becomes Hz by multiplying by 10 and is transformed with the saved mean, SD, PCA center and components, retaining orientation. No new PCA basis, score normalization or temporal shift is introduced.

PC1/PC2 percentages describe the OLD standardized single-trial covariance used to train the model, not variance explained over the extended interval. They must not be interpreted as a variance partition of these 60 response bins.

## Windows, coverage and uncertainty

The full interval uses 60 disjoint half-open 100 ms source-spike bins. Bins at negative time can precede navigation and extend beyond the HDF5 activity segment, so the full feature is reconstructed from NWB spikes under known recording bounds. Physical recording availability is distinct from current-trial task-stage purity. The trial ledger quantifies how many pre-feedback windows precede navigation and the current NWB trial start. Supplied recording start/stop bounds do not certify unknown acquisition gaps.

The fixed cohort excludes only original PCA trials without complete recording support for [feedback−3,feedback+3). It does not exclude short navigation trials to make the traces cleaner. Gray/blue shading marks negative time and a light warm background marks positive time; dashed t=0 is the corrected feedback onset. Straight lines connect bin centers, with no smoothing or inferred intermediate activity.

Pointwise 95% bootstrap intervals resample ten-original-trial blocks with replacement 500 times, retaining each entire trial's units and times. All conditions share the block draws. These intervals condition on the fitted basis and selected cohort, omit basis-estimation uncertainty and are not simultaneous confidence bands or causal tests.

The separate zoom reconstructs all 51 overlapping 100 ms windows at 10 ms steps over [0,.6). Original lines, newly counted dense points and the six coarse full-window points are compared explicitly. Only every fifth dense point is displayed as an x marker to limit clutter; all estimates remain in zoom_scores.csv. Overlapping windows are dependent and are never summed.

## Reading the figures and confounds

Use lalo_full_feedback.svg for the main classroom slide, with offenbach_full_feedback.svg as the second-animal comparison and feedback_zoom_comparison.svg to demonstrate timing continuity. The two main panels share the same fixed recording-specific PCA model. Each recording's coordinate system is independent.

Before feedback, Actor + Reward labels trials that eventually receive reward. It does not imply that reward was already delivered or known. Fixed feedback-relative times mix variable-duration navigation, earlier choice and potentially previous-trial activity. supplementary_navigation_timing illustrates this variation. trial_coverage.csv records touched-token counts, duration and navigation onset, and prefeedback_covariates.csv reports descriptive within-role Spearman correlations between trial-average pre-feedback PC1 and tokens/duration. These unadjusted associations are confounded by outcome, choice, task timing and movement. They provide no causal explanation for pre-feedback separation. No prospective decoding or future-label predictor is constructed.

Post-feedback and pre-feedback condition differences should be read together with their conditional uncertainty. Descriptive visual separation does not establish causal reward integration or the source of any evoked response. No token-locked analysis is possible without verified token event timestamps.

CSV files and metadata.json preserve unit/trial identities, feedback anchors, model/input hashes, exact windows, software versions, resampling settings and replication errors. No manually edited plot is needed.
