# Static TDR presentation

Regenerate all figures and source tables from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/26_tdr_static_presentation.py

## Reading the figures

geometry_example shows two separate pairwise planes for the released Lalo January 20, 2023 fit. Actor outcome is blue, Observer outcome orange, and switch evidence green. Each diagram preserves exactly its corresponding signed high-dimensional angle, with equal x/y scale and an explicit arc. Displayed angles are rounded to six decimal places, with full released precision in example_angles.csv. These digits reproduce stored point estimates and do not indicate statistical precision. The planes have independently chosen display orientations. They do not represent all three vectors in one common two-dimensional embedding.

paired_recordings includes all 43 primary good + MUA eligible recordings. Each gray line connects the Actor–SE and Observer–SE point from exactly the same session. Both animal panels use 0–180 degrees. A smaller angle means closer encoding directions under the released neural metric. Recording selection is verified against session_eligibility.csv, and point values are checked against all archived model axes and primary angle tables.

The descriptive within-animal summaries are recomputed from the recording table. Actor is closer in 40 of 43 recordings. The headline and paired medians are summaries of repeated recordings in two animals. They do not treat 43 recordings as 43 independent biological subjects, establish causality, or measure an evidence accumulation rate.

## Released definitions

The response is an exact source-spike count over [0,0.6) seconds after corrected feedback. All regressions in a recording share the released per-neuron mean and SD of these counts. Actor and observer outcome directions come from separate role-specific OLS regressions on omission (0 reward, 1 no reward), acting-player choice (−1/+1) and intercept. Switch evidence pools roles and uses −min(observed actor-referenced distance to the next switch,3), with the same choice nuisance and intercept. It depends on later choices and is retrospective. Positive-diagonal QR is applied within each target/choice coefficient pair. The three final target axes are compared directly in their original neural space, with signed dot-product angles in [0,180] degrees.

The paired difference is Observer–SE minus Actor–SE in the same recording. Its median is computed after those within-recording subtractions, rather than by subtracting independently computed endpoint medians. Outcomes point toward omission, and SE increases toward a switch under the stored sign convention. No component orientation, regression, source count, scaling, fit or original figure was modified.

## Supplementary uncertainty

supplementary_bootstrap_intervals shows the full recording-level paired-difference 95% percentile intervals from the released episode-cluster bootstrap. recording_bootstrap_intervals.csv additionally preserves all three pairwise intervals, valid/attempted draw counts, base and resampling trial counts, fold counts and interval scope. Each underlying archive remains at results/full_dataset_corrected/tdr/<recording>/good_mua/bootstrap.csv.gz and is hashed in the metadata.

The original procedure attempted 200 draws of three-adjacent-switch-episode clusters with seeds 2026 through 2225, preserving whole trial population vectors and paired angles. Unobserved future endpoints cannot define bootstrap clusters, so the resampling cohort can be smaller than the full outcome-regression cohort. Intervals are conditional within recordings and selected populations. Failed fits and sparse cells can reduce successful resamples. They are neither across-animal confidence intervals nor multiple-recording significance tests. No bootstrap rerun was needed.

The example's positive paired point difference has a within-recording interval spanning zero. Its geometry illustrates a descriptive point estimate rather than a statistically established effect in that recording. Reliability and sensitivity limitations remain those of the released analysis.

## Inputs and provenance

The generator requires results/full_dataset_corrected/tdr/session_results.csv, session_eligibility.csv, multisession/session_angles.csv, and each included recording's good_mua model.npz, angles.csv and bootstrap.csv.gz. Raw NWB/HDF5 files and older presentation caches are unnecessary for these plots. Model unit/trial counts, all three original-space angles and primary angle summaries are checked. Source counts and original statistical definitions are documented in results/full_dataset_corrected/validation_report.md and FINAL_REPORT.md. To reconstruct upstream fits, the documented sequence is scripts/20_corrected_population.py audit, pilot, cohort, then report, using the required source archives and corrected HDF5 export.

Numerical CSVs accompany all plots. Per-figure JSON contains input/code/data hashes, software versions, example trial/unit counts, sign conventions and computed animal summaries. preserved_artifacts.json verifies the released TDR files and earlier static presentation images byte for byte. No new stochastic operation is used.

The actual source implementations are tdr.py, tdr_statistics.py and corrected_models.session_tdr. Earlier exact pairwise geometry is drawn by corrected_figures.geometry(); the earlier unpaired overview is in presentation_figures.publish(). This script changes only presentation. It uses white backgrounds and large fonts in 16:9 main figures. No team PowerPoint file was available for direct template matching.

## Tests

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_tdr_presentation.py tests/test_tdr.py

tests.txt records results. Missing older notebook artifacts may prevent legacy saved-output tests from running; assertions remain intact.
