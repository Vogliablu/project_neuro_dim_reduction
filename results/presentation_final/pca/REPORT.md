# PCA presentation figures and reproducibility

## Regeneration

Run from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/24_pca_presentation.py

Outputs are in results/presentation_final/pca/. Each A, B, C and supplementary PC3 figure has an SVG, a 4800 × 2700 PNG at 300 dpi, and a JSON metadata file. Per-recording spectrum and timecourse CSVs contain the numerical figure inputs. No exported image enters the analysis. --output selects a separate directory. --tables-only exercises reconstruction and numerical checks without rendering.

## Explained variance

| Recording | Units | Trials | PC1 (%) | PC2 (%) | PC3 (%) | PC1+2 (%) | PC1+2+3 (%) | PR |
|---|---|---|---|---|---|---|---|---|
| sub-Lalo_ses-20230120 | 17 | 452 | 9.398 | 7.582 | 6.891 | 16.980 | 23.871 | 16.343 |
| sub-Offenbach_ses-20230120 | 14 | 452 | 14.600 | 9.584 | 7.539 | 24.184 | 31.723 | 12.595 |

These percentages describe standardized single-trial covariance from the released joint navigation/feedback fit. Across-recording median PC1 values of about 6.5% and 14.5% are different summaries. Each displayed recording has one fixed PCA basis. Covariance eigenvalues, mean and SD are independently reconstructed from released features and compared with the saved model and spectrum. Every released condition-mean trajectory is checked against the same transform. There is no PCA refit or change of normalization, sign, population or cohort.

Figure A shows each recording's full eigenvalue spectrum and cumulative variance. PC2 and PC3 contributions are annotated. The supported message is that ACC population variability spans many dimensions. Participation ratio describes standardized single-trial covariance including counting noise. It differs from dimensionality of four condition-averaged trajectories.

## Feedback time courses

Figure B shows PC1 and PC2 in large panels on a 16:9 canvas. Red denotes actor, blue observer, solid reward and dashed no reward. Each panel reports its explained single-trial variance. The supplementary PC3 figure uses the same data and basis. Each animal retains the released 452-trial joint PCA cohort and its own independently fitted neural space.

The earlier figure uses six disjoint 100 ms responses, with centers from 50 to 550 ms. The new projection grid uses 100 ms width and 10 ms step, with 51 centers from 50 through 550 ms and total response support [0,600) ms. Counts are reconstructed directly from identified NWB spikes because the HDF5 grid is navigation-aligned and feedback has a different phase per trial. Every tenth new response reproduces the released disjoint feedback count exactly. The original five-navigation/six-feedback-bin training fit is applied unchanged to all 51 positions. Overlapping windows are dependent. They are neither summed nor smoothed. No display downsampling is used.

Shading gives pointwise 95% percentile intervals from 500 resamples of ten-original-trial blocks with seed 2026. A draw retains whole trials and all times and PCs. Resampling occurs over the complete cohort before condition means are computed. Intervals condition on the selected population, cohort and fixed PCA basis. They omit uncertainty in fitting PCA and do not establish significant condition separation or correct for scanning time. Neural exclusions retain their original behavioral row positions.

The supported message is that feedback-aligned condition means exhibit condition-dependent temporal profiles. Read the actual magnitudes and intervals rather than inferring separation from the descriptive title.

Figure C optionally displays these same means in PC1–PC2 space. Circle, square and arrowhead mark 50, 300 and 550 ms. Axis labels state the exact variance percentages. Equal coordinate scale preserves within-recording geometry. Axis limits are independent across recordings. The first two PCs capture only the fraction stated on each figure.

## Exact dependencies

For each sub-Lalo_ses-20230120 and sub-Offenbach_ses-20230120, supply these repository-relative paths.

- results/full_dataset_corrected/pca/<recording>/good_mua/model.npz and spectrum.csv.
- results/full_dataset_corrected/validation/<recording>/features.npz, behavior.csv.gz, units.csv and audit.csv.
- The uniquely named <recording>_binned.h5 under data/binned_47_corrected/.
- The behavioral NWB member declared in audit.csv within data/drive/neural_preprocessed_data-001.zip.

Model fields are rows, units, eigenvalues, mean, scale, center, components and trajectories. Features supply navigation and feedback counts keyed by original row. Behavioral tables supply original ID, recorded role, source player, reward and feedback time. The NWB supplies source unit spike_times and spike_times_index. The archive reader extracts one member to temporary scratch and cleans up afterward. A manually extracted NWB is unnecessary.

HDF5 SHA-256 and source NWB member CRC are verified against the corrected audit. Label correspondence, event times, original IDs, unit IDs and known recording coverage are rechecked. Feedback is used unchanged under the provider synchronization statement. Independent acquisition TTL evidence remains unavailable. Use the existing .venv or requirements.txt, with pytest for tests. Existing NumPy, pandas, SciPy, matplotlib, h5py and scikit-learn dependencies suffice. Metadata records package versions, input/code hashes, unit/trial IDs, absolute feedback anchors, timing and seeds.

## Earlier figure audit

The exact generator of results/full_dataset_corrected/pca/january20_trajectories.png is corrected_figures.trajectories(), called by corrected_report.publish() through scripts/20_corrected_population.py report. It reads the saved trajectories array and slices five navigation and six feedback positions. It does not display explained variance on its axes.

The images under results/full_dataset_corrected/presentation/pca/ are generated by presentation_figures.pca_figures(), called by scripts/22_presentation.py plot. It reads released per-recording spectra and summaries. Its subspace panel also requires pca/subspace_comparisons.csv, reproducibly calculated by presentation_analysis.pca_subspaces() from released model, feature, unit and behavioral files.

Both entry-point scripts and their plotting modules are tracked. The original plotting functions were independently executed with temporary save destinations, regenerating january20_trajectories, spectra, dimensionality and subspaces without touching the originals. legacy_reproduction.json records that audit. Their documented broad report commands additionally invoke non-PCA workflows, potentially requiring legacy results and temporal caches. To regenerate only the old PCA images, use these repository-root commands.

    PYTHONPATH=src .venv/bin/python -c 'from project_neuro.corrected_figures import trajectories; trajectories()'
    PYTHONPATH=src .venv/bin/python -c 'from project_neuro.presentation_analysis import pca_subspaces; from project_neuro.presentation_figures import pca_figures; pca_subspaces(); pca_figures()'

Those commands write to the old paths. This generator instead checks the existing PCA artifacts byte for byte and preserves them. prior_artifacts_verified.json records the comparison. Actual exported PNG pixels and manual PowerPoint edits cannot be certified without regenerating into those original paths. No PowerPoint file was supplied. Styling follows the requested white background, large typography, red/blue roles and solid/dashed outcomes.

Paths resolve from module locations, with explicit prespecified recording IDs. Raw input files are git-ignored external prerequisites. New script 24 and pca_presentation.py must be versioned with the repository for sharing; no commit or push was made. The generator depends on validated numerical inputs rather than stale plotting caches.

## Verification

Run the new tests and relevant existing regression tests.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_pca_presentation.py tests/test_corrected_population.py tests/test_presentation_analysis.py tests/test_temporal_tdr.py

The new tests check explained variance, unchanged fixed-basis trajectories, original IDs/labels, exact time-grid/count correspondence, figure metadata, deterministic resampling and fresh-directory reconstruction. tests.txt records the executed combined test result. new_tests.txt records the standalone redesign tests. In this checkout the combined run has two missing-legacy-artifact failures, one for each January 20 archived extraction in results/full_dataset_event_validation/. The new workflow reconstructs directly from the corrected release and raw spikes, so these legacy archives are not dependencies of script 24. Their assertions were preserved. No manual export editing is required.
