# dPCA presentation figure

Regenerate from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/25_dpca_presentation.py

The main figure has two large panels. The left compares Actor and Observer after an equal average over rewarded and unrewarded condition means. The right compares Reward and No reward after an equal average over actor and observer condition means. Both use the first released component for the respective marginalization, with arbitrary units. The curves describe population projections rather than individual-neuron firing rates.

## Exact calculation and weighting

The released tensor is neuron × role × outcome × time, with actor then observer and reward then no reward. It contains condition means of single-trial rates standardized with the released per-neuron mean and SD across trials and time. The source model has 17 good + MUA units and 485 original feedback trials. Cell counts are [[173,77],[161,74]]. Means within cells use all eligible trials. Factorial averaging gives each cell equal weight regardless of its trial count.

DemixedPCA.transform applies each stored decoder to the FULL centered tensor. Its saved role and outcome arrays are therefore full-condition decoder projections. A component name describes its fitted target marginalization, and does not guarantee perfect demixing of its scores. We reconstruct those arrays from the decoder and centered tensor and check exact numerical agreement. Then role[0].mean(axis=1) gives two outcome-averaged role curves. outcome[0].mean(axis=0) gives two role-averaged outcome curves. By linearity these also match applying the original decoders to the corresponding factor-averaged centered tensors. The trial tensor is independently reconstructed from saved feedback counts, original labels, trial rows, unit IDs and the released normalization.

The repository's marginalize function is equal-cell functional ANOVA with seven main/interaction terms plus a grand mean. Averaging over outcomes cancels all outcome-containing contrasts in the role projection. Shared time effects and role × time terms can remain, as well as the role term and grand mean. Similarly, role averaging removes role-containing contrasts in the outcome projection, but shared time and outcome × time can remain. Thus the two-curve figure is an averaged view of the released projections, rather than a projection of only the isolated pure main-effect tensor. A pure role or outcome marginal alone would be time independent under this convention. projected_score_marginalizations.csv quantifies the factorial content of the original full scores. No extra centering or leakage subtraction was introduced for appearance.

All components retain their released signs. The existing solver makes the largest-absolute encoder coefficient positive and applies the same orientation to its decoder. The joint sign of encoder/decoder is mathematically arbitrary. Positive plotted score does not intrinsically mean more actor activity, more reward, or higher firing rate.

## Timing and interpretation

Six original disjoint 100 ms feedback bins are preserved, with centers 50, 150, 250, 350, 450 and 550 ms and support [0,600) ms. Dots show the exact six estimates. Straight connecting segments are visual guides. There is no resampling, smoothing, intermediate estimate or uncertainty band.

The example is descriptive. It shows role- and outcome-associated differences in this fixed recording. Its held-out template R² is 0.174. The primary released cohort has nine eligible recordings, with median held-out template R² of 0.111 in Lalo and 0.078 in Offenbach. These modest generalization scores limit conclusions beyond the observed means. Neither apparent separation nor a demixed axis establishes causality.

Marginalization variance measures equal-cell condition-mean factorial energy. It has a different definition from PCA explained single-trial variance, fitted-component reconstruction energy, and held-out template R². No PCA variance percentages are attached to these component curves.

## Supplementary material

supplementary_outcome_time shows all four condition projections on the first released outcome × time decoder. Its target is a time-dependent outcome pattern. As with the main projections, the actual score can contain contributions from other terms. It retains source signs and all condition identities.

The existing full variance partition and validation figure remains available, unchanged, at results/full_dataset_corrected/presentation/dpca/variance_and_validation.svg and .png. It is supplementary context for this simpler main slide.

## Inputs, metadata and tests

Required repository-relative inputs are model.npz and summary.csv under results/full_dataset_corrected/dpca/sub-Lalo_ses-20230120/good_mua/, the cohort session_results.csv, and features.npz, units.csv and behavior.csv.gz under the matching corrected validation directory. Raw archives and older plotting caches are unnecessary. Existing numpy, pandas, matplotlib and the repository's dPCA code suffice.

Each SVG and 300 dpi 4800 × 2700 PNG has a matching JSON with input/code/data hashes, package versions, timing, labels, cell counts, trial rows, unit IDs and sign conventions. main_scores.csv supplies exactly the plotted values; full_condition_scores.csv preserves the contributing projections. The prior-artifact hash manifest verifies that released fits and older figures did not change. No fit, component reorientation or source-data modification occurs.

Run tests with:

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_dpca_presentation.py tests/test_dpca.py

The figure follows the requested white background and readable slide styling. No team PowerPoint file was available. tests.txt records the actual test outcome, including legacy artifact prerequisites when absent.
