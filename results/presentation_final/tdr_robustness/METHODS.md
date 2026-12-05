# Model definitions and limits

## Forecast time and labels

Forecast at current corrected feedback +600 ms. Eligible trials require the released forecast_eligible gate, which certifies that the response ends within the comparable NWB trial interval and before the next trial starts. Seven epoch-conflict sessions cannot certify that extra gate. Duration is excluded because trial termination occurs after this forecast. Tokens are counted during navigation before feedback; current role, outcome and both choices are already observed. Previous one/two rewards and preceding recorded choice use strictly earlier original rows. Original row/1000 controls slow order drift. No future endpoint or distance is a logistic covariate.

The verified binary target is recorded_choice[t+1] != actor_choice[t]. This actor-referenced switch differs from a change relative to the recorded animal's own preceding choice on incongruent observer trials. The terminal target stays unknown.

Training the historical SE axis uses the unchanged retrospective capped-distance regression, reconstructed inside the completed training prefix and censored at its end. Thus later choices may label earlier completed training trials only when both are in the historical prefix. At inference, a new projection uses current spikes and fixed historical coefficients. No future evaluation choice constructs a predictor.

## Nested chronology

Five outer test blocks preserve original trial chronology. Training uses only rows at least five original trials before the first test row. The first block therefore has no training. Behavior history features may use earlier observed test-period choices/outcomes when they precede the current forecast, as in an online readout. Evaluation targets can use the next behavior row beyond the final neural test row; training labels require their next-choice witness to remain strictly inside the historical prefix. This differs from the released phase-local censoring of test-block endpoints. Source neural time support is checked for overlap. Within each outer training prefix, five further forward splits produce cross-fitted SE projections. Each inner axis uses only earlier trials, training normalization and partition-local switch labels. Axis fitting retains all original TDR cell-count, rank and constant-feature requirements. Full populations remain fixed.

The readout uses only historical rows receiving valid inner out-of-fold SE projections and known labels before the outer training cutoff. Require at least 60 such rows with ten observations of both switch classes. Model A uses current role, reward, recorded choice, acting choice, tokens, previous reward, reward two rows back, previous recorded choice and row order. Exact constant/collinear baseline columns are removed deterministically on training data with an intercept retained. Retained fields and ranks are logged. Model B adds SE and, if all four role × class cells have at least ten training rows, centered-role × SE. A nonidentifiable augmented design is excluded.

Standardization and L2 logistic coefficients fit training observations only. C is selected separately for A/B from .01,.1,1,10 by log loss on the last 30% of cross-fitted historical readout rows, training on the earlier 70% with a five-row purge. Then each model refits on all cross-fitted readout rows. The outer test projection uses an axis estimated from all earlier outer training trials. Inner-fold and outer-axis estimates may have different noise and scales; this honest cross-fitting distribution change is a limitation. Fixed-C sensitivity evaluates every grid value on the same train/test observations and is descriptive.

## Uncertainty and calibration

Held-out probabilities are pooled within each recording. AUC requires both held-out classes; log loss remains defined for a one-class test fold. Baseline-minus-augmented log loss is positive for improvement. Augmented-minus-baseline AUC is positive for improvement. Class counts, Brier scores and five probability-bin calibration diagnostics are retained.

Two hundred paired resamples redraw ten-original-trial blocks of held-out predictions and recompute AUC/log loss for identical cases. These intervals condition on the fitted models, and exclude training/axis uncertainty. Coefficient intervals redraw ten-original-trial blocks of the last training fit and refit its readout 200 times, conditional on the cross-fitted predictor values and selected C. Regularization introduces shrinkage; these are descriptive conditional intervals, not confirmatory coefficient tests. No multiple-time or cross-recording significance claim is made. Seeds start at 2026. There are two biological subjects.

## Geometry reuse

The original static paired bootstrap compares both angles from the identical fitted model and resampled population vector. No logistic model tests continuous angles. Full geometry point estimates and intervals are copied from the corrected release and matched by recording, population and variant. Population sensitivity distinguishes good-only and good+MUA unit selections. All released source fits and earlier reports are preserved.

Inputs are corrected multisession/session_angles.csv; tdr/session_results.csv; per-recording validation/features.npz, behavior.csv.gz, units.csv; per-recording tdr/good_mua/model.npz and forecasts.csv when comparing previous probabilities. The released features encode source-spike feedback counts, original rows and activity masks. No synthetic data enter results. No team PowerPoint file was supplied.
