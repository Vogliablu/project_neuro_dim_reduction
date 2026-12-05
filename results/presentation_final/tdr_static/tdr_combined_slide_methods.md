# Final combined static TDR slide

Regenerate the single 16:9 slide from the repository root.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/30_tdr_combined_slide.py

The left diagrams use Lalo's identical set of 19 primary eligible good + MUA recordings. Median Actor–SE is 38.861638713061°, and median Observer–SE is 51.663259809821°. Their difference is 12.801621096759°. Separately, the median recording-paired contrast is 11.534210359631°. The two statistics have different definitions. The diagrams show the former two medians rounded to one decimal. Each pair uses its own Euclidean plane with equal coordinate scale, a unit-length arrow per direction and an exact arc. They represent cohort-summary angle values rather than one jointly recorded population. No neuron vectors are combined across recordings.

The right graphs preserve all 43 matched recording pairs, grouped into Lalo and Offenbach, on a common [0,130] degree axis with zero retained. Every line joins two angles from the same original recording. The paired contrast is Observer–SE minus Actor–SE before computing its within-animal median. tdr_combined_slide_recordings.csv and summary.csv preserve every displayed value at source precision. tdr_combined_slide.json lists the exact cohorts, source files, model hashes, code hashes and rounding.

## Statistical annotation

There are 40/43 positive point contrasts. The released original paired-bootstrap intervals lie wholly above zero in 26/43 recordings; after token/duration adjustment, 14/43 do so. “Unadjusted” and “adjusted” refer to behavioral covariates, not multiplicity correction. These are conditional within-recording percentile intervals from paired episode-cluster resamples. Neither interval set corrects for testing many recordings. Valid bootstrap draw counts vary, and some have fewer than 150 of 200 valid draws. The support count includes those intervals to reproduce the released descriptive count.

The released fraction_gt_zero is a bootstrap fraction, not a calibrated p-value against a null sampling distribution. Exploratory one-sided directional sign tests exist in tdr_robustness/geometry_summary.csv. They assume independent exchangeable session signs within an animal, an assumption repeated recordings cannot establish. They are aggregate tests, not per-recording p-values. They do not justify stars on individual pairs or an overall ***. Thus this slide uses no significance stars. There are two biological subjects. Angular alignment and positive point estimates do not demonstrate causal integration, an evidence-accumulation rate or generalization across animals.

## Inputs and preservation

The generator reuses tdr_presentation.inputs(), which checks the eligible cohort, all archived original-space axis angles, primary interval tables and saved unit/trial counts. It requires corrected tdr/session_results.csv, session_eligibility.csv, multisession/session_angles.csv and per-recording good_mua model.npz, angles.csv and bootstrap.csv.gz. No raw archive, PNG screenshot or refitting is needed. The default output directory is results/presentation_final/tdr_static/. Files with the tdr_combined_slide prefix are new; previous plots, fits and notes are preserved and hash-checked. The earlier cohort diagrams and inference source remain unchanged.

Tests are in tests/test_tdr_combined_slide.py. Results of the executed tests are in tdr_combined_slide_tests.txt. No screenshot or team PowerPoint file was attached, so the figure follows the supplied 53%-left / stacked-right layout and color specification directly.
