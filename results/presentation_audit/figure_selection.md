# Figure selection

Main presentation sources, with essential caveats

- ../full_dataset_corrected/presentation/pca/spectra.svg and dimensionality.svg show standardized single-trial covariance, including counting noise. Component-index contributors are shown.
- ../full_dataset_corrected/presentation/dpca/variance_and_validation.svg shows nine eligible good + MUA recordings. Marginalization shares describe condition means. Held-out template performance is modest.
- ../full_dataset_corrected/presentation/tdr_static/angles.svg shows descriptive signed-axis angles from released static fits.
- validated_temporal_summary.svg uses the validated nine-window schedule, one complete cohort per animal, session quartiles and explicit support counts.
- paired_early_late.svg uses matched recording differences and within-recording bootstrap intervals. No endpoint pair passes the joint support rule.

Supplementary sources

- ../full_dataset_corrected/presentation/tdr_temporal/feedback_angles.svg contains dense descriptive fits with changing per-window contributors. Added times lack the original held-out support diagnostic.
- Prefeedback curves use eventual reward and retrospective distance labels on navigation-supported activity. They cannot establish information available before feedback.
- Next-choice curves use the preceding trial's labels and contact fingerprints. Only three Offenbach recordings contribute and global choice-audit eligibility must be respected. This supports no cross-animal generalization.
- Existing three-dimensional snapshots and animations are supplementary SVD projections. They retain about 50–57% of vector energy. Read full-space numerical angles separately. Fixed bases prevent display-induced frame rotation but do not preserve pairwise angles.
- Held-out evidence slope plots measure post-feedback trajectory modulation conditional on fixed training axes and selected confounds. Their conditional intervals exclude projection-axis uncertainty. They do not establish causal accumulation or a line attractor.

Released figures remain in their original paths. Main figures regenerated for this audit are contained here in SVG, PDF and 300 dpi PNG.
