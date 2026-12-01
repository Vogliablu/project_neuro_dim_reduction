# Event windows and statistical validation

The extraction uses each trial's supplied navigation onset and derived feedback timestamp on the spike clock. All intervals include the left edge and exclude the right edge. Raw NWB spikes allow exact physical edges despite the varying phase of the stored navigation-aligned grid.

| Analysis | Proposed physical support | Feature and eligibility |
| --- | --- | --- |
| Navigation PCA | First 500 ms after navigation onset | Five disjoint 100 ms counts, convertible to Hz by multiplying by 10. Require the entire interval to finish by both navigation offset and feedback. Short trials retain their place in the behavioral sequence. |
| Feedback PCA | First 600 ms after feedback | Six disjoint 100 ms bins. For joint PCA across epochs intersect original trial IDs first and specify trial and epoch weighting. |
| Feedback dPCA | Same six feedback bins | Four actor/observer × reward/no-reward means, each with equal weight. Pilot archives include equal-weight cell means in Hz with dimensions role, outcome, time, unit. Role order is observer then actor, outcome order is no reward then reward. Recompute means within each training fold. |
| Descriptive TDR | First 600 ms after feedback | One direct raw-spike count per neuron and trial. Six disjoint feedback counts reproduce it exactly. Adjacent stored 100 ms windows share 90% of their time support and can count a single spike up to ten times. |

Each interval must fit the supplied observation segment, reported recording bounds and available NWB trial bounds. Use the earlier available upper bound from trial stop or next start. Missing both leaves a window uncertified. All comparisons use original timestamps. The prior exhaustive activity audit found every bin valid for every unit in the 46 sessions with reported coverage. The extraction uses that audited property. Unverified clocks and unknown recording coverage remain explicit.

The eligibility table gives all marginal support counts, their intersection (candidate trials), candidate units with support, fractions of trials with recording coverage and complete support, and all four condition counts for each unit set. Balanced trial capacity is four times the smallest cell count. Equal-weight condition means use all eligible trials. Released counts additionally require independent event verification. Unit count alone cannot establish nonconstant features, model rank or adequate regression cell sizes. [Session window eligibility](session_window_eligibility.csv)

## Cross-validation and prospective use

Five chronological held-out blocks use original NWB rows. Every feature, bin, unit and epoch of a trial inherits one fold. Five neighboring behavioral rows on either side of test blocks are purged, following the existing TDR protocol. We checked for shared trial IDs and physical train/test overlap both within each window and across the conservative interval from navigation onset to feedback +600 ms. Fold checks apply to candidate windows. [Fold checks](fold_checks.csv)

A five-row purge alone cannot isolate long switch episodes. Within each phase the existing future_switch_targets function rebuilds transitions and censors distances with no observable endpoint. We checked every retained target's dependency through its endpoint. Apply the same masks to prior rewards and history anchors before fitting. Use whole contiguous episodes or temporal blocks for uncertainty within a session. Keep original behavioral chronology through neural exclusions.

Fit PCA centering, scaling and loadings on training trials for held-out evaluation. Existing nested dPCA validation fits normalization, condition means, regularization and encoders within training partitions. Check representation of all four cells in inner and outer folds. For TDR, estimate normalization, coefficient axes and predictive readouts on training trials only. The pilot cell means are descriptive.

Future switch distance, capped negative distance, next-switch flags and episode endpoints depend on later choices. They are descriptive encoding targets or held-out outcomes. For prospective next-choice prediction, set a forecast time such as feedback +600 ms and verify it precedes the next choice. Restrict covariates to those observed by that time. In particular, final trial duration and captured-token totals require availability checks. Current choice, reward and post-feedback spikes become available at different times. A neural switch-evidence projection requires a training-only axis. Censor future labels independently on either side of a split.

Compute neural features and models separately by session. Sessions are repeated recordings nested within Lalo and Offenbach, and some dates contain the same behavioral sequence for both animals. Preserve date pairing for comparisons, summarize within animal and condition inference on the two animals.
