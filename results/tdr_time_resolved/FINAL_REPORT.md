# How ACC encoding geometry changes after feedback

**The post-feedback time course was completed.** Of the 47 recordings, 40 provided all nine jointly identifiable good + MUA fits, with 17 from Lalo and 23 from Offenbach. The first 600 ms reproduced every released primary fit (43) and good-only fit (39) on matched units and trials. Maximum angle discrepancy was 0°. The three-second physical-support intersection dropped 0 trials at most from these release comparisons. Losses of complete trajectories arose from window-specific QC. [Eligibility and design ranks](session_window_eligibility.csv) · [Replication checks](released_replication.csv)

### Geometry and stability

| subject | start_s | stop_s | actor_observer | actor_se | observer_se | delta | median_se_cosine | heldout_fixed_se_slope |
|---|---|---|---|---|---|---|---|---|
| Lalo | 0.000 | 0.600 | 71.899 | 38.862 | 51.663 | 12.058 | 1.000 | 0.452 |
| Lalo | 1.200 | 1.800 | 80.206 | 41.477 | 59.449 | 16.126 | 0.462 | 0.151 |
| Lalo | 2.400 | 3.000 | 80.812 | 46.228 | 65.199 | 14.826 | 0.447 | 0.046 |
| Offenbach | 0.000 | 0.600 | 80.983 | 31.375 | 66.989 | 33.107 | 1.000 | 0.337 |
| Offenbach | 1.200 | 1.800 | 93.336 | 41.763 | 72.513 | 24.104 | 0.420 | 0.041 |
| Offenbach | 2.400 | 3.000 | 80.038 | 38.414 | 64.099 | 23.425 | 0.362 | 0.029 |

The table gives median session estimates in degrees for the three angles and Δ. SE cosine is dimensionless. The last column is the median held-out change in initial-SE projection per unit increase in capped switch evidence, controlling acting choice. All nine windows appear in the [multi-session summary](multisession_summary.md).

Lalo's median actor–observer angle rose after feedback. Both outcome-to-SE angles ended farther apart from SE than at the start. Median Δ stayed positive and varied over time. Offenbach's median actor–observer angle approached 90° around the middle of the epoch. Actor–SE angles generally rose from their early values while observer–SE angles fluctuated. Median Δ was smaller in the last window than in the first. A positive Δ means the actor-outcome axis is closer to SE. A median difference of the two angle columns need not equal the median of the paired Δ values.

The signed cosine to the initial SE direction fell sharply over the first nonoverlapping windows and remained positive at the animal-median level. The late median cosine was 0.45 in Lalo and 0.36 in Offenbach. Substantial early orientation specificity coexisted with residual alignment. Held-out SE modulation along the fixed initial axis also weakened. Overlapping spike intervals inflate the similarity of neighboring windows, and weaker coefficients increase orientation noise. These data alone cannot distinguish a physiological rotation from estimation noise. [Refitted directions](time_resolved_angles.csv) · [SE stability and fixed-axis slopes](cross_temporal_stability.csv)

### How much temporal change is supported?

For the predefined last-minus-first Δ, the median paired change was **+4.0° in Lalo** and **-17.6° in Offenbach**. Joint token/duration adjustment gave +8.9° and -5.5°. Across primary fits, 13/43 first-window and 1/41 last-window Δ estimates met the joint held-out and bootstrap support rule. **0 of 41 matched recordings met that rule at both endpoints.** The observer-outcome direction was supported in 21/43 initial fits and 4/41 late fits. The decrease in held-out support limits claims about a reproducible late change in the angular contrast. The complete table gives primary, good-only, covariate-adjusted and raw-count comparisons. [Paired uncertainty](early_late.csv) · [Axis reliability](axis_reliability.csv)

There were 16 primary session/windows below 150 successful bootstrap draws. Full failure counts distinguish missing variation, sparse behavioral cells, design rank and coefficient identifiability. Pointwise intervals are provided for each angle and Δ, along with simultaneous within-session Δ bands where enough complete draws exist. Cohort bands show descriptive session quartiles. These are repeated recordings from two animals. [Bootstrap failures](bootstrap_failures.csv) · [Methods and reproduction](METHODS.md)

### Pre-choice activity

The NWB audit recovered simultaneous, contact-aligned activity for 40 recordings. The separately defined previous-role/previous-outcome model passed in 10 recordings (4 Lalo and 6 Offenbach). Its guarded windows end at least 300 ms before estimated contact and select slower choices. Current-trial roles and current outcomes were excluded from its predictors. Retrospectively trained SE projections are reported separately. Choice-contact semantics rely on source code, behavioral relative timing and spike fingerprints. Dedicated acquisition-clock contact markers would strengthen validation. [Pre-choice feasibility](prechoice_feasibility.md) · [Pre-choice figure](figures/prechoice/previous_outcome.svg)

### Figures for the presentation

1. Introduce independently estimated directions with the [three pairwise angle curves](figures/postfeedback/pairwise_angles.svg). Open markers flag estimates with limited support.
2. Use the [Δ trajectories and bootstrap intervals](figures/postfeedback/delta_timecourse.svg) and [SE stability curves](figures/postfeedback/se_stability.svg) to distinguish relative outcome geometry from preservation of the initial SE direction.
3. Show the [session-by-time heatmap](figures/postfeedback/delta_heatmap.svg) alongside the [fixed-cohort animal summaries](figures/postfeedback/animal_timecourses.svg). This makes the two-animal design and variability across recordings visible.
4. Close with the [paired early–late estimates and sensitivities](figures/postfeedback/early_late.svg). Keep the pre-choice history figure on a separate slide.

Every figure has an SVG and a 320 dpi PNG. [Pilot validation](pilot_validation.md)
