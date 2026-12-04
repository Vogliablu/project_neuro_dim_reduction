# Temporal consistency

The 300 ms-step analysis is implemented in temporal_tdr.py and temporal_fit.py. The newer presentation_analysis.windows defaults to width .6 and step .1. fit_recording counts exact source spikes and independently refits all three regressions per window. Feedback starts are 0 through 2.4 s. Half-open stop times are start + .6 s. The same units and trial intersection enter all windows of an epoch, and scaling is fixed to its matched 0–600 ms feedback response.

All 82 comparable session/population archives have identical trial and unit identities. Maximum shared-window axis discrepancy is 6.55e-14. Maximum full-bootstrap angle discrepancy is 0 degrees. These checks include NaN failure patterns. Dense-only counts use the same direct spike-counting function and were tested at event boundaries. The 300 ms subset is numerically validated. New times share the same OLS, choice regressor and per-regression positive-diagonal QR, and 200 episode draws. They lack the original held-out encoding score at added times. Chronological split-half cosine is a different diagnostic. Main figures therefore use the validated schedule.

subject,population,units,paired_recordings,median_paired_change,matched_endpoint_median_difference,available_early,available_late,available_endpoint_median_difference,dense_available_endpoint_median_difference
Lalo,good_mua,degrees,18,3.977273263011133,2.469601164507944,19,18,2.731733196192547,2.731733196192497
Offenbach,good_mua,degrees,23,-17.649922101170098,-9.682286679867921,24,23,-12.453513532950154,-12.453513532950147


The paired median is the median of each recording's late Δ minus its own early Δ, on good + MUA units. It gives +4.0° in 18 Lalo recordings and −17.6° in 23 Offenbach recordings. The approximately +2.8°/−12.5° alternative is the difference of available endpoint medians, with different endpoint sample sizes. Even a matched-cohort difference of medians can differ from a median of differences. Neither alternate summary replaces the paired estimand.

window,fits,joint_supported
0,43,13
1,42,15
2,41,10
3,42,8
4,42,4
5,42,3
6,42,4
7,42,3
8,41,1


The validated support rule requires at least three held-out folds, positive pooled incremental encoding gain, more than half of folds with positive gain, and at least 150 successful joint bootstrap draws. It supports 13/43 initial fits, 1/41 late fits and 0/41 endpoint pairs. Session quartiles describe across-recording variability. Bootstrap intervals describe conditional within-recording uncertainty. Overlapping windows are dependent. No multiple-time significance claim is made.
