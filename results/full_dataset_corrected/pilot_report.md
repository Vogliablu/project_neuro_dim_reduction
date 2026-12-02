# Four-recording pilot

The January 20 recordings provide matched behavioral chronology in two independent neural populations. Lalo February 28 and Offenbach March 17 were chosen by date and animal before any neural fitting. Good + MUA is the primary population throughout and good-only is a prespecified sensitivity.

| session | dpca | pca | tdr | participation_ratio | template_r2 | delta_degrees |
|---|---|---|---|---|---|---|
| sub-Lalo_ses-20230120 | eligible | eligible | eligible | 16.343 | 0.174 | 21.425 |
| sub-Lalo_ses-20230228 | excluded | excluded | eligible | — | — | -1.610 |
| sub-Offenbach_ses-20230120 | excluded | eligible | eligible | 12.595 | — | 2.568 |
| sub-Offenbach_ses-20230317 | excluded | excluded | eligible | — | — | 47.730 |

| session | n_base_trials | actor_outcome__observer_outcome | actor_outcome__switch_evidence | observer_outcome__switch_evidence | delta_degrees | delta_ci_low | delta_ci_high |
|---|---|---|---|---|---|---|---|
| sub-Lalo_ses-20230120 | 485 | 70.616 | 27.319 | 48.744 | 21.425 | -2.432 | 40.832 |
| sub-Offenbach_ses-20230120 | 485 | 77.507 | 45.615 | 48.183 | 2.568 | -16.673 | 48.275 |
| sub-Lalo_ses-20230228 | 1141 | 53.217 | 38.862 | 37.251 | -1.610 | -12.470 | 16.003 |
| sub-Offenbach_ses-20230317 | 837 | 80.983 | 29.688 | 77.418 | 47.730 | 4.232 | 61.377 |

The archived January 20 event extractions also reproduce exactly by trial ID, unit ID, role, outcome and every spike count for both unit selections. Both January 20 recordings contributed 452 joint navigation/feedback trials for PCA and 485 feedback trials for dPCA/TDR input. Shared trial chronology reverses the actor role across the two animals. This makes the pair useful for checking labels. Each session has its own units, normalization and axes.

The pilot validated the numerical workflow and identified local exclusions. Lalo January 20 passed all three methods. Offenbach January 20 dPCA encountered constant unit 42 in an inner training fold. Lalo February 28 and Offenbach March 17 each had training-constant units in PCA and dPCA. Their TDR full fits passed. No unit was dropped to rescue these fits. Successful outputs reproduce from their source features, including the complete PCA variance spectrum, dPCA variance partition, TDR dot products and paired Δ angles. The pilot gate accepted identified, reproducible local exclusions and required a successful numerical example of each method before extending it. [Pilot checks](pilot_checks.csv) · [Trial counts and exact local exclusions](pilot_eligibility.csv)

Forecasts were possible on the two January 20 recordings. For Lalo February 28 and Offenbach March 17 the epoch-sized NWB bounds prevented certification that a 600 ms response predated the next choice. TDR's retrospective switch-distance target remained available. The sign of a fitted angle or a held-out score was never an eligibility condition.
