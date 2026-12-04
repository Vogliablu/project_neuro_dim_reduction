# Multi-session summary

| population | subject | inventory | any_window | all_nine |
|---|---|---|---|---|
| good | Lalo | 19 | 18 | 17 |
| good | Offenbach | 28 | 21 | 20 |
| good_mua | Lalo | 19 | 19 | 17 |
| good_mua | Offenbach | 28 | 24 | 23 |

The primary nine-window panels use a fixed set of recordings at every time, so changes in their medians cannot arise from sessions entering or leaving a bin. Angle and Δ medians are computed separately. Paired early–late analyses can also use a recording with valid endpoints and a missing middle window. Each recording keeps its own neurons and geometry. Two animals contributed data, with shared behavior on some dates.

| subject | start_s | stop_s | sessions | actor_observer | actor_se | observer_se | delta | median_se_cosine | joint_support |
|---|---|---|---|---|---|---|---|---|---|
| Lalo | 0.000 | 0.600 | 17 | 71.899 | 38.862 | 51.663 | 12.058 | 1.000 | 8 |
| Lalo | 0.300 | 0.900 | 17 | 77.261 | 40.056 | 55.920 | 16.538 | 0.821 | 9 |
| Lalo | 0.600 | 1.200 | 17 | 83.012 | 38.955 | 59.227 | 20.245 | 0.578 | 5 |
| Lalo | 0.900 | 1.500 | 17 | 79.539 | 41.360 | 63.657 | 22.297 | 0.542 | 3 |
| Lalo | 1.200 | 1.800 | 17 | 80.206 | 41.477 | 59.449 | 16.126 | 0.462 | 2 |
| Lalo | 1.500 | 2.100 | 17 | 82.821 | 40.988 | 62.093 | 16.816 | 0.413 | 2 |
| Lalo | 1.800 | 2.400 | 17 | 81.462 | 42.246 | 64.402 | 21.654 | 0.440 | 3 |
| Lalo | 2.100 | 2.700 | 17 | 78.311 | 43.432 | 65.828 | 12.573 | 0.432 | 1 |
| Lalo | 2.400 | 3.000 | 17 | 80.812 | 46.228 | 65.199 | 14.826 | 0.447 | 0 |
| Offenbach | 0.000 | 0.600 | 23 | 80.983 | 31.375 | 66.989 | 33.107 | 1.000 | 4 |
| Offenbach | 0.300 | 0.900 | 23 | 85.826 | 34.405 | 70.650 | 36.892 | 0.864 | 5 |
| Offenbach | 0.600 | 1.200 | 23 | 86.677 | 37.124 | 70.347 | 39.363 | 0.642 | 5 |
| Offenbach | 0.900 | 1.500 | 23 | 87.316 | 38.969 | 77.588 | 25.690 | 0.495 | 5 |
| Offenbach | 1.200 | 1.800 | 23 | 93.336 | 41.763 | 72.513 | 24.104 | 0.420 | 2 |
| Offenbach | 1.500 | 2.100 | 23 | 87.574 | 45.368 | 65.794 | 19.231 | 0.453 | 1 |
| Offenbach | 1.800 | 2.400 | 23 | 80.082 | 45.029 | 67.491 | 23.331 | 0.449 | 1 |
| Offenbach | 2.100 | 2.700 | 23 | 78.849 | 44.310 | 60.980 | 20.201 | 0.373 | 2 |
| Offenbach | 2.400 | 3.000 | 23 | 80.038 | 38.414 | 64.099 | 23.425 | 0.362 | 1 |

## Paired final minus initial Δ, in degrees

| subject | paired | median_change | median_adjusted | median_unscaled | interval_above_zero | interval_below_zero | both_endpoints_supported | good_only_n | good_only_change |
|---|---|---|---|---|---|---|---|---|---|
| Lalo | 18 | 3.977 | 8.907 | -3.459 | 0 | 1 | 0 | 18 | 3.230 |
| Offenbach | 23 | -17.650 | -5.456 | -17.273 | 1 | 5 | 0 | 21 | -25.840 |

Intervals are conditional within-recording bootstrap intervals. Counts of intervals entirely on one side of zero summarize nominal coverage and do not adjust for the number of sessions. Neither those counts nor the session medians establish an animal-population effect. Positive values in this table mean an increase in Δ over time. The good-only medians use the eligible good-only recordings, including when eligibility differs from good + MUA. The plot overlays the matched estimates per recording. [Paired estimates](early_late.csv) · [All nine-window summaries](animal_timecourses.csv)

## Generalization of the targeted directions

| window | axis | supported | fitted |
|---|---|---|---|
| 0 | actor_outcome | 34 | 43 |
| 0 | observer_outcome | 21 | 43 |
| 0 | switch_evidence | 24 | 43 |
| 8 | actor_outcome | 22 | 41 |
| 8 | observer_outcome | 4 | 41 |
| 8 | switch_evidence | 14 | 41 |

Held-out support requires incremental neural encoding above an acting-choice baseline across chronological blocks. The observer-outcome direction has the largest loss of support at the end of the epoch. A nonzero point estimate remains possible for a noisy coefficient. First-window cosines equal one by construction. Later SE cosine summarizes geometry in a fixed metric. The held-out projection slopes in the final report show how much SE-related modulation remains along the independently fitted initial axis. [Support by animal and window](reliability_by_animal.csv)
