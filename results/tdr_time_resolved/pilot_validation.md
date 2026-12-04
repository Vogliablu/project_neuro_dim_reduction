# Four-session pilot validation

January 20 was selected in both animals. The additional sessions were the previously eligible TDR recordings with the most good + MUA units within each animal, selected before fitting any temporal model. Good + MUA is the primary population. Each recording contributed nine windows under both quality selections.

| session | window_fits | first_window_max_error_deg | min_bootstrap_valid | max_bootstrap_valid | trials | units | supported_delta_windows | late_minus_early | low | high | good_only_change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sub-Lalo_ses-20230120 | 18 | 0.000 | 200 | 200 | 485 | 17 | 0 | 4.568 | -39.944 | 32.383 | 2.021 |
| sub-Offenbach_ses-20230120 | 18 | 0.000 | 200 | 200 | 485 | 14 | 0 | 35.112 | -28.645 | 59.563 | 19.695 |
| sub-Lalo_ses-20230209 | 18 | 0.000 | 192 | 200 | 896 | 96 | 0 | 3.386 | -8.662 | 13.642 | 4.440 |
| sub-Offenbach_ses-20230215 | 18 | 0.000 | 200 | 200 | 1068 | 116 | 0 | -2.214 | -12.817 | 13.729 | 28.183 |

Exact counts in each initial window agreed with the released feature archive, including trial order and unit IDs. For both quality selections all signed first-window axes and angles reproduced on the released rows. All nine direct counts agreed with disjoint-bin sums. The bootstrap weights were shared across times and axes. Literal trial replication agreed with the sufficient-statistic OLS and separate QR implementation to 10⁻⁸ for the first valid draw of every pilot window. The table gives bootstrap validity across both populations and all times. The endpoint contrast and intervals use primary units. The final column repeats the contrast using good units only.

The gate required all four recordings to have replicated baseline fits for both populations, successful nine-window coverage across the pilot, finite paired Δ identities and at least one valid bootstrap fit at each released pilot estimate. Weak held-out encoding flags qualify interpretation and were never used to select recordings for cohort execution. [Pilot numerical checks](pilot_checks.csv) · [Per-axis held-out strengths](axis_reliability.csv)

Pre-choice feasibility was also piloted on these dates before extension. The January 20 Offenbach prior-history model met the cell gates. The other three recordings had recoverable activity and insufficient previous-history cell counts. [Pre-choice audit](prechoice_feasibility.md)
