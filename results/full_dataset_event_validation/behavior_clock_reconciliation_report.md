# Behavioral CSV clock reconciliation

All 47 recordings have a unique date-matched social-task CSV. Trial numbers are unique and match the NWB sequence, HDF5 IDs match NWB IDs, and CSV trial_idx equals NWB ID for every recording. Matching uses trial number and checks player, reward, both agent choices and touched polls. All 47 passed. See behavior_clock_matches.csv for identities, reference epochs, recording bounds and direct NWB/CSV start differences.

The CSV trial_start_time and navigation_init_time are Unix-scale seconds. navigation_end_time and reward_time have trial-relative magnitudes. Their sum with trial_start_time gives the absolute behavioral event used in the comparison. Across all 47 recordings reward_time equals navigation_end_time on every trial. trial_duration exceeds reward_time by a median approximately 1 s. navigation_init_idx / 60 approximates navigation_init_time minus trial_start_time, with session medians 1.18–1.43 ms and observed extremes -2.23 to 168.23 ms. This supports a nominal 60 Hz frame index, with outliers and frame convention requiring source confirmation. reaction_time is a two-agent trial-relative quantity by its source definition. date_time is a local calendar string, trial_idx and trial_num are indices. Other timing fields require acquisition/source-code verification before use.

behavior_clock_diagnostics.csv contains all trials aggregated by session, event and reference interpretation. Differences are HDF5 event minus behavioral event after subtracting the reference epoch. It reports min, 5th percentile, median, 95th percentile, max, linear drift in ms/hour, residual median absolute deviation, maximum absolute residual and count of residuals over 100 ms. A linear fit describes differences and is not an accepted correction. Outliers can reflect event definitions as well as clock behavior.

| Date | HDF5 minus CSV navigation onset, declared reference median (s) | New York local reference median (s) | Interpretation |
| --- | ---: | ---: | --- |
| 2022-12-20 | -0.266 | -0.266 | Small offset plus trial-dependent feedback discrepancies. |
| 2022-12-23 | 0.308 | 0.308 | Small offset. Recording coverage remains unknown. |
| 2023-01-20 | -0.081 | -0.081 | Small offset. |
| 2023-02-28 | 427.786 | 427.786 | Large shared origin difference across both animals. |
| 2023-03-15 | 3599.631 | -0.369 | The one-hour component agrees with the Eastern daylight-saving offset. |
| 2023-03-17 | 3600.408 | 0.408 | The one-hour component agrees with the Eastern daylight-saving offset. |

For February 28 the CSV first trial starts at Unix 1677612067.505448, while the declared reference is 2023-02-28 14:20:01 -05:00. HDF5 navigation starts approximately 429.5 seconds after the reference-adjusted NWB trial start. Both animals share this shift and the HDF5 recording bounds begin at zero. The behavioral file and supplied HDF5 cannot establish which recording-start or reference epoch accounts for the difference. Independent acquisition start and matched sync events are needed. January 25 and Offenbach January 13 exhibit onset difference slopes of approximately +233 and +231 ms/hour respectively, so a single constant offset is insufficient to characterize those sequences.

NWB trial-start conventions differ between files. The seven original failures contain epoch-sized NWB trial starts matching the behavioral clock, while many other NWBs contain relative trial starts. The previous clock_differences.csv retains event-versus-trial-bound diagnostics before and after declared-epoch subtraction. A New York reinterpretation removes a one-hour metadata discrepancy in March, but independent spike-clock alignment and physical event timing remain unverified. The local Lalo February 16 ElectricalSeriesVP confirms the reported recording extent only. Behavioral agreement is not independent TTL verification.

The earlier Offenbach December 20 check used 814 trials because the pilot selected complete joint choice/feedback trials under its 90% column-coverage rule. Its 1,628 event checks cover two epochs for those 814 retained rows. The new HDF5 and CSV contain all 1,009 original trials. This is a cohort-selection difference, not a mismatch in trial identities. The earlier feedback bounds contain 493 of those 814 HDF5 feedback timestamps.

To adjudicate the remaining offsets, request original acquisition-clock navigation-on, navigation-off and feedback TTL sample indices, trial IDs and clock synchronization anchors, display-lag convention, recording start and gaps, and timestamp origin/timezone provenance. Offenbach December 23 additionally needs recording bounds. The timezone reinterpretation and fitted drift are diagnostics only. No corrections were applied.
