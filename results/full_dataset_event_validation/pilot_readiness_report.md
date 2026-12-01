# Pilot extraction and analysis readiness

The January 20, 2023 recordings passed the original identity, count, coverage and available event-bound checks in each animal. They share a behavioral sequence and have distinct simultaneous neural populations. We extracted candidate features from raw NWB spike trains on both original event clocks. Independent stimulus/TTL confirmation remains outstanding.

| Recording | Good / good + MUA units | Complete 500 ms navigation trials | Complete 600 ms feedback trials | Spikes in feedback intervals, good / good + MUA |
| --- | --- | ---: | ---: | ---: |
| Lalo 2023-01-20 | 11 / 17 | 452 / 486 | 485 / 486 | 12,286 / 17,222 |
| Offenbach 2023-01-20 | 3 / 14 | 452 / 486 | 485 / 486 | 2,219 / 8,390 |

The navigation cohort requires 500 ms of uninterrupted navigation before either navigation offset or feedback. Both recordings lack an upper behavioral bound for the terminal trial. For Lalo the feedback cells contain 173 actor rewards, 77 actor no-rewards, 161 observer rewards and 74 observer no-rewards. Offenbach reverses the roles. Four equal-sized cells could use 296 trials per recording. The pilot dPCA inputs instead retain 485 trials and weight the four cell means equally.

The NPZ files listed in [pilot extraction](pilot_extraction.csv) contain the actual trial-by-bin-by-unit counts, original IDs, unit quality, role, reward, absolute event anchor and relative bin edges. The dPCA files also include the four cell means. Checks on the saved arrays confirmed that adding MUA preserves every good-unit count and trial ID, every TDR count equals the sum of the six independently extracted disjoint feedback bins, and all four equal-weight means reproduce from the individual trials.

## Which sessions can proceed

- **Window extraction and design checks.** All 39 sessions passing the original available checks have candidates for each window with good + MUA. Thirty-eight have good-only candidates. Offenbach 2023-01-25 contains zero good units. Across recordings, navigation PCA has 34,690 candidate trial rows with good units and 35,173 with good + MUA. Feedback PCA, dPCA and TDR each have 36,849 and 37,362 respectively. These totals include repeated behavioral sequences across animals. [Per-session eligibility and condition counts](session_window_eligibility.csv)
- **Clock reconciliation.** Both animals on 2023-02-28, 2023-03-15 and 2023-03-17, and Offenbach on 2022-12-20, require reconciliation of epoch-sized NWB bounds with the local spike clock. Feedback intervals from earlier pilots provide partial evidence for two recordings. Their coverage, disagreements and source provenance are in the [clock report](clock_alignment_report.md).
- **Recording coverage.** Offenbach 2022-12-23 needs recording start/end and gaps before any of its windows have confirmed recording support. The other 46 recordings have supplier-reported coverage. Lalo 2023-02-16 also has locally corroborated acquisition bounds.
- **Event-locked inference.** All 47 await verification of the physical event used by the intended analysis. Navigation PCA needs navigation onset and a defensible navigation endpoint. Feedback PCA, dPCA and TDR need the feedback/display timestamp in acquisition time. Obtain the provider's trial-ID-keyed stimulus and TTL ledger, clock mapping, lag convention and timing precision. Recheck the seven clock conflicts and the flagged TTL residuals against that evidence, then release windows for the specific events and trials that agree.

The 780 candidate chronological fold checks passed for shared trial identity, physical-time overlap and phase-local switch dependencies. They establish split feasibility. Prospective prediction additionally requires decision-time verification and training-only feature construction. Forty targeted tests covering event windows, the adapter, dPCA and TDR passed. Work stopped at extraction and validation.

Reproduce the numeric tables and pilot arrays from the repository root with `.venv/bin/python scripts/18_event_window_validation.py`. Run the focused regression suite with `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_event_windows.py tests/test_binned_session.py tests/test_dpca.py tests/test_tdr.py`.
