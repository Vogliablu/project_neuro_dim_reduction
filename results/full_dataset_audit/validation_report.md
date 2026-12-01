# Full dataset validation audit

Audited 47 HDF5 files: **39 passed the available checks**, **1 held for validity/coverage**, **7 failed**. No session is yet released for full-dataset analysis.

Unique archive matches: 47/47. NWB spike recount: **1,302,644,931 cell counts checked; 0 disagreements**.

The audit matched exact subject/session identity, metadata, IDs, chronology and labels, and compared stored rates to counts at the stored floating-point precision. It independently reconstructed each available count from the corresponding raw NWB unit spikes at the stored absolute navigation windows using half-open intervals. A count mismatch is reported without relaxing window edges. The 1 ns tolerance is used only for floating-point timing identities, not to fit or shift event clocks. Coverage was checked against the binned file's reported bounds; original ElectricalSeriesVP recording bounds were not independently inspected.

Behavioral NWB trial intervals bound the events where available. Embedded feedback bin coordinates in these files are relative coordinates. The audit checks the HDF5 feedback formula and final-window gap; it cannot independently confirm absolute navigation or feedback timestamps without the source stimulus/TTL event ledger. A terminal missing NWB stop time is reported separately; do not treat it as a clock failure or synthesize a stop.

`trial_timing_flags.csv` records every trial whose absolute stored nav-off TTL residual exceeds one bin step. This is a review flag, not a matching tolerance or an exclusion rule. A session can pass the available structural checks and still have unresolved event timing.

| Session | Trials | Good | MUA | Coverage | Spike-count disagreements | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| sub-Lalo_ses-20230120 | 486 | 11 | 6 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230123 | 851 | 19 | 27 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230125 | 514 | 9 | 16 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230208 | 1065 | 9 | 25 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230209 | 897 | 53 | 43 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230210 | 1088 | 27 | 40 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230214 | 1048 | 16 | 79 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230215 | 1069 | 29 | 39 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230216 | 968 | 22 | 32 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230217 | 787 | 2 | 32 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230221 | 975 | 16 | 51 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230222 | 859 | 31 | 37 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230228 | 1142 | 18 | 28 | 100.00% | 0 | fail |
| sub-Lalo_ses-20230303 | 1378 | 18 | 24 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230307 | 996 | 29 | 48 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230308 | 998 | 19 | 33 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230309 | 1129 | 15 | 25 | 100.00% | 0 | pass_available_checks |
| sub-Lalo_ses-20230315 | 1086 | 19 | 39 | 100.00% | 0 | fail |
| sub-Lalo_ses-20230317 | 838 | 11 | 23 | 100.00% | 0 | fail |
| sub-Offenbach_ses-20221220 | 1009 | 11 | 51 | 100.00% | 0 | fail |
| sub-Offenbach_ses-20221222 | 1103 | 3 | 4 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20221223 | 728 | 2 | 22 | unknown | 0 | hold |
| sub-Offenbach_ses-20230112 | 900 | 8 | 46 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230113 | 1212 | 4 | 78 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230117 | 853 | 2 | 17 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230120 | 486 | 3 | 11 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230123 | 851 | 3 | 11 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230125 | 514 | 0 | 5 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230202 | 896 | 5 | 36 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230203 | 889 | 19 | 28 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230207 | 1077 | 13 | 49 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230208 | 1065 | 7 | 36 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230209 | 897 | 9 | 33 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230210 | 1088 | 14 | 59 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230214 | 1048 | 15 | 17 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230215 | 1069 | 28 | 88 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230216 | 968 | 32 | 22 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230217 | 787 | 11 | 37 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230221 | 975 | 7 | 33 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230222 | 859 | 10 | 45 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230228 | 1142 | 8 | 49 | 100.00% | 0 | fail |
| sub-Offenbach_ses-20230301 | 1251 | 14 | 24 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230303 | 1378 | 5 | 28 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230308 | 998 | 5 | 7 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230309 | 1129 | 3 | 7 | 100.00% | 0 | pass_available_checks |
| sub-Offenbach_ses-20230315 | 1086 | 2 | 25 | 100.00% | 0 | fail |
| sub-Offenbach_ses-20230317 | 838 | 5 | 16 | 100.00% | 0 | fail |

## Exceptions and timing review

- **sub-Lalo_ses-20230228**: 1142 trial(s) violate NWB event bounds; 4 trial(s) with absolute TTL residual greater than one bin step
  Trial start values are Unix-epoch-sized. Subtracting the declared reference epoch leaves 1138 bound failures among those trials. This diagnostic neither changes timestamps nor releases the session.
- **sub-Lalo_ses-20230315**: 1086 trial(s) violate NWB event bounds; 3 trial(s) with absolute TTL residual greater than one bin step
  Trial start values are Unix-epoch-sized. Subtracting the declared reference epoch leaves 1085 bound failures among those trials. This diagnostic neither changes timestamps nor releases the session.
- **sub-Lalo_ses-20230317**: 838 trial(s) violate NWB event bounds; 4 trial(s) with absolute TTL residual greater than one bin step
  Trial start values are Unix-epoch-sized. Subtracting the declared reference epoch leaves 837 bound failures among those trials. This diagnostic neither changes timestamps nor releases the session.
- **sub-Offenbach_ses-20221220**: 1009 trial(s) violate NWB event bounds; 280 trial(s) with absolute TTL residual greater than one bin step
  Trial start values are Unix-epoch-sized. Subtracting the declared reference epoch leaves 0 bound failures among those trials. This diagnostic neither changes timestamps nor releases the session.
- **sub-Offenbach_ses-20221223**: recording coverage unknown; one or more bins are invalid for the full unit set; 2 trial(s) with absolute TTL residual greater than one bin step
- **sub-Offenbach_ses-20230228**: 1142 trial(s) violate NWB event bounds; 4 trial(s) with absolute TTL residual greater than one bin step
  Trial start values are Unix-epoch-sized. Subtracting the declared reference epoch leaves 1138 bound failures among those trials. This diagnostic neither changes timestamps nor releases the session.
- **sub-Offenbach_ses-20230315**: 1086 trial(s) violate NWB event bounds; 3 trial(s) with absolute TTL residual greater than one bin step
  Trial start values are Unix-epoch-sized. Subtracting the declared reference epoch leaves 1085 bound failures among those trials. This diagnostic neither changes timestamps nor releases the session.
- **sub-Offenbach_ses-20230317**: 838 trial(s) violate NWB event bounds; 4 trial(s) with absolute TTL residual greater than one bin step
  Trial start values are Unix-epoch-sized. Subtracting the declared reference epoch leaves 837 bound failures among those trials. This diagnostic neither changes timestamps nor releases the session.

See `nwb_event_bound_failures.csv` for the affected trial IDs and both time sources. Passing spike recount in a failing session confirms bin/clock arithmetic at the stored navigation windows; it does not resolve an event-bound disagreement.

- 706 trial rows in 41 sessions have TTL residual flags. Largest absolute residual: 3.073783 s (sub-Offenbach_ses-20221220). See the trial ledger.
- Archive-only identities without matching binned inputs: sub-Lalo_ses-20230223, sub-Offenbach_ses-20230109, sub-Offenbach_ses-20230110, sub-Offenbach_ses-20230223.
- Unrecognized `.h5` inputs: none.

## Loader demonstration

`sub-Lalo_ses-20230120` opened via `verified_cache` with 486 trials and 17 units. Trials 0 and 1 contain 800 and 463 bins respectively, with first feedback-relative centers -5.044322 s and -1.679854 s. See `loader_example.json` for unit IDs, masks, and event coordinate examples.

## Release gate

Obtain the per-session stimulus navigation-on/off events, mapped ephys TTLs, lag provenance and recording bounds. Join by subject/date/trial ID, verify absolute timing with a documented source-resolution tolerance and adjudicate the flagged residuals and any mismatches. Then preregister and validate a common, non-interpolated event-window policy on a small set of sessions with whole-trial/episode splits before running the complete cohort. See `pipeline_compatibility.md` for the required preprocessing decisions.
