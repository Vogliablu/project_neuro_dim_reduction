# Full feedback PCA validation

The −3 to +3 s interval was reconstructed from original NWB source spike timestamps around corrected HDF5 fdbk_time. The main analysis uses approach A, projecting into the unchanged released PCA basis. No PCA refit was performed.

recording,original_trials,complete_trials,hdf5_complete_pre,starts_before_current_trial,source_cells_checked,old_curve_error,cohort_mean_change,original_array_trials_compared,original_array_trials_exact_at_recovered_anchor,original_array_cell_mismatches_at_corrected_anchor,actor_reward_peak_ms
sub-Lalo_ses-20230120,452,452,242,40,680,0.0,0.0,20,20,0,310.0
sub-Offenbach_ses-20230120,452,452,242,40,560,0.0,0.0,20,20,2,120.00000000000001


The main curves use one complete cohort per recording and one neural population throughout. validation_summary.csv gives original and complete-window trial counts and any cohort-induced mean change. Conditions and counts are in each full_scores.csv. trial_coverage.csv retains every original PCA row, original ID, recorded role and eventual reward. Recording coverage is supplied through corrected HDF5 bounds. Known gaps beyond that declaration cannot be independently checked without an acquisition segment ledger. Missing coverage excludes the entire trial from every time and condition curve. No missing activity is zero-filled.

Each actual January 20 source NWB has a feedback tensor whose shape, 100 ms width, −3000 ms first left edge and all 60 relative coordinates were verified and recorded in metadata.json. For representative finite rows on previously fingerprinted source unit IDs, original source-array count sequences were checked against those units' spikes. We recovered an exact common start interval near the corrected feedback event using every 100 ms boundary. original_nwb_comparison.csv reports the recovered anchor difference, source recount and cell mismatch counts when the old tensor is evaluated at the corrected anchor. Old array conventions and event anchors are not assumed interchangeable. Primary curves use raw spikes and corrected events exclusively.

All 60-bin boundaries were constructed as corrected feedback + relative left/right edges. The five requested bins were independently checked with Boolean spike membership on eight spread trials and every selected unit per recording, requiring exact integers. Bin 0 is [−3,−2.9), bin 29 [−.1,0), bin 30 [0,.1), bin 32 [.2,.3) and bin 59 [2.9,3) s. Centers are −2.95,...,−.05,+.05,...,+2.95 s. Feedback zero is a boundary between bins, not a bin center.

The full reconstruction's six bins at [0,.6) reproduce the matched saved feedback counts exactly. The 10 ms zoom uses the original generator's exact absolute-right arithmetic, (feedback + relative left) + .1, preserving rounding-sensitive boundary spikes. Old-cohort condition means reproduce the stored figure CSV at tolerance 10⁻¹². Full-window cohort changes, if any, are quantified separately. The reported +310 ms response is checked on this dense zoom. A coarser 100 ms binning samples different response phases and need not locate its maximum at exactly the same center.

Original slide labels correctly indicate post-feedback [0,.6) support, not ±300 ms. The corrected event is provider-synchronized with the sorted-spike clock. Count/event arithmetic is verified; independent acquisition TTL confirmation of physical feedback onset remains unavailable. Old models, source data and existing presentation outputs remain hash-identical.

Run targeted tests with:

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_pca_full_feedback.py tests/test_feedback_timing.py

tests.txt records their result.

## Observed patterns and limitations

Both recordings retain all 452 original trials with the original populations of 17 Lalo and 14 Offenbach units. For each recording only 242/452 trials have a complete [-3,0) interval inside the HDF5 navigation segment. The other 210 trials require the earlier raw-spike recording. Forty windows begin before the current trial start. All full windows end before the next known trial start in these cohorts. These are complete recording-supported responses, with mixed task stages before feedback.

The short Lalo Actor + Reward PC1 response remains visible after feedback in the full-window figure. The exact dense maximum is +310 ms, supported by [+260,+360) ms counts. The 100 ms grid samples different windows, so its peak center is not an independent timing correction. Before feedback Lalo's PC1 condition means already differ descriptively. Across the full negative interval, Actor + No reward averages about -0.278 versus -0.107 for Actor + Reward. Across the full positive interval these averages are about -0.449 and -0.020. The short positive peak is therefore not representative of the entire three-second mean. pc1_period_means.csv contains all four conditions for both animals.

Offenbach's PC1 traces show smaller, fluctuating differences with broad overlapping conditional bands and no matching large Actor + Reward transient. The fixed coordinate systems differ between recordings, so cross-animal score amplitudes are not a calibrated physiological comparison. PC2 also contains pre-feedback condition patterns; the figure is descriptive and no temporal significance or outcome knowledge is inferred.

Within-role Spearman correlations between pre-feedback mean PC1 and tokens/duration were small in these recordings (absolute rho at most about .172). They do not remove confounding by reward, task-stage composition or movement. There is no event-resolved token-capture timing to support token-locked claims.

Both original NWB tensors have 60 100 ms bins spanning [-3,+3) seconds. Twenty sampled original tensor rows per recording exactly recount at recovered common source-spike anchors on previously verified columns (seven Lalo columns and three Offenbach columns). At the supplied corrected anchor the sampled Lalo sequences have zero differing cells and Offenbach has two. The recovered feasible timing intervals are recorded directly; old array arithmetic and available spike constraints do not establish a physically meaningful clock shift. This limited diagnostic supplies no reason to move the corrected event. The new primary analysis uses corrected anchors and original spike trains directly, and does not reuse these prealigned neural arrays.
