# Feedback timing verification

**Verdict A. Both specified presentation figures use 0–600 ms after corrected feedback.** The ±300 ms claim is inconsistent with the source-spike reconstruction for these figures. Plotted coordinates are response-bin centers. No 300 ms temporal shift was applied.

| Figure | Actual source | Time zero | First / last response intervals | Plotted centers | Reconstruction |
|---|---|---|---|---|---|
| PCA, Lalo January 20 | NWB units/spike_times by saved unit ID; corrected HDF5 trials/fdbk_time | Stored corrected fdbk_time | [0,100) / [500,600) ms | 50–550 ms every 10 ms | All 391,884 dense trial/time/unit counts reconstructed; saved every-tenth counts exact; maximum mean-score error 0 |
| dPCA, same recording | Released features feedback_counts, independently recounted from the same NWB spikes and HDF5 fdbk_time | Same stored fdbk_time | [0,100) / [500,600) ms | 50,150,250,350,450,550 ms | All 49,470 six-bin integer counts exact; maximum two-curve score error 0 |

## Independent numerical evidence

The new audit scripts/27_verify_feedback_timing.py reads original ragged spike timestamps, indexes units by saved ID, maps corrected HDF5 trial IDs to behavioral chronology, and reads fdbk_time directly. It does not call either presentation generator or the existing event-window counting helper. Within cropped source spike trains it uses explicit Boolean membership in each half-open interval. It reconstructs all 485 dPCA trials and all 452 PCA trials, each with 17 units.

The dense generator computes absolute right = (feedback + relative left) + 0.1. This verifier follows that exact floating-point endpoint construction. Computing feedback + (relative left + 0.1) instead changes 1 dense count cells when a source spike lies at a floating-point boundary. That arithmetic-order effect is on the order of timestamp rounding and does not imply a 300 ms shift. The production operation was preserved; no tolerance was added to integer counts.

Integer mismatch count for the actual six post-feedback bins is 0. Applying the alternative −300 ms shift changes 15,278 of those same 49,470 cells. Reconstruction uses exact integer equality and 10⁻¹² absolute projection tolerance. HDF5 SHA-256 and archive member CRC are checked against the corrected source inventory. feedback_timing_checks.json contains exact provenance and measured errors. feedback_spike_examples.csv gives absolute source boundaries and complete count vectors for four original trials at the five requested times.

| Plotted center | Source interval relative to corrected feedback |
|---|---|
| +50 ms | [0,100) ms |
| +150 ms | [100,200) ms |
| +250 ms | [200,300) ms |
| +350 ms | [300,400) ms |
| +550 ms | [500,600) ms |

## Exact source files

- Corrected HDF5 source is data/binned_47_corrected/navigation_to_fdbk_plus_3s_binned_100ms_step_10ms_47_sessions_feedback_corrected/sub-Lalo/sub-Lalo_ses-20230120_binned.h5, field trials/fdbk_time.
- Raw spike source is data/drive/neural_preprocessed_data-001.zip, member 001435/sub-Lalo/sub-Lalo_ses-20230120_behavior.nwb, fields units/spike_times, units/spike_times_index and units/id.
- Saved counts are results/full_dataset_corrected/validation/sub-Lalo_ses-20230120/features.npz, fields feedback_counts and feedback_rows.
- The fixed fits are model.npz under results/full_dataset_corrected/pca/sub-Lalo_ses-20230120/good_mua/ and the corresponding dpca directory.
- Compared plotted numerical values are results/presentation_final/pca/sub-Lalo_ses-20230120_timecourses.csv and results/presentation_final/dpca/main_scores.csv.

## Pipeline trace

scripts/24_pca_presentation.py invokes pca_presentation.prepare. That function uses the corrected HDF5 feedback timestamps in NWB trial-ID order, obtains source spike trains by original unit IDs, and explicitly counts [fdbk_time + left, fdbk_time + left + .1). left ranges from 0 to .5 in .01 s steps. The existing PCA mean, SD, model center and components transform these rate vectors unchanged. Those subtractions are neural amplitude centering, with no operation on time. The final condition means preserve recorded-animal role and reward labels. The 452-trial cohort is the original joint navigation/feedback PCA cohort.

The upstream corrected_audit.audit_one calls physical_window_ledger and raw_window_counts with EDGES['feedback']=0,.1,...,.6. Corrected HDF5 fdbk_time is the event anchor. feedback_rows and feedback_counts preserve original rows and all unit columns. scripts/25_dpca_presentation.py reads six bins from those features, uses the released 485 rows and 17 units, applies the stored per-neuron mean/SD, reconstructs equal-weight condition means and subtracts the model's neuron-wise grand center. The released decoder projects the full centered condition tensor. The role panel averages reward/no-reward cells equally and the outcome panel averages roles equally. This audit rebuilt the tensor from source counts and reproduced both saved full-condition projections and the final two-curve CSV. Neural centering changes amplitudes only.

## Original NWB versus corrected export

The original processing/ecephys/fdbk/data array has shape [486, 60, 17]. Its declared first bin is -3000 ms, bin width 100 ms, and relative event_timestamps run from -3 to 2.9 seconds. This is a −3 to +3 second source tensor with 60 bins, rather than a −300 to +300 ms six-bin tensor. Its event_timestamps are relative coordinates, not a per-trial absolute feedback ledger.

The corrected HDF5 instead stores variable-length navigation-aligned 100 ms windows at 10 ms steps through feedback +3 s, along with absolute corrected navigation and feedback events. Its grid phase is navigation-relative. Feedback extraction recounts source spikes at exact feedback-relative physical boundaries. It does not take the central six original NWB bins or blindly relabel navigation-bin indices. The corresponding source NWB is used here for unit spike times and behavioral IDs/labels; its old feedback-aligned neural tensor is not the source of the final PCA/dPCA features.

## Actor + Reward response

The dense displayed PC1 mean has its largest Actor + Reward value at center 310 ms, based on spikes in [260,360) ms after corrected feedback. feedback_response_profile.csv contains all reconstructed condition PC1 means and source population-average firing rates at every displayed point. A PCA score is a weighted combination of standardized unit rates, so its peak need not coincide with a peak in the unweighted population firing rate. The +250 ms point uses [200,300) ms. All displayed mean scores, including this response, match raw-spike reconstruction under the unchanged basis and labels.

There is no event-anchor mismatch, shifted label, hidden 300 ms offset or center/start confusion in the traced calculations. Response shape alone is insufficient to diagnose clock alignment or establish its biological cause. The corrected feedback formula is declared as navigation_stop_time - display_lag_s + nav_off_ttl_residual. The provider's statement identifies fdbk_time with the Open Ephys spike clock. The source archives available here provide no independent acquisition-TTL verification of physical stimulus/display timing. Numerical alignment to the supplied corrected event is verified; that remaining semantic timing precision cannot be established solely from response shape or these relative source arrays.

## Scope and reproduction

No demonstrated extraction or labeling error was found. Original slide images, metadata and all released PCA/dPCA files were hash-checked before and after and remain unchanged. There is no demonstrated reason to shift or refit released PCA, dPCA, static TDR or temporal TDR. The latter two also use the corrected feedback anchor and physical response intervals, but this audit's numerical reconstruction targets the two requested figures.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/27_verify_feedback_timing.py
    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_feedback_timing.py tests/test_pca_presentation.py tests/test_dpca_presentation.py

The audit requires the corrected HDF5, source NWB ZIP, released January 20 features/models/labels, and final plotted numerical CSVs. The targeted test result is in feedback_timing_tests.txt.
