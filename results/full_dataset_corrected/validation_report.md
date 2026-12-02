# Validation of the 47 corrected neural recordings

All 19 Lalo and 28 Offenbach files loaded and had exactly one archive NWB match. Each of the 45,270 recording-trials also matched the dated social-task CSV by trial number and original trial ID. Simultaneous dyad recordings can share behavioral trials. Role was recoded relative to the implanted animal (Lalo agent 1, Offenbach agent 0). Outcome, both choices, acting-player choice, integer touched-token count and source switch sequences agreed. Units matched by original NWB ID, quality, cluster ID and name.

The adapter verified ragged offsets, array dimensions, per-trial recorded-bin counts, 100 ms width, 10 ms step, centers and full-window endpoints. The last full window ended within one step of feedback +3 s. Across 27,342,669 overlapping bins and 1,298,487,053 stored unit-bin cells, every rate was finite and agreed with count / 0.1 at stored precision. The 46 sessions with recording bounds had full coverage. The 433,505 bins in Offenbach December 23 still lack recording bounds. Finite values alone cannot certify a recording interval.

The source-spike check sampled 12 evenly spaced trials per recording and seven grid locations per trial, with all covered units at each location. All 178,752 compared cells agreed exactly. Unknown coverage contributed zero comparisons. Separately, every extracted event window was recounted from NWB spikes, and its disjoint bin sum reproduced the single direct interval count. [Session audit and input fingerprints](validation/session_audit.csv) · [Event availability](validation/event_availability.csv)

## Clock provenance and discrepancies

The provider identifies the stored navigation onset and feedback times as synchronized to the Open Ephys spike clock. This analysis used both arrays directly. No acquisition-TTL ledger was available for independent confirmation. Seven NWBs retain incompatible epoch-sized trial bounds on 7,141 recording-trials. Their matched labels, local HDF5 chronology and spike checks permit descriptive event-aligned fits under the provider's statement. Forecasts require an additional comparable trial boundary.

Two exports declare that a **positive** navigation-off TTL residual above 1 s was omitted when the provider calculated feedback. Their recorded correction counts were 277 (December 20) and 310 (December 22). The loader compared the declared count, rule and result against the stored feedback field. Maximum formula error was 0 s. There were 706 residuals larger than one step in absolute value, including residuals omitted by the provider. The original residuals remain in each session's behavior table.

The slope below compares elapsed neural time with elapsed behavioral time from the first matched event. It describes relative clock progression. No timezone reinterpretation, offset or fitted slope entered extraction. The previously reported onset drifts persist for both January 25 recordings and Offenbach January 13.

| Recording | NWB-bound conflicts | Provider-corrected feedback trials | Onset slope (ms/h) | Compared spike cells |
|---|---|---|---|---|
| sub-Lalo_ses-20230125 | 0 | 0 | 232.636 | 2100 |
| sub-Lalo_ses-20230228 | 1142 | 0 | -2.366 | 3864 |
| sub-Lalo_ses-20230315 | 1086 | 0 | -14.933 | 4872 |
| sub-Lalo_ses-20230317 | 838 | 0 | -12.915 | 2856 |
| sub-Offenbach_ses-20221220 | 1009 | 277 | -0.187 | 5208 |
| sub-Offenbach_ses-20221222 | 0 | 310 | -9.911 | 588 |
| sub-Offenbach_ses-20221223 | 0 | 0 | -20.317 | 0 |
| sub-Offenbach_ses-20230113 | 0 | 0 | 231.248 | 6888 |
| sub-Offenbach_ses-20230125 | 0 | 0 | 232.636 | 420 |
| sub-Offenbach_ses-20230228 | 1142 | 0 | -2.366 | 4788 |
| sub-Offenbach_ses-20230315 | 1086 | 0 | -14.933 | 2268 |
| sub-Offenbach_ses-20230317 | 838 | 0 | -12.915 | 1764 |

## Physical support

A window must fit the stored analysis interval, reported recording extent and end by the next navigation onset. A 500 ms navigation window must also end by navigation offset and feedback. The final trial of each recording lacks the next boundary and is excluded. Candidate support yielded 41,885 navigation and 44,496 feedback recording-trials. Each ledger retains the original row and explains missing support. The 46 covered recordings had valid stored activity in every cell. Bin intervals include the left edge and exclude the right. Navigation bin centers are 50–450 ms and feedback centers are 50–550 ms. The 600 ms count is taken directly from the source spike train. Overlapping stored windows serve as validation samples.

Chen et al. use a 600 ms post-outcome response, and their released actor/observer TDR code selects 0–0.6 s for feedback. The 500 ms navigation-onset epoch is this project's exploratory window. Navigation follows the animals' choices and has a different interpretation from the prior choice-contact alignment. The current shared PCA basis gives each retained 100 ms observation equal weight (five navigation bins and six feedback bins per trial). [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/) · [Author window implementation](../../data/reference/chen_tdr/pyTdr/actor_observer_angles_labeled.py) · [Prior window policy](../full_dataset_event_validation/event_window_policy.md)

## Compatibility and reproduction

The strict legacy loader remains available. The corrected workflow explicitly enables provider timing and validates both observed formula strings. The ragged-to-fixed adapter uses physical windows, then calls the existing PCA, canonical ridge dPCA and biological TDR implementations. Raw inputs were opened read-only. The audit records HDF5 SHA-256 and source archive member CRCs. The analyses did not require the superseded HDF5 files. Two legacy regression fixtures now include the committed digests of four presentation exports added after the historical manifests. Every earlier manifest entry is still checked byte for byte. The full regression suite can be run with `.venv/bin/python -m pytest -q`. [Regression results](validation/regression_tests.txt)

Run the following stages from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/20_corrected_population.py audit
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/20_corrected_population.py pilot
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/20_corrected_population.py cohort
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/20_corrected_population.py report
```
