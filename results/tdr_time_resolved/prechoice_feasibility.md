# Pre-choice feasibility and prior-trial history

**Choice-aligned activity was recoverable in 40 recordings. The guarded previous-outcome analysis passed in 10.** Most of the additional exclusions came from small previous-role/choice/outcome cells among slower-choice trials.

| subject | inventory | activity_recovered | history_fits |
|---|---|---|---|
| Lalo | 19 | 19 | 4 |
| Offenbach | 28 | 21 | 6 |

The paper defines choice contact when an avatar reaches an arena. The author's source constructs the recorded animal's choice event from neural trial start plus that animal's reaction time. Role assignment and current reward come later. The corrected HDF5 starts at navigation. Of the 47 matched NWBs, 46 contain a choice tensor with 60 nonoverlapping 100 ms bins, with left edges −3 to +2.9 seconds. Its event_timestamps field supplies relative edges. These arrays omit a direct units_region column mapping. Offenbach December 23 lacks both known coverage and a choice tensor. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/) · [Author alignment code](../../data/reference/chen_2026/pyTdr/tdrLoadSessionData.py)

**Validation.** Candidate columns had ≥90% finite coverage in both source epochs. Candidate trials had all bins in both epochs for these columns. We located the contact search interval by comparing behavioral elapsed time from the recorded animal's choice to navigation with the supplied navigation time. A ±200 ms bracket follows the earlier row-correspondence bound. It only limits the spike search. It never moves a stored HDF5 event or makes unequal counts pass. For the three highest-spike candidate trials in each column we tested every NWB spike train and required a unique, consistent matching ID within the trial bracket. We intersected the resulting IDs with corrected good/MUA units and required ≥3. Every retained trial then needed one common interval of exact starts across the simultaneous population, satisfying all 60 count-bin constraints. Direct recount at its midpoint had to reproduce the entire count matrix. More than 1% ambiguous/exact-conflict rows blocked a session. Contact intervals had to lie in the reported recording and end by navigation. Per-trial and per-column coverage, original trial IDs, fingerprint candidates, mapped IDs, timing differences and exact failures are saved under each session. Event semantics rely on the behavioral elapsed-time check and source definition. Independent choice-contact TTLs remain unavailable.

**History model.** We used [−1.2,−0.6) and [−0.9,−0.3) s relative to recovered choice contact. The 300 ms buffer keeps both windows before contact under the 200 ms cross-clock bracket. A recorded-animal reaction time ≥1.4 s keeps both within the current trial under that bracket. Results therefore describe slower choices. All predictors come from the previous original row, including through neural exclusions. For previous actor and observer trials separately we regressed current pre-choice counts on previous omission and previous acting choice, with an intercept and positive-diagonal within-regression QR. Gates required ≥12 trials per previous role/outcome cell and ≥6 per previous outcome/choice cell within role. Scaling uses the first pre-choice interval across the same trials. Two hundred contiguous ten-original-trial-block resamples preserve all units and both times. The resulting angle compares two prior-outcome coefficient vectors. It has a different definition from post-feedback Δ.

| subject | start_s | stop_s | recordings | median_previous_role_angle_deg |
|---|---|---|---|---|
| Lalo | -1.200 | -0.600 | 4 | 70.391 |
| Lalo | -0.900 | -0.300 | 4 | 80.504 |
| Offenbach | -1.200 | -0.600 | 6 | 95.768 |
| Offenbach | -0.900 | -0.300 | 6 | 95.854 |

A complementary fixed-axis analysis could score held-out pre-choice trials in 10 history-model recordings. It estimated the **retrospective** SE axis on other trials' feedback counts using exactly the mapped units and training-partition labels. The held-out covariates were previous role, omission and acting choice. Every held-out history used an in-partition predecessor. This measures prior-outcome modulation of projection. No current-role representation or prospective behavioral prediction is inferred. Equal trial weighting within the pooled out-of-fold coefficient allows different chronological blocks to contribute different numbers of rows. [Pre-choice results](prechoice_angles.csv) · [Fixed-axis slopes and fold counts](prechoice_fixed_projection.csv) · [Pre-choice figure](figures/prechoice/previous_outcome.svg)

| reason | recordings |
|---|---|
| Ambiguous or inconsistent 90%-column choice fingerprint | 1 |
| Fewer than 12 trials in previous role × outcome cell | 18 |
| Fewer than three 90%-coverage columns or no complete trials | 4 |
| Fewer than three mapped corrected units | 1 |
| Insufficient previous omission × previous choice cells | 12 |
| Unknown recording coverage | 1 |

The ability to establish a source-unit and event match is distinct from having enough balanced prior-history trials to estimate directions. [Per-recording feasibility](prechoice_eligibility.csv)
