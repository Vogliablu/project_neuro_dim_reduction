# TDR scientific summary

Lalo, 2023-02-23: 13 neural columns and a seven-column control on the identical 879 trials. Feedback [0,600) ms uses bins 30–35. Fresh spike mapping and 1,758 event checks pass; the 95% subset stays blocked. All three axes are estimated by separate published-form OLS regressions with positive-diagonal QR and fixed signed indicator conventions.

| Signed angle | 13 columns | 7 columns |
|---|---:|---:|
| actor_outcome / observer_outcome | 74.0° | 76.0° |
| actor_outcome / switch_evidence | 29.2° | 31.6° |
| observer_outcome / switch_evidence | 53.1° | 50.4° |

The signed full-session geometry places the SE axis nearer the actor-outcome axis than the observer-outcome axis in both populations. This is a descriptive association in the chosen standardized-count metric, not a replication of the paper's across-session or causal conclusions.

| Population | SE-only held-out AUC (conditional 95% interval) | Behavior-only AUC | Behavior + SE AUC | Capped-distance readout R² |
|---|---:|---:|---:|---:|
| 13 | 0.537 [0.467, 0.601] | 0.717 | 0.716 | 0.078 |
| 7 | 0.559 [0.494, 0.627] | 0.717 | 0.718 | 0.076 |

SE-only next-switch discrimination is weak, and its conditional uncertainty spans chance in this run. Adding SE provides essentially no incremental held-out benefit over the behavioral baseline; Brier error is also slightly worse after adding SE. The small positive capped-distance readout R² does not rescue a claim of useful, unique prediction of the next switch. This is a negative finding about this analysis, not proof that the session contains no switch-related information.
Raw-count scaling substantially reduces the estimated angles relative to z-scored counts. For example, the 13-column actor–observer angle changes from approximately 74° to 40°, and actor–SE from approximately 29° to 10°. Tokens/duration adjustment also changes the actor–SE angle. Geometry therefore depends on measurement scale and task-correlated activity; the numerical configuration is not a uniquely identified neural representation.
The bootstrap intervals are conditional one-session summaries. Some random-half draws fail the paper's minimum-count requirement and are logged rather than repaired. Unit isolation remains unverified. No claim of orthogonality, causal evidence accumulation, a line attractor, or generalization to other sessions/animals is established.

Behavioral caveats: the author code uses acting-player choice, tested against recorded Lalo choice; stored history labels are not silently equated with the paper's congruent 1R/1NR/2NR chains. Future-switch targets are reconstructed wholly inside each behavioral train/test partition and cross-boundary endpoints are censored. See [BEHAVIOR_DEFINITIONS.md](BEHAVIOR_DEFINITIONS.md) and [REPORT.md](REPORT.md) for exact definitions, counts, positive-diagonal QR, uncertainty, sensitivities and validation. No Bayesian model is used. No commit or push is performed.
