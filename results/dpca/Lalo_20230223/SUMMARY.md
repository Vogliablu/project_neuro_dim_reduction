# Exploratory dPCA: concise scientific summary

One Lalo recording, 2023-02-23. The primary 13-column population and seven-column control share all 879 original trials: 297 actor/rewarded, 157 actor/unrewarded, 296 observer/rewarded, 129 observer/unrewarded. Fresh spike mapping and 1,758 trial–event alignment checks pass. The 95% population remains blocked.

Feedback analysis covers [0,600) ms: bins 30–35, centers 50–550 ms. Canonical regularized reduced-rank dPCA separates seven factorial marginalizations, with training-only normalization and nested tuning. Full-session components and ANOVA variance partitions are descriptive, not causal or uniquely identified neural representations.

| Feedback validation | 13 columns | 7 columns |
|---|---:|---:|
| Total held-out template R² | 0.363 | 0.407 |
| Role-family held-out R² | 0.421 | 0.344 |
| Outcome-family held-out R² | 0.369 | 0.285 |
| Balanced-count total held-out R² | 0.310 | 0.338 |

These temporally blocked, held-out results support within-session reproducibility of some feedback-related structure under the stated model. They do not establish condition-specific encoding independent of correlated behavior, sensory feedback or trial termination.
The separate choice analysis has role/outcome family prediction near zero in the selected [-600,+600) ms window. All analyzed choice bins precede reconstructed feedback; eventual-outcome grouping is retrospective and does not demonstrate reward information before delivery.

Important limitations: a nuisance-only model including choices, history, tokens, duration, block position, difficulty and order predicts outcome with mean blocked-fold AUC 0.983. Maximum absolute feedback trial-order correlation remains 0.494 after descriptive condition-mean subtraction. Restricted shuffles favor observed scores, but only 10.1% of outcome labels move on average and conditional exchangeability is unverified. Reference tails are not confirmatory p-values.
A hundred whole-trial block bootstrap draws provide conditional uncertainty summaries; plotted intervals condition on selected axes/scaling and regularization. The 10-trial block width is a design choice and does not guarantee protection from slower drift. There is one independent session, not hundreds of independent bootstrap sessions. Original unit-isolation annotations remain unverified.

No confirmatory significance, causal representation, or generalization across animals/sessions is established. No Bayesian model or TDR was run. The notebook executes end to end; numerical, reconstruction and validation-isolation tests pass. See [REPORT.md](REPORT.md), notebook_validation.json, and the saved fold/error/negative-control tables for details.
