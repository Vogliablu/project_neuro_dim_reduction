# Behavioral definitions verified before TDR fitting

Source: Chen et al., Methods equations 7–8 and Figures 1f/4; pinned author code in data/reference/chen_tdr. Role and reward fields are checked against original behavioral rows. All neural population trial IDs remain fixed.

- Lalo is agent 1. player=1 actor; player=0 observer. I_unrewarded=1-reward (0 rewarded, 1 unrewarded). Left/right indicator values are -1/+1.
- Recorded-animal choice is NWB choice_a1, exactly source agent_choices[1]. Author get_task_vars sets its regression choice to player_choice: the currently ACTING animal's choice, reconstructed exactly as choice_a[player]. These differ on observer/incongruent trials. The primary code-convention fit uses actor choice, with recorded-choice and congruent-only sensitivities; no identity is silently substituted.
- Paper histories use a congruent rewarded trial (1R), followed by the first and second contiguous congruent unrewarded trials in the same arena (1NR,2NR). Strict chains are reconstructed on the full original sequence. Stored history is more permissive (including 58 incongruent 1R tags in this session), so it remains separately labeled. Other suffixes such as NRO/NRG are not guessed or collapsed into paper 1NR/2NR. This conservative chain analysis is not asserted to reproduce undocumented exporter conventions.
- n_pre_switch_actor is a two-agent list. Slot 1 is the distance to the next transition where Lalo's NEXT choice differs from the CURRENT actor's choice. It is not the actor monkey's identity alone, and not a simple Lalo choice-to-own-choice flip. switched_actor and observed n_pre_switch_actor distances are independently reconstructed for both animals. switched_self/n_pre_switch_self instead use each animal's own preceding choice. Terminal no-future-switch labels are censored, not counted as zero distance.
- Published N_preswitch=-min(distance,3). Author code uses 2-min(distance,3), an intercept shift with the same slope/orientation. Increasing the target means nearer to the next switch. A switch target depends on every original behavioral row through the witnessing future choice; these dependencies are isolated within each CV partition.
- QR is separate for [outcome,choice] or [N_preswitch,choice], positive R diagonal, intercept excluded. First-column axes point toward increasing unrewarded indicator or increasing (less negative) N_preswitch. The three scientific axes are NOT jointly orthogonalized or flipped to make angles acute.

| Role | 1R | 1NR | 2NR |
|---|---:|---:|---:|
| actor | 276 | 68 | 19 |
| observer | 268 | 55 | 17 |

All 879 trials remain the base regression population; history categories select projection summaries only. Outcome/choice and capped-switch/choice cell counts, including original role labels, are in condition_counts.csv. Source reconstruction checks and caveats are in behavior_definitions.json. The 0–600 ms response uses bins 30–35, centers 50–550 ms.

[Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/); [pinned author code](https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/tree/34ed82a7f34137da3d8e97347140a4f9ef4353d7).
