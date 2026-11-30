"""Audited task histories and future-target dependencies for Chen et al. TDR.

Compute histories on the ORIGINAL behavioral sequence, never the neurally
filtered sequence or a shuffled/bootstrap ordering. Actor-referenced switching
is deliberately distinguished from a change in the subject's own prior choice.
"""
import ast

import numpy as np
import pandas as pd


def future_switch_targets(own_choice, actor_choice, allowed=None):
    """Distance to next transition own_choice[j+1] != actor_choice[j].

    Only inspect pairs whose original rows are both allowed. An unobserved
    terminal switch is censored, NOT treated as no switch or distance >=3.
    endpoint[t] is the future choice row witnessing the target, not a new
    predictor. Masks can isolate outer train/test behavioral sequences.
    """
    own, actor = np.asarray(own_choice, float), np.asarray(actor_choice, float)
    if own.ndim != 1 or actor.shape != own.shape or not np.isin(own, [-1, 1]).all() or not np.isin(actor, [-1, 1]).all():
        raise ValueError("Verified original left/right choices required")
    allow = np.ones(len(own), bool) if allowed is None else np.asarray(allowed, bool)
    if allow.shape != own.shape:
        raise ValueError("Behavioral partition shape mismatch")
    distance = np.full(len(own), np.nan)
    switched = np.full(len(own), np.nan)
    endpoint = np.full(len(own), -1, int)
    for t in range(len(own) - 2, -1, -1):
        if not (allow[t] and allow[t + 1]):
            continue
        switched[t] = own[t + 1] != actor[t]
        if switched[t]:
            distance[t], endpoint[t] = 1, t + 1
        elif np.isfinite(distance[t + 1]):
            distance[t], endpoint[t] = distance[t + 1] + 1, endpoint[t + 1]
    return pd.DataFrame({"future_distance": distance, "N_preswitch": -np.minimum(distance, 3),
                         "switch_next": switched, "switch_endpoint": endpoint})


def strict_histories(reward, choice0, choice1, allowed=None):
    """Explicit Figure-1f chains: congruent R, then contiguous same-arena NR.

    Stored `history` is more permissive and is NOT silently relabeled. This
    conservative paper-defined chain requires every trial in the anchor/NR
    chain to be congruent and contiguous. Other labels remain 'other'.
    """
    reward, a, b = np.asarray(reward), np.asarray(choice0), np.asarray(choice1)
    if not (reward.shape == a.shape == b.shape) or not np.isin(reward, [0, 1]).all():
        raise ValueError("Verified reward and paired choices required")
    allow = np.ones(len(a), bool) if allowed is None else np.asarray(allowed, bool)
    labels, anchor = np.full(len(a), "other", object), np.full(len(a), -1, int)
    for t in range(len(a)):
        if not allow[t] or a[t] != b[t]:
            continue
        if reward[t] == 1:
            labels[t], anchor[t] = "1R", t
        elif t and allow[t - 1] and a[t] == a[t - 1] and labels[t - 1] in ("1R", "1NR"):
            labels[t] = "1NR" if labels[t - 1] == "1R" else "2NR"
            anchor[t] = anchor[t - 1]
    return labels, anchor


def verify_behavior_definitions(trials, source_behavior, recorded_agent=1, subject="Lalo"):
    """Validate original identities, both switch definitions, and history caveat."""
    if (subject, recorded_agent) not in (("Lalo", 1), ("Offenbach", 0)):
        raise ValueError("Subject/agent mapping must be independently verified")
    b = source_behavior.copy()
    if len(b) != len(trials) or not np.array_equal(b.trial_num.to_numpy(), np.arange(1, len(b) + 1)):
        raise ValueError("Need the full, consecutive, original behavioral sequence")
    for field in ("player", "reward", "choice_a0", "choice_a1", "history", "n_pre_switch_actor"):
        if field not in trials or not np.array_equal(trials[field].to_numpy(), b[field].to_numpy()):
            raise ValueError(f"NWB/source mismatch: {field}")
    pair = np.array([ast.literal_eval(v) for v in b.agent_choices])
    np.testing.assert_array_equal(pair, b[["choice_a0", "choice_a1"]].to_numpy())
    actor = np.where(b.player.to_numpy() == 0, pair[:, 0], pair[:, 1])
    np.testing.assert_array_equal(actor, b.player_choice.to_numpy())
    checks = []
    for agent in (0, 1):
        own = pair[:, agent]
        for reference, flags_field, distance_field in [(actor, "switched_actor", "n_pre_switch_actor"),
                                                       (own, "switched_self", "n_pre_switch_self")]:
            reconstructed = future_switch_targets(own, reference)
            flags = np.array([ast.literal_eval(v)[agent] for v in b[flags_field]])
            dist = np.array([ast.literal_eval(v)[agent] for v in b[distance_field]])
            known = np.isfinite(reconstructed.future_distance)
            if not np.array_equal(flags[:-1], reconstructed.switch_next.to_numpy()[:-1]) or not np.array_equal(dist[known], reconstructed.future_distance.to_numpy()[known]):
                raise ValueError(f"Switch metadata not reproduced: {distance_field}, agent {agent}")
            if np.any(np.isfinite(reconstructed.future_distance) & (dist <= 0)):
                raise ValueError("Invalid observed switch distance")
            checks.append({"field": distance_field, "agent_index": agent, "observed_distances_matched": int(known.sum()),
                           "next_choice_flags_matched": len(b) - 1, "censored_tail_rows": np.flatnonzero(~known).tolist()})
    history, anchor = strict_histories(b.reward, pair[:, 0], pair[:, 1])
    selected = history != "other"
    if not np.array_equal(history[selected], b.history.to_numpy()[selected]):
        raise ValueError("Paper-chain reconstruction disagrees with stored tags on selected rows")
    future = future_switch_targets(pair[:, recorded_agent], actor)
    table = pd.DataFrame({"array_trial_row": np.arange(len(b)), "trial_num": b.trial_num, "nwb_trial_id": trials.id,
                          "player": (b.player == recorded_agent).astype(int), "source_player": b.player,
                          "reward": b.reward, "I_unrewarded": 1 - b.reward,
                          "choice_recorded": pair[:, recorded_agent], "choice_actor": actor, "congruent": pair[:, 0] == pair[:, 1],
                          "stored_history": b.history, "paper_history": history, "history_anchor": anchor,
                          "captured_tokens": b.touched_polls, "trial_duration": b.trial_duration,
                          "position_in_block": b.pos_in_block, "previous_reward": np.r_[np.nan, b.reward.to_numpy()[:-1]]})
    for col in future:
        table[col] = future[col]
    definition = {"paper_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12931446/",
                  "subject": subject, "recorded_agent": recorded_agent,
                  "actor": f"source player={recorded_agent} for recorded {subject}; analysis player=1 always denotes recorded-animal actor",
                  "outcome_indicator": "1 - reward: 0 rewarded, 1 unrewarded", "left_right": "-1 left, +1 right",
                  "recorded_choice": f"NWB choice_a{recorded_agent} = source agent_choices[{recorded_agent}]", "author_code_choice": "source player_choice, equal to the currently acting player's choice; may differ from recorded choice on observer/incongruent trials",
                  "switch_target": f"n_pre_switch_actor[{recorded_agent}]: next {subject} choice relative to preceding acting player's arena; not own-choice-to-own-choice switching",
                  "N_preswitch": "-min(observed future distance,3); unknown terminal distance stays censored",
                  "history": "Explicit contiguous congruent rewarded/same-arena 1NR/2NR chains. Stored labels retained separately; they are not identical to Figure 1f definitions.",
                  "stored_1R_incongruent_count": int(((b.history == "1R") & (pair[:, 0] != pair[:, 1])).sum()),
                  "switch_reconstruction": checks,
                  "qr": "Separate QR per regression on [target coefficient, choice coefficient], positive R diagonal; intercept excluded. Never QR the three target dimensions together."}
    return table, definition


def phase_behavior(table, allowed):
    """Reconstruct targets using only this phase's behavioral sequence."""
    allowed = np.asarray(allowed, bool)
    if "behavior_available" in table:
        allowed = allowed & table.behavior_available.to_numpy(bool)
    target = future_switch_targets(table.choice_recorded, table.choice_actor, allowed)
    h, anchor = strict_histories(table.reward, table.choice_recorded,
                                 np.where(table.congruent, table.choice_recorded, -table.choice_recorded), allowed)
    result = table.copy()
    for col in target:
        result[col] = target[col]
    result["paper_history"], result["history_anchor"] = h, anchor
    if "behavior_available" in table:
        previous_known = allowed & np.r_[False, allowed[:-1]]
        result["previous_reward"] = result.previous_reward.where(previous_known, np.nan)
    return result


def blocked_partitions(neural_rows, n_behavior, folds=5, purge=5):
    """Whole behavioral intervals, including rows without neural activity."""
    ids = np.asarray(neural_rows, int)
    for fold, test_index in enumerate(np.array_split(np.argsort(ids), folds)):
        lo, hi = int(ids[test_index].min()), int(ids[test_index].max())
        full = np.arange(n_behavior)
        train_allowed = (full < lo - purge) | (full > hi + purge)
        test_allowed = (full >= lo) & (full <= hi)
        train_index = np.flatnonzero(train_allowed[ids])
        yield fold, train_index, test_index, train_allowed, test_allowed


def dependency_rows(t, endpoint):
    if endpoint < t + 1:
        return np.array([], int)
    return np.arange(t, endpoint + 1)
