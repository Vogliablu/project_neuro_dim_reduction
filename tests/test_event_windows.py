import numpy as np
import pytest

from project_neuro.event_windows import bound_summary, check_split, raw_window_counts, reference_seconds
from project_neuro.tdr_behavior import blocked_partitions, future_switch_targets


def test_declared_reference_epoch_preserves_source_and_offset():
    source = np.array([18001., 18002.5])
    np.testing.assert_array_equal(reference_seconds(source, "1970-01-01T00:00:00-05:00"), [1., 2.5])
    np.testing.assert_array_equal(source, [18001., 18002.5])
    with pytest.raises(ValueError):
        reference_seconds(source, "1970-01-01T00:00:00")


def test_distinguish_trial_bound_direction_and_unknown_upper_bound():
    events = np.array([1., 2., 3.])
    assert bound_summary(events, np.array([1.1, 2., 2.]), lower=True)["violated"] == 1
    result = bound_summary(events, np.array([1., 1.9, np.nan]), lower=False)
    assert (result["violated"], result["missing"]) == (1, 1)
    assert result["max_s"] == pytest.approx(.1)


def test_direct_recount_has_correct_phase_and_counts_shared_spike_once():
    starts = np.array([.033, 2.017])
    spikes = np.sort(np.concatenate([start + np.array([-.001, .05, .1, .599, .6]) for start in starts]))
    train = [spikes]
    counts = raw_window_counts(train, starts, np.arange(7)/10)
    assert np.all(counts[:, :2, 0] == [1, 1])
    np.testing.assert_array_equal(counts.sum(axis=1), raw_window_counts(train, starts, [0,.6])[:,0])
    assert np.all(counts.sum(axis=1) == 3)
    overlapping = sum(raw_window_counts(train, starts, [offset, offset+.1]) for offset in np.arange(51)/100)
    assert np.all(overlapping[:,0] > counts.sum(axis=1))


def test_split_rejects_same_trial_and_overlapping_physical_support():
    starts, ends = np.array([0., 1., 2.]), np.array([2., 1.5, 3.])
    with pytest.raises(ValueError, match="Shared"):
        check_split(np.array([0]), np.array([0]), starts, ends)
    with pytest.raises(ValueError, match="Overlapping"):
        check_split(np.array([0]), np.array([1]), starts, ends)
    check_split(np.array([0]), np.array([2]), starts, ends)


def test_future_targets_censor_episode_crossing_a_block_boundary():
    own = np.ones(70)
    actor = own.copy()
    actor[36] = -1
    full = future_switch_targets(own,actor)
    assert full.switch_endpoint.iloc[20] == 37
    for _, train, test, allowed, _ in blocked_partitions(np.arange(70),70):
        if 20 in train and 37 in test:
            assert future_switch_targets(own,actor,allowed).switch_endpoint.iloc[20] == -1
            break
    else:
        pytest.fail("Fixture needs a future event across a fold boundary")
