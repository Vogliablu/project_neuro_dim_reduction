import numpy as np
import pandas as pd
import pytest

from project_neuro.corrected_models import training_qc
from project_neuro.population_data import match_source_behavior, verify_nonoverlapping_counts
from project_neuro.event_windows import raw_window_counts


def test_sparse_unit_reports_original_id_and_fold_without_removal():
    rows = np.arange(160)
    labels = np.c_[rows % 2, rows // 2 % 2]
    rates = np.random.default_rng(25).integers(3, size=(160, 6, 4)).astype(float)
    rates[32:, :, 1] = 0.
    with pytest.raises(ValueError, match=r'unit IDs \[73\] in outer fold 0'):
        training_qc(rates, labels, rows, np.array([50, 73, 89, 201]), 'pca')


def test_source_csv_requires_touched_tokens_and_verifies_join_by_identity():
    table = pd.DataFrame(dict(trial_num=[1,2], trial_idx=[42,7], player=[0,1],reward=[0,1],
                              choice_a0=[-1,1],choice_a1=[1,-1],touched_polls=[1,5]))
    labels = table.rename(columns={'trial_idx':'id'})
    assert match_source_behavior(table.iloc[::-1],labels).trial_idx.tolist() == [42,7]
    table.loc[0,'touched_polls'] = 2
    with pytest.raises(ValueError, match='touched_polls'):
        match_source_behavior(table, labels)


def test_exact_feedback_includes_left_excludes_right_at_non_grid_anchor():
    anchor = np.array([9.0045])
    edges = np.arange(7)/10
    trains = [anchor[0] + np.array([0, .1, .1, .23, .55, .6])]
    counts = raw_window_counts(trains, anchor, edges)
    assert counts[0,:,0].tolist() == [1,2,1,0,0,1]
    assert verify_nonoverlapping_counts(trains,anchor,counts,edges).item() == 5
    with pytest.raises(ValueError, match='Disjoint bins'):
        verify_nonoverlapping_counts(trains, anchor, counts + 1, edges)


def test_forward_prediction_is_invariant_to_later_block_and_final_duration(tmp_path):
    from project_neuro.corrected_audit import OUT
    from project_neuro.corrected_models import forecast
    session = 'sub-Lalo_ses-20230120'
    source = OUT/'validation'/session
    model = OUT/'tdr'/session/'good_mua'
    baseline = pd.read_csv(model/'forecasts.csv')
    folds = pd.read_csv(model/'forecast_folds.csv')
    later_start = int(folds.loc[folds.fold == 4, 'first_test_row'].item())
    behavior = pd.read_csv(source/'behavior.csv.gz')
    behavior['trial_duration'] = 1e6
    behavior['N_preswitch'] = 17  # Phase-local targets must be reconstructed.
    behavior.loc[later_start:, 'choice_recorded'] *= -1
    with np.load(source/'features.npz') as features:
        rows = features['feedback_rows']
        counts = features['tdr_counts']
    counts[rows >= later_start] += 27
    forecast(counts, behavior, rows, tmp_path)
    changed = pd.read_csv(tmp_path/'forecasts.csv')
    earlier = baseline[baseline.fold == 3]
    assert len(earlier) > 0
    pd.testing.assert_frame_equal(earlier.reset_index(drop=True),
                                  changed[changed.fold == 3].reset_index(drop=True),
                                  atol=1e-10, rtol=0)


@pytest.mark.parametrize('subject', ['Lalo','Offenbach'])
def test_january_pilot_reproduces_archived_event_extractions(subject):
    from project_neuro.corrected_audit import OUT, ROOT
    session = f'sub-{subject}_ses-20230120'
    source = OUT/'validation'/session
    old = ROOT/'results/full_dataset_event_validation'
    units = pd.read_csv(source/'units.csv')
    behavior = pd.read_csv(source/'behavior.csv.gz')
    with np.load(source/'features.npz') as features:
        for event in ('navigation','feedback'):
            for pop in ('good','good_mua'):
                columns = np.flatnonzero(units.quality.eq('good') | (pop == 'good_mua'))
                rows = features[event+'_rows']
                with np.load(old/f'{session}_pca_{event}_{pop}.npz') as reference:
                    np.testing.assert_array_equal(reference['trial_id'], behavior.nwb_trial_id.iloc[rows])
                    np.testing.assert_array_equal(reference['unit_id'], units.unit_id.iloc[columns])
                    np.testing.assert_array_equal(reference['actor'], behavior.player.iloc[rows])
                    np.testing.assert_array_equal(reference['reward'], behavior.reward.iloc[rows])
                    np.testing.assert_array_equal(reference['counts'], features[event+'_counts'][:,:,columns])
