import json
from pathlib import Path
import numpy as np
import pandas as pd
from project_neuro.pca_full_feedback import (ROOT,RELEASE,SESSIONS,LEFT,RIGHT,CENTERS,
                                            covered_rows,count_windows,project)
OUT=ROOT/'results/presentation_final/pca_full_feedback'


def test_signed_event_coordinates_and_exact_half_open_spike_boundaries():
    np.testing.assert_allclose(LEFT[[0,29,30,32,59]],[-3,-.1,0,.2,2.9],atol=1e-15)
    np.testing.assert_allclose(CENTERS[[0,29,30,32,59]],[-2.95,-.05,.05,.25,2.95],atol=1e-15)
    anchor=np.array([100.])
    train=100+np.array([-3,-2.9,-.1,0,.2,.3,2.9,3])
    result=count_windows([train],anchor,LEFT,RIGHT)
    expected=[((train>=100+lo)&(train<100+hi)).sum() for lo,hi in zip(LEFT,RIGHT)]
    np.testing.assert_array_equal(result[0,:,0],expected)
    assert result.sum()==7  # +3 excluded, -3 included.


def test_unknown_or_incomplete_precoverage_is_excluded_for_whole_trial():
    np.testing.assert_array_equal(covered_rows(np.array([2.,3.,7.,8.]),(0.,10.)),[False,True,True,False])
    assert not covered_rows(np.array([5.]),None).any()


def test_same_basis_order_cohorts_and_matched_zoom():
    meta=json.loads((OUT/'metadata.json').read_text())
    assert meta['original_artifacts_unchanged']
    for item in meta['records']:
        key=item['recording']
        with np.load(RELEASE/'pca'/key/'good_mua/model.npz') as m:
            np.testing.assert_array_equal(item['units'],m['units'])
            np.testing.assert_array_equal(item['original_pca_rows'],m['rows'])
            with np.load(RELEASE/'validation'/key/'features.npz') as f:
                ix=pd.Index(f['feedback_rows']).get_indexer(item['full_rows'])
                cols=pd.Index(pd.read_csv(RELEASE/'validation'/key/'units.csv').unit_id).get_indexer(item['units'])
                response=f['feedback_counts'][ix][:,:,cols]*10.
            transformed=project(response,m)
            labels=pd.read_csv(RELEASE/'validation'/key/'behavior.csv.gz').iloc[item['full_rows']]
            full=pd.read_csv(OUT/(key+'_full_scores.csv'))
            for role in [0,1]:
                for reward in [0,1]:
                    keep=(labels.player.to_numpy()==role)&(labels.reward.to_numpy()==reward)
                    assert full[(full.role==role)&(full.reward==reward)].n_trials.eq(keep.sum()).all()
                    for pc in [1,2]:
                        q=full[(full.role==role)&(full.reward==reward)&(full.pc==pc)&(full.center_s>0)&(full.center_s<.6)]
                        np.testing.assert_allclose(q['mean'],transformed[keep,:,pc-1].mean(0),atol=1e-12)
        check=pd.read_csv(OUT/(key+'_zoom_validation.csv'))
        assert check.max_old_curve_reconstruction_error.max()<1e-12
        assert check.max_cohort_mean_difference.max()==0


def test_prefeedback_labels_are_eventual_outcomes_and_preserve_full_chronology():
    for key in SESSIONS:
        ledger=pd.read_csv(OUT/(key+'_trial_coverage.csv'))
        b=pd.read_csv(RELEASE/'validation'/key/'behavior.csv.gz').iloc[ledger.original_row]
        np.testing.assert_array_equal(ledger.reward,b.reward)
        np.testing.assert_array_equal(ledger.nwb_trial_id,b.nwb_trial_id)
        assert ledger.original_row.is_monotonic_increasing
        # Documented stage mixing is retained, not silently relabeled as known reward.
        assert (~ledger.full_prefeedback_within_hdf5).sum()>0
        assert (ledger.nwb_trial_start_relative_s>-3).sum()>0
    methods=(OUT/'METHODS.md').read_text()
    assert 'eventually receive reward' in methods
    assert 'No prospective decoding' in methods
