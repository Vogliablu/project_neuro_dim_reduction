import numpy as np
import pandas as pd
from project_neuro.tdr_robustness import (behavioral_design,forward_indices,independent_columns,
    fit_readout,metrics,RELEASE,OUT)
from project_neuro.tdr_behavior import phase_behavior


def test_behavior_features_cannot_change_when_future_behavior_changes():
    b=pd.read_csv(RELEASE/'validation/sub-Lalo_ses-20230120/behavior.csv.gz')
    x=behavioral_design(b)
    changed=b.copy()
    changed.loc[100:,['reward','choice_recorded','choice_actor','captured_tokens','previous_reward']]=0
    pd.testing.assert_frame_equal(x.iloc[:100],behavioral_design(changed).iloc[:100])
    assert not {'N_preswitch','switch_next','switch_endpoint','future_distance','trial_duration'}&set(x.columns)
    np.testing.assert_array_equal(x.reward_two_back.iloc[2:],b.reward.iloc[:-2])


def test_forward_splits_and_supervised_axes_censor_future_dependencies():
    b=pd.read_csv(RELEASE/'validation/sub-Lalo_ses-20230120/behavior.csv.gz')
    rows=np.arange(len(b)-1)
    for _,tr,te,boundary in forward_indices(rows,len(b)):
        if not len(tr):continue
        assert rows[tr].max()<rows[te].min()-5
        allowed=np.arange(len(b))<boundary
        original=phase_behavior(b,allowed)
        changed=b.copy()
        changed.loc[~allowed,['choice_recorded','choice_actor']]*=-1
        safe=phase_behavior(changed,allowed)
        np.testing.assert_allclose(original.loc[allowed,'N_preswitch'],safe.loc[allowed,'N_preswitch'],equal_nan=True)
        assert (original.switch_endpoint[allowed]<boundary).all()


def test_identical_models_have_identical_probabilities_and_zero_increment():
    rng=np.random.default_rng(4)
    x=rng.normal(size=(120,3));x=np.c_[x,x[:,0],np.ones(120)]
    cols=independent_columns(x)
    assert cols.tolist()==[0,1,2]
    y=(x[:,0]+rng.normal(size=120)>0).astype(int)
    p=fit_readout(x[:,cols],y,.1).predict_proba(x[:,cols])[:,1]
    q=fit_readout(x[:,cols],y,.1).predict_proba(x[:,cols])[:,1]
    np.testing.assert_array_equal(p,q)
    neutral=fit_readout(np.c_[x[:,cols],np.zeros(len(y))],y,.1).predict_proba(np.c_[x[:,cols],np.zeros(len(y))])[:,1]
    np.testing.assert_allclose(p,neutral,atol=1e-12)
    result=metrics(y,p,q)
    assert result['delta_auc']==result['logloss_improvement']==0


def test_geometry_pairs_and_saved_forward_predictions_are_matched():
    matched=pd.read_csv(OUT/'geometry_matched.csv')
    assert len(matched)==43 and matched.session.is_unique
    np.testing.assert_array_equal(matched.n_base_trials_primary,matched.n_base_trials_adjusted)
    results=pd.read_csv(OUT/'prediction_results.csv')
    for key in results.loc[results.eligible,'session']:
        folder=OUT/'sessions'/key
        folds=pd.read_csv(folder/'folds.csv')
        good=folds[folds.status=='complete']
        assert (good.train_before_row<good.first_test_row).all()
        p=pd.read_csv(folder/'predictions.csv')
        assert p.row.is_unique and np.isfinite(p[['a','b']]).all().all()
        b=pd.read_csv(RELEASE/'validation'/key/'behavior.csv.gz')
        assert b.forecast_eligible.iloc[p.row].all()
        np.testing.assert_array_equal(p.truth,b.switch_next.iloc[p.row])
