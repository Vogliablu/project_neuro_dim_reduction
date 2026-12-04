import numpy as np
import pandas as pd
import pytest

from project_neuro.temporal_tdr import (START, STOP, bootstrap_axes, designs, episode_weights, geometry,
                                        normalized_fit, sliding_counts)
from project_neuro.tdr import fit_tdr
from project_neuro.temporal_inputs import OUT, RELEASE


def test_half_open_feedback_windows_at_off_grid_event():
    for anchor in [0.,24.013]:
        train=anchor+np.array([-.01,0,.3,.6,.9,2.4,2.7,3.])
        counts=sliding_counts([train],np.array([anchor]))[0,:,0]
        expected=[((train>=anchor+lo)&(train<anchor+hi)).sum() for lo,hi in zip(START,STOP)]
        np.testing.assert_array_equal(counts,expected)
        assert counts[0]==2 and counts[-1]==2


def test_temporal_weighted_ols_matches_three_original_regressions_and_signed_qr():
    rng=np.random.default_rng(43)
    n=420
    b=pd.DataFrame(dict(choice_actor=rng.choice([-1,1],n),player=rng.integers(2,size=n),
                        I_unrewarded=rng.integers(2,size=n),N_preswitch=-rng.integers(1,4,size=n),
                        switch_endpoint=np.repeat(np.arange(n//3),3)))
    x=rng.poisson(2,size=(n,3,6)).astype(float)
    w=episode_weights(b,2)
    np.testing.assert_array_equal(w[:,::3],w[:,1::3])
    axes,fail=bootstrap_axes(x,b,w)
    assert not fail.any()
    for j in range(3):
        ix=np.repeat(np.arange(n),w[0].astype(int))
        m=normalized_fit(x[ix,j],b.iloc[ix],x[ix,0].mean(0),x[ix,0].std(0))
        np.testing.assert_allclose(axes[0,j],m.axes,atol=1e-10)
    first=fit_tdr(x[:,0],b)
    ref=normalized_fit(x[:,0],b,x[:,0].mean(0),x[:,0].std(0))
    np.testing.assert_allclose(first.axes,ref.axes)
    orth=np.linalg.qr(rng.normal(size=(6,6)))[0]
    np.testing.assert_allclose(geometry(orth@ref.axes),geometry(ref.axes),atol=1e-10)
    x[:,1,3]=0
    assert (bootstrap_axes(x,b,w)[1][:,1]==1).all()
    with pytest.raises(ValueError,match='constant neural feature'):
        normalized_fit(x[:,1],b,x[:,0].mean(0),x[:,0].std(0))


def test_zero_target_cannot_generate_an_interpretable_direction():
    # Every design cell has identical neural responses within role and choice.
    cells=np.array([(r,o,c,d) for r in [0,1] for o in [0,1] for c in [-1,1] for d in [-1,-2,-3]]*15)
    b=pd.DataFrame(cells,columns=['player','I_unrewarded','choice_actor','N_preswitch'])
    z=np.stack([cells[:,2],cells[:,2]*2,cells[:,2]*3],axis=1)
    _,fail=bootstrap_axes(z[:,None,:],b,np.ones((1,len(b))))
    assert np.all(fail==4)


def test_pilot_identity_and_source_counts():
    key='sub-Lalo_ses-20230120'
    with np.load(OUT/'sessions'/key/'responses.npz') as x, np.load(RELEASE/'validation'/key/'features.npz') as old:
        np.testing.assert_array_equal(x['rows'],old['feedback_rows'])
        np.testing.assert_array_equal(x['counts'][:,0],old['tdr_counts'])
        units=pd.read_csv(RELEASE/'validation'/key/'units.csv')
        np.testing.assert_array_equal(x['unit_ids'],units.unit_id)


def test_choice_search_matches_exact_unrounded_multibin_constraints():
    from project_neuro.spike_validation import feasible_starts
    from project_neuro.temporal_choice import possible_starts,cumulative
    t=np.random.default_rng(3).uniform(0,15,320)
    t.sort()
    counts=np.diff(np.searchsorted(t,3.12+np.arange(61)/10))
    expected=feasible_starts(t,counts,.1,2.95,3.35)
    assert len(expected)==1
    np.testing.assert_allclose(possible_starts(np.r_[-np.inf,t,np.inf],cumulative(counts),2.95,3.35),expected,atol=1e-12)


def test_prechoice_history_precedes_role_and_outcome_and_phase_targets_are_censored():
    from project_neuro.temporal_choice import previous_variables
    from project_neuro.tdr_behavior import phase_behavior
    b=pd.read_csv(RELEASE/'validation/sub-Lalo_ses-20230120/behavior.csv.gz')
    original=previous_variables(b)
    changed=b.copy()
    changed.loc[75:,['player','I_unrewarded','choice_actor','N_preswitch']]=0
    pd.testing.assert_frame_equal(original.iloc[:76],previous_variables(changed).iloc[:76])
    assert original.iloc[0].isna().all()
    allow=np.arange(len(b))<75
    phase=phase_behavior(b,allow)
    assert (phase.switch_endpoint[allow]<75).all()
    assert np.isnan(phase.N_preswitch.iloc[74])
