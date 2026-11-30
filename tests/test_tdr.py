"""TDR behavioral semantics, signed QR geometry, and sequence isolation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project_neuro.nwb_qc import load_session
from project_neuro.tdr import (AXES, fit_tdr, positive_qr, weighted_regression,
                               vector_angle, gram_embedding)
from project_neuro.tdr_behavior import (future_switch_targets, strict_histories,
                                        verify_behavior_definitions, phase_behavior, blocked_partitions)
from project_neuro.tdr_workflow import episode_block_draw, classifier_covariates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tdr/Lalo_20230223"


def test_tdr_ols_coefficients_and_positive_diagonal_qr():
    rng = np.random.default_rng(42)
    target = rng.integers(0,2,120)
    choice = rng.choice([-1,1],120)
    beta = np.array([[2.,1.,7.],[-1.,3.,9.],[4.,-2.,10.],[1.,2.,3.]])
    x = np.column_stack([target,choice,np.ones(120)])
    y = x @ beta.T
    reg = weighted_regression(y,target,choice)
    np.testing.assert_allclose(reg['coefficients'],beta,atol=1e-12)
    np.testing.assert_allclose(reg['q']@reg['r'],beta[:,:2],atol=1e-12)
    np.testing.assert_allclose(reg['q'].T@reg['q'],np.eye(2),atol=1e-12)
    assert np.all(np.diag(reg['r'])>0)
    np.testing.assert_allclose(reg['axis'],beta[:,0]/np.linalg.norm(beta[:,0]),atol=1e-12)
    weighted = weighted_regression(y,target,choice,weights=rng.uniform(.1,2,120))
    np.testing.assert_allclose(weighted['coefficients'],beta,atol=1e-12)
    y[0,0]=np.nan
    with pytest.raises(ValueError):
        weighted_regression(y,target,choice)


def test_tdr_angles_retain_sign_and_do_not_force_joint_orthogonality():
    a,b,c=np.array([1.,0,0]),np.array([1.,1,0]),np.array([-1.,0,1])
    qa,_=positive_qr(np.column_stack([a,[0,0,1]]))
    qb,_=positive_qr(np.column_stack([b,[0,0,1]]))
    assert vector_angle(qa[:,0],qb[:,0])==pytest.approx(45)
    assert vector_angle(a,-a)==pytest.approx(180)
    assert vector_angle(a,b)+vector_angle(a,-b)==pytest.approx(180)
    assert vector_angle(a,np.array([0,1,0]))==pytest.approx(90)
    v=np.column_stack([a,b/np.linalg.norm(b),c/np.linalg.norm(c)])
    display=gram_embedding(v)
    np.testing.assert_allclose(display.T@display,v.T@v,atol=1e-12)
    with pytest.raises(ValueError):vector_angle(np.zeros(3),a)
    with pytest.raises(ValueError):positive_qr(np.column_stack([a,a]))


def test_tdr_paper_histories_require_congruent_contiguous_same_arena():
    reward=np.array([1,0,0,0,1,0,1,0,0])
    c0=np.array([1,1,1,1,-1,-1,1,1,1])
    c1=np.array([1,1,1,1,-1,1,-1,1,1])
    labels,anchors=strict_histories(reward,c0,c1)
    assert labels.tolist()==['1R','1NR','2NR','other','1R','other','other','other','other']
    np.testing.assert_array_equal(anchors[:3],[0,0,0])
    allowed=np.ones(9,bool);allowed[0]=False
    isolated,_=strict_histories(reward,c0,c1,allowed)
    assert isolated[1]==isolated[2]=='other'


def test_tdr_actor_reference_switch_differs_from_own_previous_choice():
    own=np.array([-1,-1,1,1,-1])
    actor=np.array([1,-1,1,1,-1])
    actor_target=future_switch_targets(own,actor)
    self_target=future_switch_targets(own,own)
    assert actor_target.switch_next.iloc[0]==1
    assert self_target.switch_next.iloc[0]==0
    assert actor_target.future_distance.iloc[0]==1
    assert actor_target.N_preswitch.iloc[0]==-1
    assert np.isnan(actor_target.switch_next.iloc[-1])
    assert np.isnan(actor_target.future_distance.iloc[-1])
    assert actor_target.switch_endpoint.iloc[-1]==-1


def test_tdr_targets_are_censored_and_invariant_to_heldout_future_behavior():
    own=np.array([-1,-1,-1,-1,-1,1,1,1])
    actor=own.copy()
    allow=np.array([1,1,1,1,0,0,0,0],bool)
    global_target=future_switch_targets(own,actor)
    train=future_switch_targets(own,actor,allow)
    assert np.isfinite(global_target.future_distance.iloc[0])
    assert np.isnan(train.future_distance.iloc[0])  # cannot assume -3 when switch is outside train
    own2=own.copy();actor2=actor.copy();own2[~allow]*=-1;actor2[~allow]*=-1
    changed=future_switch_targets(own2,actor2,allow)
    np.testing.assert_allclose(train.to_numpy(),changed.to_numpy(),equal_nan=True)


def test_tdr_original_behavior_mapping_and_sequence_safe_axes():
    path=ROOT/'data/raw/sub-Lalo_ses-20230223.nwb'
    if not path.exists():pytest.skip('local NWB regression')
    _,trials,_,_,_=load_session(path)
    source=pd.read_csv(ROOT/'data/reference/chen_2026/data/social_O_L/20230223/results/moog_events/trial_info.csv')
    behavior,proof=verify_behavior_definitions(trials,source)
    assert proof['stored_1R_incongruent_count']==58
    assert all(c['next_choice_flags_matched']==1021 for c in proof['switch_reconstruction'])
    rows=np.load(ROOT/'results/pca/Lalo_20230223/condition_pca_models.npz')['coverage_90__array_trial_rows']
    stored=np.load(ROOT/'results/dpca/Lalo_20230223/demixed_models.npz')['feedback_13__condition_means_hz']
    assert stored.shape==(13,2,2,6)  # identities come from the validated session, not dPCA axes
    rng=np.random.default_rng(1);counts=rng.poisson(3,(len(rows),7)).astype(float)
    for fold,train,test,ta,va in blocked_partitions(rows,len(behavior)):
        phase=phase_behavior(behavior,ta)
        changed=behavior.copy()
        changed.loc[~ta,'choice_recorded'] *= -1
        changed.loc[~ta,'choice_actor'] *= -1
        safe_changed=phase_behavior(changed,ta)
        np.testing.assert_allclose(phase.loc[ta,'N_preswitch'],safe_changed.loc[ta,'N_preswitch'],equal_nan=True)
        a=fit_tdr(counts[train],phase.iloc[rows[train]])
        altered_counts=counts.copy();altered_counts[test]+=1000
        b=fit_tdr(altered_counts[train],safe_changed.iloc[rows[train]])
        np.testing.assert_allclose(a.mean,b.mean)
        np.testing.assert_allclose(a.axes,b.axes)
        for t in rows[train]:
            end=int(phase.switch_endpoint.iloc[t])
            if end>=0:assert ta[t:end+1].all() and not va[t:end+1].any()
        cov=classifier_covariates(phase,rows[train],ta)
        assert cov.shape[1]==7  # excludes future target/endpoint/next flag
        break


def test_tdr_bootstrap_preserves_episode_clusters_and_trial_vectors():
    behavior=pd.DataFrame({'switch_endpoint':np.repeat(np.arange(20),5)})
    ix=episode_block_draw(behavior,np.random.default_rng(11))
    mult=np.bincount(ix,minlength=len(behavior))
    for block in range(7):
        select=(np.arange(20)//3==block).repeat(5)
        assert len(np.unique(mult[select]))==1


def test_saved_tdr_models_counts_positive_qr_and_signed_angles():
    assert (OUT/'tdr_models.npz').exists(),'Execute notebook 04 before artifact tests'
    a=np.load(OUT/'tdr_models.npz')
    identities=pd.read_csv(OUT/'population_identities.csv',dtype={'population':str})
    angle=pd.read_csv(OUT/'angles.csv',dtype={'population':str})
    rows=a['pop13__original_trial_rows'];assert len(rows)==879
    np.testing.assert_array_equal(rows,a['pop7__original_trial_rows'])
    for pop in ['13','7']:
        axes=a[f'pop{pop}__axes']
        assert axes.shape==(int(pop),3)
        for k,axis in enumerate(AXES):
            b,q,r=(a[f'pop{pop}__{axis}__{s}'] for s in ['coefficients','q','r'])
            np.testing.assert_allclose(q@r,b[:,:2],atol=1e-10)
            np.testing.assert_allclose(q.T@q,np.eye(2),atol=1e-10)
            assert np.all(np.diag(r)>0)
            np.testing.assert_allclose(axes[:,k],b[:,0]/np.linalg.norm(b[:,0]),atol=1e-10)
        for i,j in [(0,1),(0,2),(1,2)]:
            actual=angle[(angle.population==pop)&(angle.variant=='primary')&(angle.pair==f'{AXES[i]}__{AXES[j]}')].degrees.iloc[0]
            assert actual==pytest.approx(vector_angle(axes[:,i],axes[:,j]))
    source13=identities[identities.population=='13'].set_index('array_column').feature_index
    source7=identities[identities.population=='7'].sort_values('feature_index')
    matched=source13.loc[source7.array_column].to_numpy()
    for axis in AXES:
        np.testing.assert_allclose(a[f'pop13__{axis}__coefficients'][matched],a[f'pop7__{axis}__coefficients'],atol=1e-10)
    # Complete 600-ms counts, with real zeros preserved and no NaNs.
    for pop in ['13','7']:
        counts=a[f'pop{pop}__window_counts']
        assert np.isfinite(counts).all()
        np.testing.assert_allclose(counts,a[f'pop{pop}__bin_counts'].sum(1),atol=1e-12)


def test_saved_tdr_cv_has_no_cross_partition_behavioral_dependencies():
    status=json.loads((OUT/'run_status.json').read_text())
    assert status['status']=='complete' and status['blocked_95_status']=='blocked'
    dep=pd.read_csv(OUT/'cv_target_dependencies.csv')
    ledger=pd.read_csv(OUT/'cv_trial_ledger.csv')
    for (pop,fold),d in ledger.groupby(['population','fold']):
        train=set(d.loc[d.phase=='train','array_trial_row']);test=set(d.loc[d.phase=='test','array_trial_row'])
        assert not train.intersection(test)
        lo,hi=min(test),max(test)
        for r in dep[(dep.population==pop)&(dep.fold==fold)&dep.target_known].itertuples():
            if r.phase=='test':assert lo<=r.dependency_start<r.dependency_end<=hi
            else:assert r.dependency_end<lo-5 or r.dependency_start>hi+5
    pred=pd.read_csv(OUT/'heldout_switch_predictions.csv')
    assert pred.groupby(['population','model']).array_trial_row.nunique().eq(pred.groupby(['population','model']).size()).all()
    behavior=pred[pred.model=='behavior_only'].pivot(index='array_trial_row',columns='population',values='probability')
    np.testing.assert_allclose(behavior[7],behavior[13],atol=1e-12)
    assert np.isfinite(pred.probability).all()
