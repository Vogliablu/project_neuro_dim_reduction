import numpy as np
import pytest

from project_neuro.presentation_analysis import windows,counts_at
from project_neuro.presentation_figures import fixed_basis
from project_neuro.tdr import vector_angle


def test_configurable_windows_and_half_open_event_counts():
    left,right=windows(0,3,.6,.1)
    assert len(left)==25 and left[-1]==2.4 and right[-1]==3
    assert np.array_equal(left[::3],windows(0,3,.6,.3)[0])
    anchor=np.array([8.013])
    spike=anchor[0]+np.array([0,.1,.6,.9,3])
    values=counts_at([spike],anchor,left,right)
    assert values[0,0,0]==2 and values[0,-1,0]==0
    with pytest.raises(ValueError):windows(0,1,0,.1)


def test_signed_angles_and_missing_vectors():
    v=np.array([1.,0.,0.])
    assert vector_angle(v,v)==0
    assert vector_angle(v,-v)==180
    assert vector_angle(v,np.roll(v,1))==90
    for bad in [np.zeros(3),np.array([np.nan,0,1])]:
        with pytest.raises(ValueError):vector_angle(v,bad)


def test_one_fixed_basis_has_known_energy_and_preserves_full_rank_geometry():
    rng=np.random.default_rng(23)
    basis=np.linalg.qr(rng.normal(size=(8,3)))[0]
    axes=np.stack([basis@np.linalg.qr(rng.normal(size=(3,3)))[0] for _ in range(5)])
    display,project,energy=fixed_basis(axes)
    np.testing.assert_allclose(display.T@display,np.eye(3),atol=1e-12)
    assert np.isclose(energy,1)
    for j in range(5):
        np.testing.assert_allclose(project[j].T@project[j],axes[j].T@axes[j],atol=1e-12)


def test_saved_baseline_matches_released_units_trials_and_axes():
    from project_neuro.presentation_analysis import OUT,RELEASE
    key='sub-Lalo_ses-20230120'
    with np.load(OUT/'tdr_temporal'/key/'feedback_good_mua.npz') as new,np.load(RELEASE/'tdr'/key/'good_mua/model.npz') as old:
        np.testing.assert_array_equal(new['unit_ids'],old['units'])
        np.testing.assert_array_equal(new['rows'],old['rows'])
        np.testing.assert_allclose(new['axes'][0],old['axes'],atol=1e-10)


def test_300ms_sensitivity_reproduces_previous_temporal_axes():
    from project_neuro.presentation_analysis import OUT
    from project_neuro.temporal_inputs import OUT as previous
    key='sub-Lalo_ses-20230120'
    with np.load(OUT/'tdr_temporal'/key/'feedback_good_mua.npz') as new,np.load(previous/'sessions'/key/'good_mua_models.npz') as old:
        np.testing.assert_array_equal(new['rows'],old['rows'])
        np.testing.assert_array_equal(new['unit_ids'],old['unit_ids'])
        np.testing.assert_allclose(new['axes'][::3],old['axes'],atol=1e-10)
