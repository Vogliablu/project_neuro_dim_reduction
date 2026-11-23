import importlib.util
from pathlib import Path
import numpy as np

p = Path(__file__).resolve().parents[1]/'scripts/04_population_analysis.py'
spec=importlib.util.spec_from_file_location('popanalysis',p)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_preswitch():
    got=m.preswitch(np.array([0,0,0,1,1,0,0]))
    np.testing.assert_array_equal(got[:5],[-3,-2,-1,-2,-1])
    assert np.isnan(got[5:]).all()


def test_anova_reconstruction():
    rng=np.random.default_rng(2)
    a=rng.standard_normal((7,2,2,8))
    effects=m.compute_anova_marginals(a)
    reconstruct=sum(effects.values())
    np.testing.assert_allclose(reconstruct,a,atol=1e-12)
    assert np.isclose(sum(np.sum(np.broadcast_to(e,a.shape)**2) for key,e in effects.items() if key),
                      np.sum((a-a.mean(axis=(1,2,3),keepdims=True))**2), rtol=1e-12)


def test_angles():
    assert np.isclose(m.angle(np.array([1.,0.]),np.array([0.,1.])),90.)
    assert np.isclose(m.angle(np.array([1.,0.]),np.array([1.,0.])),0.)


def test_axes_direction():
    rng=np.random.default_rng(3)
    n=400
    y=rng.integers(0,2,n).astype(float)
    c=rng.choice([-1.,1.],size=n)
    x=np.column_stack([4*y, 2*c, np.zeros(n)])+rng.normal(0,.2,(n,3))
    axis=m.regression_axis(x,y,c)
    assert axis[0]>0.98
