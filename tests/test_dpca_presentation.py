import json
import numpy as np
import pandas as pd
from PIL import Image

from project_neuro.dpca_presentation import ROOT,SOURCE,TIME_MS,curves,sha
from project_neuro.dpca import marginalize

OUT=ROOT/'results/presentation_final/dpca'


def test_curves_preserve_equal_weight_averages_of_released_scores():
    with np.load(SOURCE/'model.npz') as m:
        role,outcome,full=curves(m)
        np.testing.assert_allclose(role,m['role'][0].mean(1),atol=1e-12)
        np.testing.assert_allclose(outcome,m['outcome'][0].mean(0),atol=1e-12)
        # Averaging cancels every contrast involving the averaged factor.
        effects=marginalize(full['role'][None])
        for name,v in effects.items():
            if 'outcome' in name:
                np.testing.assert_allclose(v.mean(2),0,atol=1e-12)
        effects=marginalize(full['outcome'][None])
        for name,v in effects.items():
            if 'role' in name:
                np.testing.assert_allclose(v.mean(1),0,atol=1e-12)


def test_csv_labels_timing_and_plotted_values():
    data=pd.read_csv(OUT/'main_scores.csv')
    with np.load(SOURCE/'model.npz') as m:
        role,outcome,_=curves(m)
    for panel,conditions,values in [('social_role',['Actor','Observer'],role),
                                    ('reward_outcome',['Reward','No reward'],outcome)]:
        for condition,expected in zip(conditions,values):
            g=data[(data.panel==panel)&(data.condition==condition)]
            np.testing.assert_array_equal(g.center_ms,TIME_MS)
            np.testing.assert_array_equal(g.right_ms-g.left_ms,100)
            np.testing.assert_allclose(g.score,expected,atol=1e-12)


def test_metadata_and_source_artifacts_are_consistent():
    m=json.loads((OUT/'main_role_outcome.json').read_text())
    assert m['neurons']==17 and m['trials']==485
    assert m['condition_counts']==[[173,77],[161,74]]
    for name,value in m['inputs_sha256'].items():
        assert sha(ROOT/name)==value
    for name,value in m['numerical_sha256'].items():
        assert sha(OUT/name)==value
    old=json.loads((OUT/'preserved_artifacts.json').read_text())
    assert old['unchanged']
    for name,value in old['sha256'].items():
        assert sha(ROOT/name)==value
    assert Image.open(OUT/'main_role_outcome.png').size==(4800,2700)
