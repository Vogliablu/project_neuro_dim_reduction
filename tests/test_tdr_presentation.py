import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from project_neuro.tdr import vector_angle
from project_neuro.tdr_presentation import ROOT,ACTOR,OBSERVER,draw_pair,paired_summary,sha

OUT=ROOT/'results/presentation_final/tdr_static'


def test_paired_summary_uses_recording_differences_and_all_eligible_sessions():
    t=pd.read_csv(OUT/'paired_recording_angles.csv')
    assert t.session.is_unique and len(t)==43
    np.testing.assert_allclose(t.delta_degrees,t[OBSERVER]-t[ACTOR],atol=1e-12)
    summary=paired_summary(t).set_index('subject')
    assert (summary.recordings==[19,24]).all()
    assert (summary.actor_closer==[16,24]).all()
    for sub,g in t.groupby('subject'):
        assert np.isclose(summary.loc[sub,'median_paired_difference_deg'],np.median(g[OBSERVER]-g[ACTOR]))
    pd.testing.assert_frame_equal(summary.reset_index(),pd.read_csv(OUT/'animal_summary.csv'))


def test_each_pair_diagram_preserves_only_its_own_neural_angle():
    example=pd.read_csv(OUT/'example_angles.csv').iloc[0]
    for field,label in [(ACTOR,'Actor'),(OBSERVER,'Observer')]:
        fig,ax=plt.subplots()
        angle=example[field]
        draw_pair(ax,angle,label,'blue')
        arc=next(p for p in ax.patches if isinstance(p,Arc))
        assert arc.theta2==angle
        arrows=[text for text in ax.texts if getattr(text,'arrow_patch',None) is not None]
        assert len(arrows)==2
        np.testing.assert_allclose(vector_angle(np.array(arrows[0].xy),np.array(arrows[1].xy)),angle,atol=1e-12)
        assert ax.get_aspect()==1
        plt.close(fig)


def test_metadata_and_supplement_preserve_original_values():
    meta=json.loads((OUT/'paired_recordings.json').read_text())
    for name,expected in meta['inputs_sha256'].items():
        assert sha(ROOT/name)==expected
    for name,expected in meta['data_sha256'].items():
        assert sha(OUT/name)==expected
    intervals=pd.read_csv(OUT/'recording_bootstrap_intervals.csv')
    assert intervals.session.is_unique and len(intervals)==43
    assert {'delta_ci_low','delta_ci_high','n_valid','n_attempted'}<=set(intervals.columns)
    original=json.loads((OUT/'preserved_artifacts.json').read_text())
    assert original['unchanged']
    for name,expected in original['sha256'].items():
        assert sha(ROOT/name)==expected
