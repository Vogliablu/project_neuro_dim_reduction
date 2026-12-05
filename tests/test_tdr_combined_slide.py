import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from project_neuro.tdr_combined_slide import cohort_statistics,draw_pair
from project_neuro.tdr_presentation import ROOT,ACTOR,OBSERVER,sha

OUT=ROOT/'results/presentation_final/tdr_static'


def test_cohort_medians_use_same_recordings_and_paired_estimand():
    data=pd.read_csv(OUT/'tdr_combined_slide_recordings.csv')
    assert len(data)==43 and data.session.is_unique
    metadata=json.loads((OUT/'tdr_combined_slide.json').read_text())
    for summary in cohort_statistics(data):
        g=data[data.subject==summary['subject']]
        assert summary['actor_se_median_deg']==g[ACTOR].median()
        assert summary['observer_se_median_deg']==g[OBSERVER].median()
        assert summary['median_paired_contrast_deg']==np.median(g[OBSERVER]-g[ACTOR])
        assert set(summary['sessions'])==set(g.session)
        assert summary['actor_closer']==({'Lalo':16,'Offenbach':24}[summary['subject']])
    actual=metadata['animal_summaries'][0]
    assert not np.isclose(actual['difference_of_medians_deg'],actual['median_paired_contrast_deg'])


def test_arc_and_one_decimal_labels_match_medians():
    metadata=json.loads((OUT/'tdr_combined_slide.json').read_text())
    for field in ['actor_se_median_deg','observer_se_median_deg']:
        angle=metadata['animal_summaries'][0][field]
        fig,ax=plt.subplots()
        draw_pair(ax,angle,'Actor','blue')
        arc=next(p for p in ax.patches if isinstance(p,Arc))
        assert arc.theta2==angle
        assert f'{angle:.1f}°' in [t.get_text() for t in ax.texts]
        assert ax.get_aspect()==1
        plt.close(fig)


def test_no_unjustified_stars_or_source_changes():
    m=json.loads((OUT/'tdr_combined_slide.json').read_text())
    assert not m['stars_used'] and m['previous_artifacts_unchanged']
    assert m['primary_ci_above_zero']==26 and m['adjusted_ci_above_zero']==14
    data=pd.read_csv(OUT/'tdr_combined_slide_recordings.csv')
    assert data[[ACTOR,OBSERVER]].to_numpy().max()<m['y_range_degrees'][1]
    for name,value in m['inputs_sha256'].items():
        assert sha(ROOT/name)==value
    for name,value in m['numerical_sha256'].items():
        assert sha(OUT/name)==value
