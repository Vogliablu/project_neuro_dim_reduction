"""Check physical event intervals independently of the presentation extraction code."""
import importlib.util
import json
import numpy as np
import pandas as pd
from project_neuro.corrected_audit import ROOT,OUT as BASE
from project_neuro.pca_presentation import LEFT,WIDTH
from project_neuro.dpca_presentation import TIME_MS

spec=importlib.util.spec_from_file_location('timing_audit',ROOT/'scripts/27_verify_feedback_timing.py')
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_requested_centers_have_exact_postfeedback_half_open_support():
    anchor=100.
    edges=np.arange(7)/10
    train=anchor+np.array([-.3,-.1,0,.05,.1,.2,.25,.3,.4,.5,.55,.6])
    counts=audit.independent_counts([train],np.array([anchor]),edges[:-1],edges[1:])
    expected=np.array([((train>=anchor+lo)&(train<anchor+hi)).sum() for lo,hi in zip(edges[:-1],edges[1:])])
    np.testing.assert_array_equal(counts[0,:,0],expected)
    np.testing.assert_array_equal(TIME_MS,[50,150,250,350,450,550])
    np.testing.assert_allclose((LEFT[::10]+WIDTH/2)*1000,TIME_MS,atol=1e-12)
    assert np.all(edges[:-1]>=0) and edges[-1]==.6


def test_dense_counting_preserves_actual_absolute_right_arithmetic():
    anchor=1000.013
    left=np.array([.22])
    # Exercise a spike exactly on the production right boundary.
    right=(anchor+left[0])+.1
    counts=audit.independent_counts([np.array([right-1e-5,right])],np.array([anchor]),left,left+.1,successive_right=True)
    assert counts.item()==1


def test_source_reconstruction_and_shift_diagnostic():
    out=ROOT/'results/presentation_audit'
    result=json.loads((out/'feedback_timing_checks.json').read_text())
    assert result['verdict']=='A' and result['original_artifacts_unchanged']
    assert result['integer_disagreements']==0
    assert result['shifted_300ms_disagreements']>0
    assert result['max_pca_projection_error']<1e-12
    assert result['max_dpca_figure_error']<1e-12
    samples=pd.read_csv(out/'feedback_spike_examples.csv')
    with np.load(BASE/'validation'/audit.KEY/'features.npz') as features:
        for record in samples.itertuples():
            i=np.flatnonzero(features['feedback_rows']==record.original_row).item()
            # Both primary models include all 17 exported units on this date.
            np.testing.assert_array_equal(np.fromstring(record.counts_all_units,sep=' ',dtype=int),
                                          features['feedback_counts'][i,(record.plotted_ms-50)//100])
            assert np.isclose(record.absolute_left_s-record.feedback_s,(record.plotted_ms-50)/1000,atol=1e-10)
