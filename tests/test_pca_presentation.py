"""Numerical and fresh-directory checks for the PCA slide generator."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from PIL import Image

from project_neuro.pca_presentation import (ROOT,RELEASE,SESSIONS,LEFT,project,block_bands,digest)

OUTPUT=ROOT/'results/presentation_final/pca'


def test_saved_variance_and_unchanged_released_pca():
    manifest=json.loads((OUTPUT/'prior_artifacts_verified.json').read_text())
    assert manifest['unchanged']
    for name,checksum in manifest['sha256'].items():
        assert digest(ROOT/name)==checksum
    for key in SESSIONS:
        s=pd.read_csv(OUTPUT/(key+'_spectrum.csv'))
        meta=json.loads((OUTPUT/(key+'_metadata.json')).read_text())
        with np.load(RELEASE/'pca'/key/'good_mua/model.npz') as m:
            np.testing.assert_allclose(s.variance_pct,100*m['eigenvalues']/m['eigenvalues'].sum())
            np.testing.assert_allclose(s.cumulative_pct,s.variance_pct.cumsum())
            assert np.isclose(s.variance_pct.sum(),100)
            for pc in [1,2,3]:
                assert np.isclose(meta[f'pc{pc}_pct'],s.variance_pct.iloc[pc-1])
            assert np.isclose(meta['pc12_pct'],s.variance_pct[:2].sum())
            assert np.isclose(meta['pc123_pct'],s.variance_pct[:3].sum())


def test_same_basis_labels_and_centers_reproduce_released_condition_means():
    for key in SESSIONS:
        t=pd.read_csv(OUTPUT/(key+'_timecourses.csv'))
        b=pd.read_csv(RELEASE/'validation'/key/'behavior.csv.gz')
        meta=json.loads((OUTPUT/(key+'_metadata.json')).read_text())
        rows=np.array(meta['original_rows'])
        np.testing.assert_array_equal(meta['trial_ids'],b.nwb_trial_id.iloc[rows])
        np.testing.assert_array_equal(meta['feedback_anchors_s'],b.feedback_s.iloc[rows])
        with np.load(RELEASE/'pca'/key/'good_mua/model.npz') as m:
            for role in [0,1]:
                for reward in [0,1]:
                    q=t[(t.role==role)&(t.reward==reward)]
                    assert q.trials.eq(((b.player.iloc[rows]==role)&(b.reward.iloc[rows]==reward)).sum()).all()
                    pc=q.pivot(index='center_s',columns='pc',values='mean')
                    np.testing.assert_allclose(pc.to_numpy()[::10],m['trajectories'][1-role,1-reward,5:,:3],atol=1e-10)
                    np.testing.assert_allclose(pc.index.to_numpy(),LEFT+.05)
                    np.testing.assert_allclose(q.right_s-q.left_s,.1,atol=1e-15)


def test_figure_metadata_matches_exported_data():
    for path in OUTPUT.glob('[ABCS]*.json'):
        m=json.loads(path.read_text())
        assert m['session'] in SESSIONS and m['seed']==2026 and m['bootstrap_draws']==500
        for name,checksum in m['numerical_csv_sha256'].items():
            assert digest(OUTPUT/name)==checksum
        img=Image.open(path.with_suffix('.png'))
        assert img.size==(4800,2700)
        assert np.isclose(img.info['dpi'][0],300,atol=.05)
        assert path.with_suffix('.svg').is_file()


def test_fixed_projection_and_trial_block_resampling_are_reproducible():
    rng=np.random.default_rng(21)
    scores=rng.normal(size=(80,51,3))
    rows=np.arange(80)
    labels=np.c_[rows%2,rows//2%2]
    first=block_bands(scores,labels,rows,draws=20)
    pd.testing.assert_frame_equal(first,block_bands(scores,labels,rows,draws=20))
    model=dict(mean=np.array([2.,3.]),scale=np.array([2.,4.]),center=np.array([.1,-.2]),components=np.eye(2))
    x=np.array([[4.,7.]])
    np.testing.assert_allclose(project(x,model),[[.9,1.2]])


def test_generator_reconstructs_in_fresh_directory_without_plot_caches(tmp_path):
    command=[str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/24_pca_presentation.py'),
             '--output',str(tmp_path/'clean'),'--tables-only','--draws','20']
    result=subprocess.run(command,cwd=tmp_path,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    for key in SESSIONS:
        regenerated=pd.read_csv(tmp_path/'clean'/(key+'_timecourses.csv'))
        reference=pd.read_csv(OUTPUT/(key+'_timecourses.csv'))
        np.testing.assert_allclose(regenerated['mean'],reference['mean'],atol=1e-12)
        metadata=json.loads((tmp_path/'clean'/(key+'_metadata.json')).read_text())
        assert metadata['source_data_unchanged']
    assert not list((tmp_path/'clean').glob('*.png'))
