"""Independent source-spike reconstruction for the final PCA and dPCA timing audit."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

import h5py
import numpy as np
import pandas as pd
from project_neuro.corrected_audit import ROOT,OUT as BASE
from project_neuro.dataset_audit import local_nwb
from project_neuro.dpca import condition_tensor

KEY='sub-Lalo_ses-20230120'
OUT=ROOT/'results/presentation_audit'
CENTERS=np.arange(50,600,100)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_counts(trains,anchors,left,right,successive_right=False):
    """Count via Boolean membership on cropped source spikes, independently of extraction helpers."""
    result=np.empty((len(anchors),len(left),len(trains)),dtype=np.int64)
    for row,anchor in enumerate(anchors):
        lo=anchor+np.asarray(left)
        hi=lo+.1 if successive_right else anchor+np.asarray(right)
        for unit,train in enumerate(trains):
            selected=train[(train>=lo.min())&(train<hi.max())]
            result[row,:,unit]=((selected[:,None]>=lo)&(selected[:,None]<hi)).sum(0)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    protected=[p for folder in [ROOT/'results/presentation_final/pca',ROOT/'results/presentation_final/dpca',
                                BASE/'pca',BASE/'dpca'] for p in folder.rglob('*') if p.is_file()]
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    base=BASE/'validation'/KEY
    audit=pd.read_csv(base/'audit.csv',dtype={'nwb_crc32':str}).iloc[0]
    b=pd.read_csv(base/'behavior.csv.gz')
    hdf5,=(ROOT/'data/binned_47_corrected').rglob(KEY+'_binned.h5')
    assert sha(hdf5)==audit.binned_sha256
    with h5py.File(hdf5) as h:
        hids=h['trials/id'][:]
        hr=pd.Index(hids).get_indexer(b.nwb_trial_id)
        assert (hr>=0).all()
        anchors=h['trials/fdbk_time'][:][hr]
        hunit=h['units/unit_id'][:]
        formula=str(h.attrs['feedback_formula'])
        width=float(h.attrs['bin_width_s']);step=float(h.attrs['bin_step_s'])
        np.testing.assert_array_equal(anchors,b.feedback_s)
    with ZipFile(ROOT/'data/drive/neural_preprocessed_data-001.zip') as z:
        member=z.getinfo(audit.nwb_member)
        assert f'{member.CRC:08x}'==audit.nwb_crc32
        with local_nwb(z,member) as (path,_),h5py.File(path) as n:
            ids=n['units/id'][:]
            ends=n['units/spike_times_index'][:]
            spikes=n['units/spike_times'][:]
            trains_all=np.split(spikes,ends[:-1])
            np.testing.assert_array_equal(n['intervals/trials/id'][:],b.nwb_trial_id)
            np.testing.assert_array_equal(n['intervals/trials/reward'][:],b.reward)
            np.testing.assert_array_equal(n['intervals/trials/player'][:],b.source_player)
            g=n['processing/ecephys/fdbk']
            nwb=dict(shape=list(g['data'].shape),bin_width_ms=float(g.attrs['bin_width_in_milliseconds']),
                     first_bin_ms=float(g.attrs['milliseconds_from_event_to_first_bin']),
                     event_timestamps=g['event_timestamps'][:].tolist())
    dp=np.load(BASE/'dpca'/KEY/'good_mua/model.npz')
    pc=np.load(BASE/'pca'/KEY/'good_mua/model.npz')
    np.testing.assert_array_equal(pc['units'],dp['units'])
    assert np.isin(dp['units'],hunit).all()
    trains=[trains_all[i] for i in pd.Index(ids).get_indexer(dp['units'])]
    drows=dp['rows'];prows=pc['rows']
    left=np.arange(6)/10;right=np.arange(1,7)/10
    source=independent_counts(trains,anchors[drows],left,right)
    shifted=independent_counts(trains,anchors[drows],left-.3,right-.3)
    with np.load(base/'features.npz') as f:
        ix=pd.Index(f['feedback_rows']).get_indexer(drows)
        unitcols=pd.Index(pd.read_csv(base/'units.csv').unit_id).get_indexer(dp['units'])
        saved=f['feedback_counts'][ix][:,:,unitcols]
    np.testing.assert_array_equal(source,saved)
    tensor,cells=condition_tensor((source*10-dp['mean'])/dp['scale'],b.iloc[drows][['player','reward']].to_numpy())
    np.testing.assert_allclose(tensor,dp['tensor'],atol=1e-12)
    derrors=[]
    dtable=pd.read_csv(ROOT/'results/presentation_final/dpca/main_scores.csv')
    for name,axis,conditions,panel in [('role',1,['Actor','Observer'],'social_role'),
                                       ('outcome',0,['Reward','No reward'],'reward_outcome')]:
        scores=(dp['decoder_'+name]@(tensor-dp['center']).reshape(len(trains),-1)).reshape(dp[name].shape)
        np.testing.assert_allclose(scores,dp[name],atol=1e-12)
        reduced=scores[0].mean(axis=axis)
        for j,label in enumerate(conditions):
            data=dtable[(dtable.panel==panel)&(dtable.condition==label)]
            np.testing.assert_array_equal(data.center_ms,CENTERS)
            np.testing.assert_allclose(reduced[j],data.score,atol=1e-12)
            derrors.append(np.max(abs(reduced[j]-data.score.to_numpy())))
    dense_left=np.arange(51)/100
    alternate=independent_counts(trains,anchors[prows],dense_left,dense_left+.1)
    dense=independent_counts(trains,anchors[prows],dense_left,dense_left+.1,successive_right=True)
    selected=pd.Index(drows).get_indexer(prows)
    np.testing.assert_array_equal(dense[:,::10],saved[selected])
    projected=((dense*10-pc['mean'])/pc['scale']-pc['center'])@pc['components'][:3].T
    ptable=pd.read_csv(ROOT/'results/presentation_final/pca'/(KEY+'_timecourses.csv'))
    perror=[]
    profile=[]
    for role in [1,0]:
        for reward in [1,0]:
            keep=(b.player.to_numpy()[prows]==role)&(b.reward.to_numpy()[prows]==reward)
            mean=projected[keep].mean(0)
            rate=(dense[keep]*10).mean((0,2))
            for component in [1,2,3]:
                data=ptable[(ptable.role==role)&(ptable.reward==reward)&(ptable.pc==component)]
                np.testing.assert_allclose(data.center_s,dense_left+.05,atol=1e-15)
                np.testing.assert_allclose(data['mean'],mean[:,component-1],atol=1e-12)
                perror.append(np.max(abs(data['mean'].to_numpy()-mean[:,component-1])))
            profile.extend(dict(role=role,reward=reward,center_ms=1000*(dense_left[t]+.05),
                                pc1=mean[t,0],population_mean_rate_hz=rate[t]) for t in range(51))
    profile=pd.DataFrame(profile)
    profile.to_csv(OUT/'feedback_response_profile.csv',index=False)
    example=[]
    for row in prows[:4]:
        for center in [50,150,250,350,550]:
            lo=(center-50)/1000
            example.append(dict(original_row=row,trial_id=int(b.nwb_trial_id.iloc[row]),feedback_s=anchors[row],
                plotted_ms=center,absolute_left_s=anchors[row]+lo,absolute_right_s=anchors[row]+lo+.1,
                counts_all_units=' '.join(map(str,dense[np.flatnonzero(prows==row)[0],int(round(lo*100))]))))
    pd.DataFrame(example).to_csv(OUT/'feedback_spike_examples.csv',index=False)
    result=dict(verdict='A',recording=KEY,neurons=len(trains),pca_trials=len(prows),dpca_trials=len(drows),
        exact_integer_cells=source.size,integer_disagreements=int((source!=saved).sum()),
        shifted_300ms_disagreements=int((shifted!=saved).sum()),dense_pca_cells=dense.size,dense_alternate_parenthesization_differing_cells=int((dense!=alternate).sum()),
        max_pca_projection_error=float(max(perror)),max_dpca_figure_error=float(max(derrors)),
        nwb_original_array=nwb,hdf5_width_s=width,hdf5_step_s=step,feedback_formula=formula,
        hdf5_path=str(hdf5.relative_to(ROOT)),hdf5_sha256=sha(hdf5),nwb_member=member.filename,nwb_crc32=audit.nwb_crc32,
        projection_tolerance=1e-12,original_artifacts_unchanged=before=={name:sha(ROOT/name) for name in before})
    assert result['original_artifacts_unchanged']
    peak=profile[(profile.role==1)&(profile.reward==1)].sort_values('pc1').iloc[-1]
    result['actor_reward_pc1_peak_center_ms']=float(peak.center_ms)
    result['actor_reward_pc1_peak_support_ms']=[float(peak.center_ms-50),float(peak.center_ms+50)]
    (OUT/'feedback_timing_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    report(result)


def report(r):
    text=f"""# Feedback timing verification

**Verdict A. Both specified presentation figures use 0–600 ms after corrected feedback.** The ±300 ms claim is inconsistent with the source-spike reconstruction for these figures. Plotted coordinates are response-bin centers. No 300 ms temporal shift was applied.

| Figure | Actual source | Time zero | First / last response intervals | Plotted centers | Reconstruction |
|---|---|---|---|---|---|
| PCA, Lalo January 20 | NWB units/spike_times by saved unit ID; corrected HDF5 trials/fdbk_time | Stored corrected fdbk_time | [0,100) / [500,600) ms | 50–550 ms every 10 ms | All {r['dense_pca_cells']:,} dense trial/time/unit counts reconstructed; saved every-tenth counts exact; maximum mean-score error {r['max_pca_projection_error']:.3g} |
| dPCA, same recording | Released features feedback_counts, independently recounted from the same NWB spikes and HDF5 fdbk_time | Same stored fdbk_time | [0,100) / [500,600) ms | 50,150,250,350,450,550 ms | All {r['exact_integer_cells']:,} six-bin integer counts exact; maximum two-curve score error {r['max_dpca_figure_error']:.3g} |

## Independent numerical evidence

The new audit scripts/27_verify_feedback_timing.py reads original ragged spike timestamps, indexes units by saved ID, maps corrected HDF5 trial IDs to behavioral chronology, and reads fdbk_time directly. It does not call either presentation generator or the existing event-window counting helper. Within cropped source spike trains it uses explicit Boolean membership in each half-open interval. It reconstructs all 485 dPCA trials and all 452 PCA trials, each with 17 units.

The dense generator computes absolute right = (feedback + relative left) + 0.1. This verifier follows that exact floating-point endpoint construction. Computing feedback + (relative left + 0.1) instead changes {r['dense_alternate_parenthesization_differing_cells']} dense count cells when a source spike lies at a floating-point boundary. That arithmetic-order effect is on the order of timestamp rounding and does not imply a 300 ms shift. The production operation was preserved; no tolerance was added to integer counts.

Integer mismatch count for the actual six post-feedback bins is {r['integer_disagreements']}. Applying the alternative −300 ms shift changes {r['shifted_300ms_disagreements']:,} of those same {r['exact_integer_cells']:,} cells. Reconstruction uses exact integer equality and 10⁻¹² absolute projection tolerance. HDF5 SHA-256 and archive member CRC are checked against the corrected source inventory. feedback_timing_checks.json contains exact provenance and measured errors. feedback_spike_examples.csv gives absolute source boundaries and complete count vectors for four original trials at the five requested times.

| Plotted center | Source interval relative to corrected feedback |
|---|---|
| +50 ms | [0,100) ms |
| +150 ms | [100,200) ms |
| +250 ms | [200,300) ms |
| +350 ms | [300,400) ms |
| +550 ms | [500,600) ms |

## Exact source files

- Corrected HDF5 source is {r['hdf5_path']}, field trials/fdbk_time.
- Raw spike source is data/drive/neural_preprocessed_data-001.zip, member {r['nwb_member']}, fields units/spike_times, units/spike_times_index and units/id.
- Saved counts are results/full_dataset_corrected/validation/sub-Lalo_ses-20230120/features.npz, fields feedback_counts and feedback_rows.
- The fixed fits are model.npz under results/full_dataset_corrected/pca/sub-Lalo_ses-20230120/good_mua/ and the corresponding dpca directory.
- Compared plotted numerical values are results/presentation_final/pca/sub-Lalo_ses-20230120_timecourses.csv and results/presentation_final/dpca/main_scores.csv.

## Pipeline trace

scripts/24_pca_presentation.py invokes pca_presentation.prepare. That function uses the corrected HDF5 feedback timestamps in NWB trial-ID order, obtains source spike trains by original unit IDs, and explicitly counts [fdbk_time + left, fdbk_time + left + .1). left ranges from 0 to .5 in .01 s steps. The existing PCA mean, SD, model center and components transform these rate vectors unchanged. Those subtractions are neural amplitude centering, with no operation on time. The final condition means preserve recorded-animal role and reward labels. The 452-trial cohort is the original joint navigation/feedback PCA cohort.

The upstream corrected_audit.audit_one calls physical_window_ledger and raw_window_counts with EDGES['feedback']=0,.1,...,.6. Corrected HDF5 fdbk_time is the event anchor. feedback_rows and feedback_counts preserve original rows and all unit columns. scripts/25_dpca_presentation.py reads six bins from those features, uses the released 485 rows and 17 units, applies the stored per-neuron mean/SD, reconstructs equal-weight condition means and subtracts the model's neuron-wise grand center. The released decoder projects the full centered condition tensor. The role panel averages reward/no-reward cells equally and the outcome panel averages roles equally. This audit rebuilt the tensor from source counts and reproduced both saved full-condition projections and the final two-curve CSV. Neural centering changes amplitudes only.

## Original NWB versus corrected export

The original processing/ecephys/fdbk/data array has shape {r['nwb_original_array']['shape']}. Its declared first bin is {r['nwb_original_array']['first_bin_ms']:g} ms, bin width {r['nwb_original_array']['bin_width_ms']:g} ms, and relative event_timestamps run from {r['nwb_original_array']['event_timestamps'][0]:g} to {r['nwb_original_array']['event_timestamps'][-1]:g} seconds. This is a −3 to +3 second source tensor with 60 bins, rather than a −300 to +300 ms six-bin tensor. Its event_timestamps are relative coordinates, not a per-trial absolute feedback ledger.

The corrected HDF5 instead stores variable-length navigation-aligned 100 ms windows at 10 ms steps through feedback +3 s, along with absolute corrected navigation and feedback events. Its grid phase is navigation-relative. Feedback extraction recounts source spikes at exact feedback-relative physical boundaries. It does not take the central six original NWB bins or blindly relabel navigation-bin indices. The corresponding source NWB is used here for unit spike times and behavioral IDs/labels; its old feedback-aligned neural tensor is not the source of the final PCA/dPCA features.

## Actor + Reward response

The dense displayed PC1 mean has its largest Actor + Reward value at center {r['actor_reward_pc1_peak_center_ms']:g} ms, based on spikes in [{r['actor_reward_pc1_peak_support_ms'][0]:g},{r['actor_reward_pc1_peak_support_ms'][1]:g}) ms after corrected feedback. feedback_response_profile.csv contains all reconstructed condition PC1 means and source population-average firing rates at every displayed point. A PCA score is a weighted combination of standardized unit rates, so its peak need not coincide with a peak in the unweighted population firing rate. The +250 ms point uses [200,300) ms. All displayed mean scores, including this response, match raw-spike reconstruction under the unchanged basis and labels.

There is no event-anchor mismatch, shifted label, hidden 300 ms offset or center/start confusion in the traced calculations. Response shape alone is insufficient to diagnose clock alignment or establish its biological cause. The corrected feedback formula is declared as {r['feedback_formula']}. The provider's statement identifies fdbk_time with the Open Ephys spike clock. The source archives available here provide no independent acquisition-TTL verification of physical stimulus/display timing. Numerical alignment to the supplied corrected event is verified; that remaining semantic timing precision cannot be established solely from response shape or these relative source arrays.

## Scope and reproduction

No demonstrated extraction or labeling error was found. Original slide images, metadata and all released PCA/dPCA files were hash-checked before and after and remain unchanged. There is no demonstrated reason to shift or refit released PCA, dPCA, static TDR or temporal TDR. The latter two also use the corrected feedback anchor and physical response intervals, but this audit's numerical reconstruction targets the two requested figures.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/27_verify_feedback_timing.py
    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_feedback_timing.py tests/test_pca_presentation.py tests/test_dpca_presentation.py

The audit requires the corrected HDF5, source NWB ZIP, released January 20 features/models/labels, and final plotted numerical CSVs. The targeted test result is in feedback_timing_tests.txt.
"""
    (OUT/'feedback_timing_verification.md').write_text(text)


if __name__=='__main__':main()
