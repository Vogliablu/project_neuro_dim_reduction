"""Read authoritative inputs, repeat identity checks and retain physical supports."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd

from .binned_session import CLOCK_ATOL_S, file_identity, open_binned_session, require
from .corrected_audit import ROOT, OUT as RELEASE
from .dataset_audit import archive_index, local_nwb, pairing_status, spike_trains
from .temporal_tdr import START, STOP, sliding_counts

OUT=ROOT/'results/tdr_time_resolved'
PILOTS=('sub-Lalo_ses-20230120','sub-Offenbach_ses-20230120',
        'sub-Lalo_ses-20230209','sub-Offenbach_ses-20230215')


def supports(meta, ordered):
    feedback=ordered.fdbk_time.to_numpy()
    next_nav=ordered.navigation_start_time.shift(-1).to_numpy()
    valid=[]
    for lo,hi in zip(START,STOP):
        left,right=feedback+lo,feedback+hi
        valid.append((meta.expected_coverage(left,right)==1)
                     & (right<=ordered.analysis_stop_time.to_numpy()+CLOCK_ATOL_S)
                     & (right<=next_nav+CLOCK_ATOL_S))
    return np.stack(valid,axis=1)


def extract(key):
    dest=OUT/'sessions'/key
    dest.mkdir(parents=True,exist_ok=True)
    prior=RELEASE/'validation'/key
    audit=pd.read_csv(prior/'audit.csv',dtype={'csv_crc32':str,'nwb_crc32':str}).iloc[0]
    behavior=pd.read_csv(prior/'behavior.csv.gz')
    path,=(ROOT/'data/binned_47_corrected').rglob(key+'_binned.h5')
    identity=file_identity(path,binned=True)
    require(sha256(path.read_bytes()).hexdigest()==audit.binned_sha256,'Corrected input fingerprint changed')
    with ZipFile(ROOT/'data/drive/neural_preprocessed_data-001.zip') as archive:
        members=archive_index(archive)[identity]
        require(pairing_status(members)=='unique' and f'{members[0].CRC:08x}'==audit.nwb_crc32,
                'Released NWB source changed')
        with local_nwb(archive,members[0]) as (nwb,_), open_binned_session(path,nwb,provider_synchronized=True) as s, h5py.File(nwb) as h:
            meta,matched=s.metadata,s._match
            ordered=meta.trials.iloc[matched.hdf5_rows].reset_index(drop=True)
            np.testing.assert_array_equal(behavior.nwb_trial_id,matched.trials.id)
            np.testing.assert_array_equal(behavior.trial_num,matched.trials.trial_num)
            np.testing.assert_array_equal(behavior.hdf5_row,matched.hdf5_rows)
            for a,b in [('reward','reward'),('source_player','player'),('captured_tokens','touched_polls')]:
                np.testing.assert_array_equal(behavior[a],matched.trials[b])
            units=meta.units
            np.testing.assert_array_equal(units.unit_id,pd.read_csv(prior/'units.csv').unit_id)
            known=meta.recording_bounds is not None
            if known:
                require(audit.valid_bins_all_units==meta.offsets[-1],'Stored unit coverage needs re-audit')
            valid=supports(meta,ordered)
            rows=np.flatnonzero(valid[:,0])
            anchors=ordered.fdbk_time.to_numpy()[rows]
            trains=spike_trains(h,matched)
            counts=sliding_counts(trains,anchors)
            with np.load(prior/'features.npz') as z:
                np.testing.assert_array_equal(rows,z['feedback_rows'])
                np.testing.assert_array_equal(counts[:,0],z['tdr_counts'])
            common=valid.all(1)
            next_start=matched.trials.start_time.shift(-1).to_numpy()
            clean=(ordered.fdbk_time+3 <= next_start).to_numpy() if matched.checks['nwb_event_bounds_match'] else np.zeros(len(common),bool)
            pd.DataFrame(dict(original_row=np.arange(len(common)),trial_id=matched.trials.id,
                              trial_num=matched.trials.trial_num,feedback_s=ordered.fdbk_time,
                              common=common,before_verified_next_trial=clean,
                              **{f'support_{j}':v for j,v in enumerate(valid.T)})).to_csv(dest/'trials.csv.gz',index=False)
            units.to_csv(dest/'units.csv',index=False)
            np.savez_compressed(dest/'responses.npz',rows=rows,unit_ids=units.unit_id,counts=counts,
                                common=common[rows],support=valid,clean=clean[rows],known=known)
            # Inventory the original choice array independently of post-feedback eligibility.
            if 'processing/ecephys/choice' not in h:
                pd.DataFrame([dict(session=key,recording_known=known,columns=0,bins=0,
                                   reason='No NWB choice array')]).to_csv(dest/'choice_schema.csv',index=False)
                return key
            g=h['processing/ecephys/choice']
            data=g['data'][:]
            fraction=np.isfinite(data).mean(axis=(0,1))
            pd.DataFrame(dict(column=np.arange(len(fraction)),finite_fraction=fraction,
                              complete_prechoice_trials=np.isfinite(data[:,18:30]).all(1).sum(0))).to_csv(dest/'choice_columns.csv',index=False)
            pd.DataFrame(dict(trial_id=matched.trials.id,complete_prechoice_columns=np.isfinite(data[:,18:30]).all(1).sum(1))).to_csv(dest/'choice_rows.csv.gz',index=False)
            coord=g['event_timestamps'][:]
            pd.DataFrame([dict(session=key,trials=data.shape[0],bins=data.shape[1],columns=data.shape[2],
                               width_ms=g.attrs['bin_width_in_milliseconds'],first_ms=g.attrs['milliseconds_from_event_to_first_bin'],
                               relative_grid=np.allclose(coord,np.arange(-30,30)/10),
                               units_region='units_region' in g,recording_known=known,
                               start_s=coord[0],last_left_s=coord[-1],complete_all_columns=np.isfinite(data[:,18:30]).all((1,2)).sum())]).to_csv(dest/'choice_schema.csv',index=False)
    return key
