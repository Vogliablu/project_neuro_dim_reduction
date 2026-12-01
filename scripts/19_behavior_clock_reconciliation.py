"""Compare trial-keyed behavior, binned events and NWB metadata without corrections."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from zipfile import ZipFile
import sys
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from project_neuro.binned_session import file_identity, read_binned_metadata, match_behavior
from project_neuro.dataset_audit import archive_index, local_nwb


def epoch(reference, local=False):
    stamp = datetime.fromisoformat(reference)
    if stamp.utcoffset() is None:
        raise ValueError('Timezone required')
    return stamp.replace(tzinfo=ZoneInfo('America/New_York')).timestamp() if local else stamp.timestamp()


def match_csv(table, labels):
    if not table.trial_num.is_unique or not labels.trial_num.is_unique:
        raise ValueError('Duplicate trial numbers')
    table = table.set_index('trial_num').reindex(labels.trial_num)
    if table.trial_idx.isna().any() or len(table) != len(labels):
        raise ValueError('Missing behavioral trials')
    for name in ('player', 'reward', 'choice_a0', 'choice_a1', 'touched_polls'):
        if not np.allclose(table[name], labels[name], equal_nan=True, rtol=0, atol=1e-10):
            raise ValueError(f'Behavioral identifier mismatch: {name}')
    return table.reset_index()


def stats(values, time):
    valid = np.isfinite(values) & np.isfinite(time)
    values, time = values[valid], time[valid]
    if not len(values):
        return {}
    slope = np.polyfit(time-time[0], values, 1)[0] if len(values)>1 else np.nan
    residual = values - (np.median(values) + slope*(time-np.median(time)))
    return dict(n=len(values), minimum=np.min(values), p05=np.quantile(values,.05), median=np.median(values),
                p95=np.quantile(values,.95), maximum=np.max(values), slope_ms_per_hour=slope*3600000,
                residual_mad=np.median(abs(residual-np.median(residual))),
                residual_max_abs=np.max(abs(residual)), residual_over_100ms=int((abs(residual)>.1).sum()))


def main():
    out = ROOT/'results/full_dataset_event_validation'
    inventory = pd.read_csv(ROOT/'results/full_dataset_audit/session_inventory.csv')
    rows, diagnostics = [], []
    with ZipFile(ROOT/'data/drive/behavior_data.zip') as behavior_zip, ZipFile(ROOT/'data/drive/neural_preprocessed_data-001.zip') as nwb_zip:
        index = archive_index(nwb_zip)
        for item in inventory.itertuples(index=False):
            identity = file_identity(item.hdf5_path,binned=True)
            member = f'RC_SR_NV_SBY_MJ_2025/data/social_O_L/{identity.date}/results/moog_events/trial_info.csv'
            record = dict(session=item.session, csv_member=member)
            if behavior_zip.namelist().count(member) != 1:
                record['status']='missing_or_ambiguous_csv'; rows.append(record); continue
            try:
                table = pd.read_csv(behavior_zip.open(member))
                with local_nwb(nwb_zip,index[identity][0],cached_paths=list((ROOT/'data/behavior_test').glob('*.nwb'))+list((ROOT/'data/raw').glob('*.nwb'))) as (path,_), h5py.File(path,'r') as nwb, h5py.File(item.hdf5_path,'r') as handle:
                    meta=read_binned_metadata(handle,identity); matched=match_behavior(meta,nwb)
                    assert len(table)==len(matched.trials)
                    table=match_csv(table,matched.trials)
                    trials=meta.trials.iloc[matched.hdf5_rows]
                    record.update(status='matched', trials=len(table), hdf5_ids_match_nwb=True,
                                  trial_idx_equals_nwb_id=bool(np.array_equal(table.trial_idx,matched.trials.id)),
                                  reference=meta.reference_time, declared_epoch=epoch(meta.reference_time),
                                  new_york_epoch=epoch(meta.reference_time,True),
                                  nwb_start_csv_max_abs=float(np.max(np.abs(matched.trials.start_time-table.trial_start_time))),
                                  recording_start=item.recording_start_s,recording_end=item.recording_stop_s)
                    original=epoch(meta.reference_time)
                    for name,behavior,neural in [('navigation_onset',table.navigation_init_time,trials.navigation_start_time),
                                                 ('navigation_offset',table.trial_start_time+table.navigation_end_time,trials.navigation_stop_time),
                                                 ('feedback',table.trial_start_time+table.reward_time,trials.fdbk_time)]:
                        for mode in ('declared','new_york'):
                            difference=neural.to_numpy()-(behavior.to_numpy()-epoch(meta.reference_time,mode=='new_york'))
                            diagnostics.append(dict(session=item.session,event=name,reference_mode=mode,**stats(difference,behavior.to_numpy())))
                    for name,difference in [('frame_60hz',table.navigation_init_time-table.trial_start_time-table.navigation_init_idx/60),
                                            ('reward_minus_navigation_end',table.reward_time-table.navigation_end_time),
                                            ('trial_duration_minus_reward',table.trial_duration-table.reward_time)]:
                        diagnostics.append(dict(session=item.session,event=name,reference_mode='behavior_only',**stats(difference.to_numpy(),table.trial_start_time.to_numpy())))
            except (ValueError, AssertionError, KeyError, OSError) as exc:
                record['status']=f'failed: {exc}'
            rows.append(record)
            print(item.session,record['status'],flush=True)
    pd.DataFrame(rows).to_csv(out/'behavior_clock_matches.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'behavior_clock_diagnostics.csv',index=False)


if __name__ == '__main__':
    main()
