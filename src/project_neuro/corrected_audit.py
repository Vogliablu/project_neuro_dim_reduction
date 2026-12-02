"""Audit corrected inputs and export fixed-support counts, preserving the original chronology."""
from pathlib import Path
from zipfile import ZipFile
import hashlib

import h5py
import numpy as np
import pandas as pd

from .binned_session import AGENT, file_identity, open_binned_session, require
from .dataset_audit import (ACTIVITY_FAILURES, archive_index, inspect_activity, local_nwb,
                            metadata_inventory, pairing_status, spike_trains)
from .event_windows import raw_window_counts
from .population_data import (EDGES, match_source_behavior, physical_window_ledger, selected_support_qc,
                              verify_nonoverlapping_counts, verify_stored_samples)
from .tdr_behavior import verify_behavior_definitions


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/full_dataset_corrected'


def audit_one(path):
    identity = file_identity(path, binned=True)
    dest = OUT / 'validation' / identity.stem
    dest.mkdir(exist_ok=True, parents=True)
    member = f'RC_SR_NV_SBY_MJ_2025/data/social_O_L/{identity.date}/results/moog_events/trial_info.csv'
    with ZipFile(ROOT/'data/drive/behavior_data.zip') as csv_zip, ZipFile(ROOT/'data/drive/neural_preprocessed_data-001.zip') as archive:
        candidates = archive_index(archive)[identity]
        require(pairing_status(candidates) == 'unique' and csv_zip.namelist().count(member) == 1,
                'Missing or ambiguous source member')
        info = candidates[0]
        with csv_zip.open(member) as stream:
            source = pd.read_csv(stream)
        with local_nwb(archive, info) as (nwb, _), open_binned_session(path, nwb, provider_synchronized=True) as session:
            meta, match = session.metadata, session._match
            with h5py.File(nwb) as handle:
                trains = spike_trains(handle, match)
            source = match_source_behavior(source, match.trials)
            require(np.isin(source.reward, [0, 1]).all() and np.isin(source[['choice_a0','choice_a1']], [-1,1]).all()
                    and (source.touched_polls >= 0).all() and (source.touched_polls % 1 == 0).all(),
                    'Invalid outcome, choice or touched-token value')
            # TDR requires additional sequence semantics beyond current-trial PCA/dPCA labels.
            tdr_reason = ''
            try:
                behavior, _ = verify_behavior_definitions(match.trials, source, AGENT[identity.subject], identity.subject)
            except (ValueError, AssertionError) as exc:
                tdr_reason = str(exc)
                behavior = pd.DataFrame({'player': (source.player == AGENT[identity.subject]).astype(int),
                                         'reward': source.reward, 'nwb_trial_id': source.trial_idx})
            ordered = meta.trials.iloc[match.hdf5_rows].reset_index(drop=True)
            behavior['navigation_s'] = ordered.navigation_start_time
            behavior['feedback_s'] = ordered.fdbk_time
            behavior['trial_num'] = source.trial_num
            behavior['hdf5_row'] = match.hdf5_rows
            behavior['ttl_residual_s'] = ordered.nav_off_ttl_residual
            next_start = match.trials.start_time.shift(-1)
            # Only comparable local NWB intervals can certify an actual pre-next-trial forecast.
            behavior['forecast_eligible'] = (match.checks['nwb_event_bounds_match']
                                              & (ordered.fdbk_time + .6 < next_start)
                                              & (ordered.fdbk_time + .6 <= match.trials.stop_time))
            behavior.to_csv(dest/'behavior.csv.gz', index=False)
            drift = {}
            for event, neural, clock in [('navigation', ordered.navigation_start_time, source.navigation_init_time),
                                         ('feedback', ordered.fdbk_time, source.trial_start_time + source.reward_time)]:
                elapsed = clock - clock.iloc[0]
                diff = (neural - neural.iloc[0]) - elapsed
                drift[event+'_relative_drift_ms_per_hour'] = np.polyfit(elapsed, diff, 1)[0] * 3.6e6
                drift[event+'_elapsed_difference_max_abs_s'] = abs(diff).max()
            summary = inspect_activity(session._handle, meta)  # Stored rates vs counts only.
            require(not any(summary.get(k, 0) for k in ACTIVITY_FAILURES), f'Invalid stored activity: {summary}')
            ledger = physical_window_ledger(meta, match)
            require(np.isclose(meta.width, .1) and np.isclose(meta.step, .01)
                    and session._handle.attrs['post_fdbk_duration_s'] == 3., 'Unexpected physical window geometry')
            checks = verify_stored_samples(session, trains, np.arange(len(behavior)))
            checks.to_csv(dest/'targeted_spikes.csv', index=False)
            units = meta.units
            units.to_csv(dest/'units.csv', index=False)
            features = {}
            for event, edges in EDGES.items():
                tab = ledger[ledger.event == event]
                rows = tab.loc[tab.physical_eligible, 'original_row'].to_numpy()
                anchors = tab.loc[tab.physical_eligible, 'anchor_s'].to_numpy()
                exact = raw_window_counts(trains, anchors, edges)
                direct = verify_nonoverlapping_counts(trains, anchors, exact, edges)
                all_valid = summary['valid_bins_all_units'] == meta.offsets[-1]
                valid = np.ones((len(rows), len(units)), bool)
                if not all_valid:
                    for i, row in enumerate(rows):
                        valid[i], _ = selected_support_qc(session._handle, meta, match.hdf5_rows[row],
                                                          anchors[i], anchors[i] + edges[-1])
                features[event+'_rows'] = rows
                features[event+'_counts'] = exact
                features[event+'_valid'] = valid
                if event == 'feedback':
                    features['tdr_counts'] = direct
            np.savez_compressed(dest/'features.npz', **features)
            ledger.to_csv(dest/'window_ledger.csv.gz', index=False)
            result = dict(session=identity.stem, subject=identity.subject, date=identity.date,
                          binned_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), nwb_member=info.filename,
                          nwb_crc32=f'{info.CRC:08x}', csv_member=member, csv_crc32=f'{csv_zip.getinfo(member).CRC:08x}',
                          csv_labels_verified=True, tdr_behavior_issue=tdr_reason,
                          targeted_cells=checks.compared_cells.sum(), targeted_mismatch=checks.mismatch_cells.sum(),
                          **match.checks, **metadata_inventory(meta, session._handle), **summary, **drift)
            pd.DataFrame([result]).to_csv(dest/'audit.csv', index=False)
    return identity.stem


def audit_all(workers):
    from concurrent.futures import ProcessPoolExecutor
    paths = sorted((ROOT/'data/binned_47_corrected').rglob('*.h5'))
    ids = [file_identity(p, binned=True) for p in paths]
    require(len(set(ids)) == len(paths) == 47 and sum(i.subject == 'Lalo' for i in ids) == 19,
            'Expected 19 unique Lalo and 28 unique Offenbach files')
    with ProcessPoolExecutor(workers) as pool:
        for key in pool.map(audit_one, paths):
            print('audited', key, flush=True)
    tables = [pd.read_csv(OUT/'validation'/i.stem/'audit.csv') for i in ids]
    pd.concat(tables, ignore_index=True).to_csv(OUT/'validation/session_audit.csv', index=False)
