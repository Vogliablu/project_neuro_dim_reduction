"""Run event-clock diagnostics and a two-session extraction pilot."""

from pathlib import Path
from zipfile import ZipFile
import sys

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_neuro.binned_session import CLOCK_ATOL_S, file_identity, match_behavior, read_binned_metadata
from project_neuro.dataset_audit import archive_index, local_nwb, spike_trains
from project_neuro.event_windows import bound_summary, check_split, raw_window_counts, reference_seconds
from project_neuro.tdr_behavior import blocked_partitions, future_switch_targets

OUT = ROOT / "results/full_dataset_event_validation"
PILOTS = {"sub-Lalo_ses-20230120", "sub-Offenbach_ses-20230120"}


def clocks(meta, behavior, inventory):
    trials = meta.trials.iloc[behavior.hdf5_rows]
    labels = behavior.trials
    start, stop = labels.start_time.to_numpy(), labels.stop_time.to_numpy()
    stages = [("as_stored", start, stop)]
    if not behavior.checks["nwb_event_bounds_match"]:
        stages.append(("declared_epoch_diagnostic", reference_seconds(start, meta.reference_time),
                       reference_seconds(stop, meta.reference_time)))
    records = []
    for stage, lower, upper in stages:
        bounds = [("trial_start", lower, True), ("trial_stop", upper, False),
                  ("next_trial_start", np.r_[lower[1:], np.nan], False)]
        if stage == "as_stored":
            bounds.extend([("recording_start", np.full(len(start), inventory.recording_start_s), True),
                           ("recording_end", np.full(len(start), inventory.recording_stop_s), False)])
        for event in ("navigation_start_time", "navigation_stop_time", "fdbk_time"):
            for name, bound, is_lower in bounds:
                records.append(dict(session=inventory.session, stage=stage, event=event, bound=name,
                                    **bound_summary(trials[event].to_numpy(), bound, lower=is_lower)))
    return records


def evidence(meta, matched, inventory, nwb):
    date, subject = meta.identity.date, meta.identity.subject
    key = f"{subject}_{date}"
    trials = meta.trials.iloc[matched.hdf5_rows].reset_index(drop=True)
    result = dict(session=inventory.session, required_stimulus_file=meta.identity.stem + "_stimuli.nwb",
                  stimulus_path=inventory.source_stimuli_nwb, recording_path=inventory.source_ecephys_nwb,
                  nwb_stimulus_series="|".join(nwb.get("stimulus/presentation", {})),
                  nwb_acquisitions="|".join(nwb.get("acquisition", {})),
                  ttl_max_abs_s=inventory.nav_off_ttl_residual_max_abs_s,
                  ttl_over_step_trials=inventory.nav_off_ttl_residual_over_one_step_trials)
    raw = ROOT / "data/raw" / (meta.identity.stem + "_ecephys.nwb")
    if raw.is_file():
        with h5py.File(raw) as source:
            assert source["general/session_id"].asstr()[()] == date
            assert source["general/subject/subject_id"].asstr()[()] == subject
            assert source["timestamps_reference_time"].asstr()[()] == meta.reference_time
            series = source["acquisition/ElectricalSeriesVP"]
            first = series["starting_time"][()]
            last = first + len(series["data"]) / series["starting_time"].attrs["rate"]
            result.update(independent_recording_start_s=first, independent_recording_end_s=last,
                          recording_bounds_agree=np.allclose([first,last], meta.recording_bounds, rtol=0, atol=CLOCK_ATOL_S))
    logs = list((ROOT / "data/reference").glob(f"*/data/social_O_L/{date}/results/moog_events/trial_info.csv"))
    if len(logs) == 1:
        log = pd.read_csv(logs[0]).set_index("trial_num")
        assert log.index.is_unique
        log = log.loc[trials.trial_num]
        assert np.array_equal(log.player, trials.actor_agent) and np.array_equal(log.reward, matched.trials.reward)
        result["behavior_log"] = str(logs[0].relative_to(ROOT))
        for event, source in [("navigation_start_time", log.navigation_init_time),
                              ("navigation_stop_time", log.trial_start_time + log.navigation_end_time),
                              ("fdbk_time", log.trial_start_time + log.reward_time)]:
            difference = trials[event].to_numpy() - source.to_numpy()
            for name, value in zip(("min","median","max"), np.quantile(difference,[0,.5,1])):
                result[f"{event}_minus_task_clock_{name}_s"] = value
        result["behavior_trial_start_max_diff_s"] = np.max(np.abs(log.trial_start_time.to_numpy()-matched.trials.start_time))
    pilot = ROOT / "results/alignment_qc_replication" / key / "audit/event_validation.csv"
    if not pilot.exists():
        pilot = ROOT / "results/multisession_validation" / key / "audit/event_validation.csv"
    if pilot.exists():
        bounds = pd.read_csv(pilot).query("epoch == 'fdbk'")
        actual = trials.fdbk_time.to_numpy()[bounds.trial_row.to_numpy(int)]
        result.update(pilot_bounds_source=str(pilot.relative_to(ROOT)), pilot_bounds_trials=len(bounds),
                      feedback_inside_pilot_bounds=int(((actual >= bounds.event_low_seconds) &
                                                        (actual <= bounds.event_high_seconds)).sum()),
                      feedback_minus_pilot_midpoint_median_s=np.median(actual-(bounds.event_low_seconds+bounds.event_high_seconds)/2))
    return result


def window_inventory(meta, matched, inventory, nwb):
    labels = matched.trials
    trials = meta.trials.iloc[matched.hdf5_rows]
    nav, feedback = trials.navigation_start_time.to_numpy(), trials.fdbk_time.to_numpy()
    lower = labels.start_time.to_numpy()
    upper = np.fmin(labels.stop_time.to_numpy(), np.r_[lower[1:], np.nan])
    actor = labels.recorded_animal_is_actor.to_numpy()
    reward = labels.reward.to_numpy()
    if not np.isin(reward, [0,1]).all():
        raise ValueError("Missing or unknown reward label")
    records, split_records, pilot_summary = [], [], []
    pilot = inventory.session in PILOTS
    trains = spike_trains(nwb, matched) if pilot else None
    recorded_choice = labels["choice_a1" if meta.identity.subject == "Lalo" else "choice_a0"]
    actor_choice = np.where(labels.player == 1, labels.choice_a1, labels.choice_a0)
    assert inventory.complete_valid_trials in (0, len(labels))
    if inventory.complete_valid_trials == 0 and inventory.unknown_coverage_bins != inventory.total_bins:
        raise ValueError("Partial coverage requires a per-window mask audit")
    for policy in ("pca_navigation", "pca_feedback", "dpca_feedback", "tdr_feedback"):
        starts = nav if policy == "pca_navigation" else feedback
        duration = .5 if policy == "pca_navigation" else .6
        ends = starts + duration
        support = (starts >= nav) & (ends <= trials.analysis_stop_time.to_numpy())
        if policy == "pca_navigation":
            support &= ends <= np.minimum(trials.navigation_stop_time.to_numpy(), feedback)
        recorded = (starts >= inventory.recording_start_s) & (ends <= inventory.recording_stop_s)
        in_trial = (starts >= lower) & (ends <= upper)
        mask = support & recorded & in_trial
        edges = np.array([0., duration]) if policy == "tdr_feedback" else np.arange(round(duration*10)+1)/10
        pilot_counts = raw_window_counts(trains, starts[mask], edges) if pilot else None
        for population, columns in (("good", np.flatnonzero(meta.units.quality == "good")),
                                    ("good+mua", np.arange(len(meta.units)))):
            eligible = mask & bool(len(columns))
            cells = {f"{role}_{outcome}":int((eligible & (actor == is_actor) & (reward == value)).sum())
                     for role,is_actor in (("actor", True),("observer",False))
                     for outcome,value in (("reward",1),("no_reward",0))}
            records.append(dict(session=inventory.session, subject=meta.identity.subject, policy=policy,
                                population=population, n_trials=len(labels), candidate_units=len(columns),
                                duration_supported_trials=int(support.sum()), recording_supported_trials=int(recorded.sum()),
                                raw_trial_bounds_supported_trials=int(in_trial.sum()), missing_upper_bound=int(np.isnan(upper).sum()),
                                candidate_trials=int(eligible.sum()), candidate_units_with_support=len(columns) if eligible.any() else 0,
                                coverage_fraction=recorded.mean(), jointly_eligible_fraction=eligible.mean(),
                                balanced_trial_capacity=4*min(cells.values()), released_trials=0,
                                audit_status=inventory.validation_status, timing_status="pending source verification", **cells))
            if pilot:
                counts = pilot_counts[:,:,columns]
                condition_data = {}
                if policy == "dpca_feedback":
                    selected_counts = [counts[(actor[mask] == role) & (reward[mask] == outcome)]
                                       for role in (False,True) for outcome in (0,1)]
                    if any(len(cell) == 0 for cell in selected_counts):
                        raise ValueError("Empty condition in pilot dPCA extraction")
                    condition_data["equal_weight_cell_mean_hz"] = np.stack(
                        [cell.mean(axis=0)*10 for cell in selected_counts]).reshape(2,2,len(edges)-1,len(columns))
                stem = f"{inventory.session}_{policy}_{population.replace('+','_')}"
                np.savez_compressed(OUT / (stem+".npz"), counts=counts, edges_s=edges, anchor_s=starts[mask],
                                    trial_id=labels.id.to_numpy()[mask], trial_num=labels.trial_num.to_numpy()[mask],
                                    actor=actor[mask], reward=reward[mask], unit_id=meta.units.unit_id.to_numpy()[columns],
                                    quality=meta.units.quality.to_numpy(dtype=str)[columns], **condition_data)
                pilot_summary.append(dict(session=inventory.session, policy=policy,population=population,
                                          trials=len(counts),bins=counts.shape[1],units=counts.shape[2],
                                          total_spikes=int(counts.sum()), file=stem+".npz"))
        ids = np.flatnonzero(mask)
        if len(ids) >= 10:
            for fold, train, test, train_allowed, test_allowed in blocked_partitions(ids,len(labels)):
                check_split(ids[train], ids[test], starts, ends)
                check_split(ids[train], ids[test], nav, feedback + .6)
                endpoints_checked = 0
                for positions, allowed in ((ids[train], train_allowed),(ids[test],test_allowed)):
                    targets = future_switch_targets(recorded_choice,actor_choice,allowed)
                    for row in positions:
                        endpoint = targets.switch_endpoint.iloc[row]
                        if endpoint >= 0:
                            if not allowed[row:endpoint+1].all():
                                raise ValueError("Cross-fold behavioral dependency")
                            endpoints_checked += 1
                split_records.append(dict(session=inventory.session, policy=policy, fold=fold,
                                          train_trials=len(train),test_trials=len(test),checked_endpoints=endpoints_checked))
    return records, split_records, pilot_summary


def main():
    inventory = pd.read_csv(ROOT / "results/full_dataset_audit/session_inventory.csv")
    OUT.mkdir(parents=True,exist_ok=True)
    tables = {name:[] for name in ("clock_differences","source_evidence","session_window_eligibility","fold_checks","pilot_extraction")}
    cached = list((ROOT/"data/behavior_test").glob("*.nwb")) + list((ROOT/"data/raw").glob("*.nwb"))
    with ZipFile(ROOT/"data/drive/neural_preprocessed_data-001.zip") as archive:
        index = archive_index(archive)
        for row in inventory.itertuples(index=False):
            identity = file_identity(row.hdf5_path,binned=True)
            member, = index[identity]
            assert member.filename == row.nwb_archive_member and f"{member.CRC:08x}" == row.nwb_archive_crc32
            with local_nwb(archive,member,cached_paths=cached) as (path,_), h5py.File(path,"r") as nwb, h5py.File(row.hdf5_path,"r") as handle:
                meta = read_binned_metadata(handle,identity)
                matched = match_behavior(meta,nwb)
                tables["clock_differences"].extend(clocks(meta,matched,row))
                tables["source_evidence"].append(evidence(meta,matched,row,nwb))
                windows, folds, pilot = window_inventory(meta,matched,row,nwb)
                tables["session_window_eligibility"].extend(windows)
                tables["fold_checks"].extend(folds)
                tables["pilot_extraction"].extend(pilot)
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(OUT / (name+".csv"),index=False)


if __name__ == "__main__":
    main()
