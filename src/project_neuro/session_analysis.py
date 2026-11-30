"""Independent session audits and session-parameterized existing PCA/dPCA fits.

No cross-session neuronal concatenation. A PreparedSession exists only after
subject, original behavior, count identity and simultaneous timing all pass.
Legacy notebook runners retain their frozen Lalo design by default.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .nwb_qc import (load_session, validate_candidate_shape, missingness,
                     retention_table, select_complete)
from .spike_validation import (identify_columns, verify_simultaneous, verify_behavior,
                               verify_reference_files, audit_other_columns, feasible_starts)
from .pca_conditions import verify_condition_labels
from .tdr_behavior import verify_behavior_definitions
from .dpca_workflow import select_time_bins
from .pca import PopulationPCA, counts_to_hz, participation_ratio


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@dataclass(frozen=True)
class SessionSpec:
    subject: str
    date: str
    nwb_path: Path
    behavior_path: Path

    @property
    def key(self):
        return f"{self.subject}_{self.date}"

    @property
    def agent(self):
        if self.subject not in ("Lalo", "Offenbach"):
            raise ValueError("Unverified subject")
        return {"Lalo": 1, "Offenbach": 0}[self.subject]


@dataclass
class PreparedSession:
    spec: SessionSpec
    arrays: dict
    behavior: pd.DataFrame
    rows: np.ndarray
    populations: dict
    mapping: np.ndarray
    events: pd.DataFrame
    schema: dict
    output_dir: Path

    def rates(self, population, epoch, window=None):
        indices = np.arange(self.arrays[epoch].shape[1])
        if window is not None:
            indices, _ = select_time_bins(self.schema["arrays"][epoch], *window)
        return counts_to_hz(self.arrays[epoch][self.rows][:, indices][:, :, self.populations[population]],
                            self.schema["arrays"][epoch]["bin_width_seconds"])

    def window_counts(self, population):
        return self.rates(population, "fdbk", (0, .6)).sum(1) * .1

    @property
    def labels(self):
        # Canonical analysis player=1 means recorded subject actor, irrespective
        # of the source player's agent index, which remains separately saved.
        return self.behavior.iloc[self.rows][["player", "reward"]].to_numpy(int)


def session_specs(root):
    root = Path(root)
    specs = []
    for subject, date in [("Lalo", "20230223"), ("Lalo", "20230228"),
                          ("Offenbach", "20230109"), ("Offenbach", "20221220")]:
        reference = "chen_2026" if date == "20230223" else "multisession"
        specs.append(SessionSpec(subject, date, root / f"data/raw/sub-{subject}_ses-{date}.nwb",
                                  root / f"data/reference/{reference}/data/social_O_L/{date}/results/moog_events/trial_info.csv"))
    return specs


def diagnose_failed_alignment(arrays, spikes, mapping, rows, columns, dt, first, out):
    """Inventory exact conflicts without dropping a row or loosening tolerance."""
    passes, failures, bounds = [], [], []
    for epoch, activity in arrays.items():
        for row in rows:
            try:
                verified = verify_simultaneous({epoch: activity}, spikes, mapping, [row], columns, dt, first)
                passes.extend(verified.to_dict("records"))
            except ValueError as exc:
                local = []
                infeasible, ambiguous = 0, 0
                for column in columns:
                    candidates = feasible_starts(spikes[mapping[column]], activity[row, :, column], dt)
                    infeasible += not len(candidates)
                    ambiguous += len(candidates) > 1
                    if not candidates:
                        bounds.append({"epoch": epoch, "trial_row": int(row), "array_column": int(column),
                                       "start_low_exclusive": np.nan, "start_high_inclusive": np.nan,
                                       "n_candidates": 0})
                    for lo, hi in candidates:
                        item = {"epoch": epoch, "trial_row": int(row), "array_column": int(column),
                                "start_low_exclusive": lo, "start_high_inclusive": hi,
                                "n_candidates": len(candidates)}
                        bounds.append(item)
                        if len(candidates) == 1:
                            local.append(item)
                lower = max([b["start_low_exclusive"] for b in local], default=np.nan)
                upper = min([b["start_high_inclusive"] for b in local], default=np.nan)
                complete = len(local) == len(columns)
                failures.append({"epoch": epoch, "trial_row": int(row), "reason": str(exc),
                                 "n_unique_column_intervals": len(local), "n_columns": len(columns),
                                 "n_individually_infeasible_columns": infeasible,
                                 "n_ambiguous_columns": ambiguous, "interval_diagnostic_complete": complete,
                                 "intersection_lower": lower, "intersection_upper": upper,
                                 "contradiction_gap_seconds": lower - upper if complete else np.nan})
    pd.DataFrame(passes).to_csv(out / "partially_verified_events.csv", index=False)
    pd.DataFrame(failures).to_csv(out / "alignment_failures.csv", index=False)
    pd.DataFrame(bounds).to_csv(out / "alignment_conflict_bounds.csv", index=False)
    return failures


def prepare_session(root, spec, output_dir, *, neural_exclusions=None):
    """Validate a new simultaneous population; never repair failed alignment."""
    root, out = Path(root), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stage = "source_provenance"
    dump(out / "audit_status.json", {"status": "validating", "session": spec.key})
    try:
        reference = root / "data/reference/chen_2026"
        verify_reference_files(reference)
        extra = verify_reference_files(root / "data/reference/multisession")
        all_pinned = [reference / f["path"] for f in json.loads((reference / "manifest.json").read_text())["files"]]
        all_pinned += [root / "data/reference/multisession" / f["path"] for f in extra["files"]]
        if spec.behavior_path.resolve() not in [p.resolve() for p in all_pinned]:
            raise ValueError("Behavioral source must be checksum-pinned")
        names = pd.read_csv(reference / "data/subject_names.csv")
        name_row = names[names.date.astype(str) == spec.date]
        abbreviation = "L" if spec.subject == "Lalo" else "O"
        if len(name_row) != 1 or abbreviation not in name_row[["subject1", "subject2"]].to_numpy():
            raise ValueError("Subject absent from pinned per-date probe-subject table")
        arrays, trials, units, spikes, schema = load_session(spec.nwb_path)
        dump(out / "nwb_schema.json", schema)
        if (schema["subject"], schema["session_id"]) != (spec.subject, spec.date):
            raise ValueError("NWB/session specification identity mismatch")
        digest = hashlib.sha256(spec.nwb_path.read_bytes()).hexdigest()
        if spec.date != "20230223":
            source_asset = [a for a in extra["assets"] if Path(a["path"]).name == spec.nwb_path.name]
            if len(source_asset) != 1 or source_asset[0]["sha256"] != digest:
                raise ValueError("NWB does not match downloaded DANDI digest")
        else:
            old_digest = json.loads((root / "results/pca/Lalo_20230223/provenance.json").read_text())["input_sha256"]
            if digest != old_digest:
                raise ValueError("Reference NWB differs from validated single-session input")
        stage = "schema_and_missingness"
        dt = schema["arrays"]["fdbk"]["bin_width_seconds"]
        first = schema["arrays"]["fdbk"]["first_bin_seconds"]
        if not np.isclose(dt, .1) or not np.isclose(first, -3):
            raise ValueError("Expected verified 100-ms/−3s export; re-audit different binning")
        left = schema["arrays"]["fdbk"]["event_timestamps"]
        validate_candidate_shape(arrays, len(trials), left)
        for epoch, metadata in schema["arrays"].items():
            select_time_bins(metadata, 0, .6)
            if metadata["bin_width_seconds"] != dt or not np.array_equal(metadata["event_timestamps"], left):
                raise ValueError("Epoch coordinates differ")
        summary, cq, tq, bq = missingness(arrays)
        dump(out / "missingness_summary.json", summary)
        for name, frame in [("column_qc", cq), ("trial_qc", tq), ("time_bin_qc", bq),
                            ("inclusion_criteria", retention_table(arrays))]:
            frame.to_csv(out / f"{name}.csv", index=False)
        rows, primary = select_complete(arrays, .90)
        candidate_rows = rows.copy()
        excluded = np.asarray([] if neural_exclusions is None else neural_exclusions)
        if excluded.ndim != 1 or excluded.dtype.kind == "b" or not np.array_equal(excluded, excluded.astype(int)):
            raise ValueError("Exclusions must be original integer trial rows")
        excluded = excluded.astype(int)
        if len(np.unique(excluded)) != len(excluded) or not np.isin(excluded, candidate_rows).all():
            raise ValueError("Exclusions must be unique candidate trial identities")
        if len(excluded) > .01 * len(candidate_rows):
            raise ValueError("More than 1% failed candidate rows: trial-QC recovery blocked")
        rows = np.setdiff1d(candidate_rows, excluded)
        _, sensitivity = select_complete(arrays, .98)
        if len(primary) < 3 or not len(rows):
            raise ValueError("90% coverage rule does not yield a population of >=3 columns")
        roles = verify_condition_labels(trials, reference, spec.subject, spec.date)
        dump(out / "label_verification.json", roles)
        source_behavior = pd.read_csv(spec.behavior_path)
        behavior, definitions = verify_behavior_definitions(trials, source_behavior, spec.agent, spec.subject)
        behavior["session"] = spec.key
        behavior["order"] = behavior.array_trial_row / 1000
        behavior["order_squared"] = behavior.order ** 2
        if len(excluded):
            behavior["neural_qc_excluded"] = behavior.array_trial_row.isin(excluded)
        dump(out / "behavior_definitions.json", definitions)
        behavior.to_csv(out / "full_behavioral_targets.csv", index=False)
        behavior.iloc[rows].to_csv(out / "retained_trials.csv", index=False)
        behavior.iloc[rows].groupby(["player", "source_player", "reward"]).size().rename("n_trials").to_csv(out / "condition_counts.csv")
        populations = {"coverage90": primary}
        pop_status = [{"population": "coverage90", "n_columns": len(primary), "n_trials": len(rows), "status": "candidate"}]
        if len(sensitivity) >= 3:
            if not np.isin(sensitivity, primary).all():
                raise ValueError("Sensitivity columns not nested in primary")
            populations["coverage98_matched"] = sensitivity
            pop_status.append({"population": "coverage98_matched", "n_columns": len(sensitivity), "n_trials": len(rows), "status": "candidate"})
        else:
            pop_status.append({"population": "coverage98_matched", "n_columns": len(sensitivity), "n_trials": len(rows), "status": "excluded: fewer than three 98%-coverage columns"})
        pd.DataFrame(pop_status).to_csv(out / "population_status.csv", index=False)
        stage = "spike_mapping"
        print(f"{spec.key}: identifying {len(primary)} columns independently...", flush=True)
        mapping, fingerprints = identify_columns(arrays, spikes, dt, columns=primary)
        fingerprints.insert(0, "session", spec.key)
        fingerprints.to_csv(out / "spike_fingerprints.csv", index=False)
        identities = [{"session": spec.key, "population": name, "feature_index": j, "array_column": int(c),
                       "nwb_spike_row": int(mapping[c]), "nwb_unit_id": int(units.id.iloc[mapping[c]])}
                      for name, columns in populations.items() for j, c in enumerate(columns)]
        pd.DataFrame(identities).to_csv(out / "population_identities.csv", index=False)
        if len(excluded):
            stage = "excluded_trial_verification"
            reasons = {}
            for row in excluded:
                try:
                    verify_simultaneous(arrays, spikes, mapping, [row], primary, dt, first)
                except ValueError as exc:
                    reasons[int(row)] = str(exc)
                else:
                    raise ValueError(f"Cannot exclude passing neural trial {row}")
            exclusion_table = behavior.iloc[excluded].copy()
            exclusion_table["neural_qc_reason"] = exclusion_table.array_trial_row.map(reasons)
            exclusion_table.to_csv(out / "neural_exclusions.csv", index=False)
        stage = "simultaneous_event_alignment"
        try:
            events = verify_simultaneous(arrays, spikes, mapping, rows, primary, dt, first)
        except ValueError:
            diagnose_failed_alignment(arrays, spikes, mapping, rows, primary, dt, first, out)
            raise
        events.insert(0, "session", spec.key)
        events.to_csv(out / "event_validation.csv", index=False)
        if "coverage98_matched" in populations:
            audit = audit_other_columns(arrays, spikes, mapping, events, dt, sensitivity)
            audit.to_csv(out / "sensitivity_event_validation.csv", index=False)
            if not audit.all_available_columns_share_exact_start.all():
                raise ValueError("Sensitivity timing conflicts")
        stage = "behavior_clock_alignment"
        alignment, clocks = verify_behavior(trials, reference, events, first, behavior_path=spec.behavior_path,
                                            recorded_agent=spec.agent, subject=spec.subject)
        dump(out / "behavior_alignment.json", alignment)
        clocks.to_csv(out / "behavior_clock_residuals.csv", index=False)
        if spec.key == "Lalo_20230223":
            archived = np.load(root / "results/tdr/Lalo_20230223/tdr_models.npz")
            np.testing.assert_array_equal(rows, archived["pop13__original_trial_rows"])
            old_ids = pd.read_csv(root / "results/tdr/Lalo_20230223/population_identities.csv")
            np.testing.assert_array_equal(primary, old_ids[old_ids.population == 13].array_column)
            blocked = json.loads((root / "results/pca/Lalo_20230223/alignment_failure_95.json").read_text())
            if blocked["status"] != "blocked":
                raise ValueError("95% status changed")
            dump(out / "blocked_95_reference.json", blocked)
        prepared = PreparedSession(spec, arrays, behavior, rows, populations, mapping, events, schema, out)
        for pop in populations:
            if not np.isfinite(prepared.window_counts(pop)).all():
                raise ValueError("Missing activity: never impute")
        dump(out / "preprocessing.json", {"session": spec.key, "subject": spec.subject, "recorded_agent": spec.agent,
             "nwb_sha256": digest, "n_behavior_trials": len(trials), "n_complete_trials": len(rows), "n_raw_units": len(units),
             "n_event_checks": len(events), "source_behavior_sha256": hashlib.sha256(spec.behavior_path.read_bytes()).hexdigest(),
             "n_candidate_complete_trials": len(candidate_rows), "excluded_neural_trial_rows": excluded.tolist(),
             "missingness_rule": "90% column coverage in both epochs, joint complete trials over all bins; 98% subset uses identical rows",
             "axes_evidence": "Original source reaction times and reward times; unique exact trial/bin count fingerprints identify columns and shared absolute starts",
             "unit_quality_caveat": "Mapped sorted spike rows; isolated single-unit quality not independently certified",
             "coverage95": "not analyzed; original Lalo 20230223 block preserved"})
        dump(out / "audit_status.json", {"status": "complete", "session": spec.key, "n_trials": len(rows), "event_checks": len(events)})
        return prepared
    except Exception as exc:
        dump(out / "audit_status.json", {"status": "blocked", "session": spec.key, "stage": stage,
                                        "reason": f"{type(exc).__name__}: {exc}"})
        raise


def run_session_pca(prepared, output_dir):
    """Existing PCA method, common basis across both epochs, each session alone."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    spectra, archive, summaries = [], {}, []
    for pop in prepared.populations:
        rates = {e: prepared.rates(pop, e) for e in ("choice", "fdbk")}
        model = PopulationPCA.fit(np.concatenate([x.reshape(-1, x.shape[-1]) for x in rates.values()]))
        eigen = model.model.explained_variance_
        spectra.extend({"session": prepared.spec.key, "population": pop, "pc": j + 1,
                        "explained_variance_ratio": r, "cumulative": c}
                       for j, (r, c) in enumerate(zip(model.model.explained_variance_ratio_, model.model.explained_variance_ratio_.cumsum())))
        summaries.append({"session": prepared.spec.key, "population": pop, "n_columns": len(model.mean_hz),
                          "n_trials": len(prepared.rows), "participation_ratio": participation_ratio(eigen)})
        for key, value in {"components": model.model.components_, "mean_hz": model.mean_hz,
                           "scale_hz": model.scale_hz, "center": model.model.mean_, "trial_rows": prepared.rows,
                           "array_columns": prepared.populations[pop]}.items():
            archive[f"{pop}__{key}"] = value
        for epoch, rate in rates.items():
            for role in (0, 1):
                for reward in (0, 1):
                    mask = (prepared.labels == [role, reward]).all(1)
                    archive[f"{pop}__{epoch}__actor{role}_reward{reward}"] = model.transform(rate[mask].mean(0))
    np.savez_compressed(out / "pca_models.npz", **archive)
    pd.DataFrame(spectra).to_csv(out / "spectra.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    return pd.DataFrame(summaries)


def run_session_dpca(prepared, output_dir):
    """Reuse canonical method and nested training-only regularization unchanged.

    This pilot generalization runs feedback only. Choice is retained in the
    verified prepared data for a separately requested retrospective analysis.
    """
    from .dpca_validation import select_regularizer, fit_trials, nested_cv
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary, cv_rows, failures, archive = [], [], [], {}
    for pop in prepared.populations:
        try:
            rates = prepared.rates(pop, "fdbk", (0, .6))
            regularizer, tuning, _ = select_regularizer(rates, prepared.labels, prepared.rows)
            pd.DataFrame(tuning).to_csv(out / f"{pop}_regularizer_search.csv", index=False)
            normalizer, model, tensor, counts = fit_trials(rates, prepared.labels, regularizer)
            cv_marg, cv_metric, detail, selected = nested_cv(rates, prepared.labels, prepared.rows)
            for item in cv_metric:
                cv_rows.append({"session": prepared.spec.key, "population": pop, **item})
            for name, value in {"condition_tensor": tensor, "trial_rows": prepared.rows, "array_columns": prepared.populations[pop],
                                "condition_counts": counts, "normalization_mean": normalizer.mean, "normalization_scale": normalizer.scale}.items():
                archive[f"{pop}__{name}"] = value
            for marginal in model.encoders_:
                archive[f"{pop}__{marginal}__encoder"] = model.encoders_[marginal]
                archive[f"{pop}__{marginal}__decoder"] = model.decoders_[marginal]
            archive[f"{pop}__center"] = model.center_
            pd.DataFrame(cv_marg).to_csv(out / f"{pop}_cv_marginalizations.csv", index=False)
            pd.DataFrame(detail).to_csv(out / f"{pop}_nested_tuning.csv", index=False)
            pd.DataFrame(selected).to_csv(out / f"{pop}_cv_trial_ledger.csv", index=False)
            summary.append({"session": prepared.spec.key, "population": pop, "regularizer": regularizer, "status": "complete"})
        except ValueError as exc:
            failures.append({"session": prepared.spec.key, "population": pop, "reason": str(exc)})
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(out / "cv_metrics.csv", index=False)
    pd.DataFrame(failures, columns=["session", "population", "reason"]).to_csv(out / "failures.csv", index=False)
    np.savez_compressed(out / "dpca_models.npz", **archive)
    return pd.DataFrame(summary)
