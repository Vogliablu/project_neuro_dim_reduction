"""Audited, single-session descriptive PCA; no Bayesian model, dPCA, or TDR."""
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/project_neuro_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .nwb_qc import load_session, missingness, retention_table, select_complete, validate_candidate_shape
from .pca import PopulationPCA, counts_to_hz
from .spike_validation import (audit_other_columns, identify_columns, verify_behavior,
                               verify_reference_files, verify_simultaneous)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def save_figure(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_qc(arrays, column_qc, trial_qc, bin_qc, retention, out):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for i, (epoch, x) in enumerate(arrays.items()):
        ax[0, i].imshow(np.isfinite(x).all(axis=1).T, aspect="auto", origin="lower",
                        interpolation="nearest", cmap="Greys", vmin=0, vmax=1)
        ax[0, i].set(title=f"{epoch}: complete 60-bin blocks (black = observed)",
                     xlabel="Trial row (zero based)", ylabel="Array column")
    for epoch in arrays:
        c = column_qc[column_qc.epoch == epoch]
        t = trial_qc[trial_qc.epoch == epoch]
        ax[1, 0].plot(c.column, c.finite_fraction, marker=".", label=epoch, alpha=.7)
        ax[1, 1].plot(t.trial_row, t.complete_columns, label=epoch, alpha=.7)
    ax[1, 0].axhline(.98, color="tab:red", ls="--", label="Primary cutoff: 98%")
    ax[1, 0].set(xlabel="Array column", ylabel="Finite fraction", ylim=(0, 1.03))
    ax[1, 1].set(xlabel="Trial row (zero based)", ylabel="Columns with complete time courses")
    for a in ax[1]:
        a.legend()
    save_figure(fig, out, "qc_missingness")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for epoch in arrays:
        b = bin_qc[bin_qc.epoch == epoch]
        ax[0].plot(b.bin, b.finite_fraction, label=epoch, alpha=.7)
    ax[0].set(xlabel="Time bin", ylabel="Finite fraction across trials and columns", ylim=(0, 1))
    ax[0].legend()
    ax[1].plot(retention.n_columns, retention.n_complete_joint_trials, "o-")
    for row in retention.itertuples():
        ax[1].annotate(f"{row.minimum_column_coverage:.0%}", (row.n_columns, row.n_complete_joint_trials), xytext=(3, 4), textcoords="offset points")
    ax[1].set(xlabel="Retained columns", ylabel="Complete joint trials", title="Coverage cutoff / complete-case tradeoff")
    save_figure(fig, out, "qc_bins_retention")


def plot_pca(fitted, trajectories, left_edges, dt, out):
    ratios = fitted.model.explained_variance_ratio_
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    pcs = np.arange(1, len(ratios) + 1)
    ax[0].bar(pcs, ratios * 100)
    ax[1].plot(pcs, np.cumsum(ratios) * 100, "o-")
    ax[0].set(xlabel="Principal component", ylabel="Explained variance (%)")
    ax[1].set(xlabel="Number of components", ylabel="Cumulative explained variance (%)", ylim=(0, 102))
    fig.suptitle("Shared PCA: z-scored single-trial activity, both epochs")
    save_figure(fig, out, "pca_explained_variance")
    # The author timepoints are bin LEFT EDGES. Display rate estimates at centers.
    centers = left_edges + dt / 2
    event_bin = int(np.flatnonzero(np.isclose(left_edges, 0, atol=1e-8))[0])
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for epoch, z in trajectories.items():
        line, = ax[0].plot(z[:, 0], z[:, 1], label=epoch)
        color = line.get_color()
        ax[0].scatter(z[0, 0], z[0, 1], color=color, marker="o", s=45)
        ax[0].scatter(z[-1, 0], z[-1, 1], color=color, marker="s", s=45)
        ax[0].scatter(z[event_bin, 0], z[event_bin, 1], color=color, marker="*", s=150)
        for j in range(0, len(z) - 1, 10):
            ax[0].annotate("", xy=z[j + 1, :2], xytext=z[j, :2], arrowprops={"arrowstyle": "->", "color": color})
        ax[1].plot(centers, z[:, 0], label=f"{epoch} PC1", color=color)
        ax[1].plot(centers, z[:, 1], label=f"{epoch} PC2", color=color, ls="--")
    ax[0].set(xlabel="PC1 (standardized activity units)", ylabel="PC2 (standardized activity units)",
              title="Trial-averaged trajectories in one shared basis")
    ax[0].axis("equal")
    ax[0].legend(title="Circle: start; square: end; star: [0, 0.1) s bin", fontsize=8)
    ax[1].axvline(0, color="k", lw=.8)
    ax[1].set(xlabel="Time relative to each alignment event (s; bin centers)", ylabel="PC score", title="Same PCs over time")
    ax[1].legend()
    fig.suptitle("Exploratory grand means across retained trials; no test of condition differences")
    save_figure(fig, out, "pca_choice_fdbk_trajectories")


def plot_alignment(events, clocks, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for epoch in ("choice", "fdbk"):
        e = events[events.epoch == epoch]
        c = clocks[clocks.epoch == epoch]
        ax[0].plot(e.trial_row, (e.event_high_seconds - e.event_low_seconds) * 1000,
                   ".", ms=2, label=epoch)
        ax[1].plot(c.trial_row, c.clock_residual_seconds * 1000, ".", ms=2, label=epoch)
    ax[0].set(xlabel="Retained trial row", ylabel="Common event interval width (ms)",
              title="All seven columns: exact counts share an event time")
    ax[1].set(xlabel="Retained trial row", ylabel="Behavioral/neural clock residual (ms)",
              title="Row alignment verified; clocks differ")
    for a in ax:
        a.legend()
    save_figure(fig, out, "qc_event_alignment")


def run_workflow(nwb_path, reference_dir, output_dir):
    """Run schema/QC first, gate real PCA on identity, simultaneity, and alignment.

    Restricted to the audited Lalo asset. A new session needs a fresh provenance
    audit rather than silently inheriting this file's interpretation.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Remove only this runner's completion marker before a new validation attempt.
    # Consumers must require status=complete and matching input SHA256.
    write_json(out / "run_status.json", {"status": "validating", "pca_permitted": False})
    try:
        return _run(nwb_path, reference_dir, out)
    except Exception as exc:
        write_json(out / "run_status.json", {"status": "blocked", "pca_permitted": False,
                                            "blocker": f"{type(exc).__name__}: {exc}"})
        raise


def _run(nwb_path, reference_dir, out):
    arrays, trials, units, spikes, schema = load_session(nwb_path)
    write_json(out / "nwb_schema.json", schema)
    if (schema["subject"], schema["session_id"], schema["identifier"]) != ("Lalo", "20230223", "0be0f2ef-0518-42aa-b1a4-0da972b3d174"):
        raise ValueError("This workflow requires a new audit for a different NWB session")
    m = schema["arrays"]["choice"]
    dt, first = m["bin_width_seconds"], m["first_bin_seconds"]
    left = np.asarray(m["event_timestamps"])
    validate_candidate_shape(arrays, len(trials), left)
    if not np.allclose(left, first + np.arange(len(left)) * dt, atol=1e-10, rtol=0):
        raise ValueError("Stored relative coordinates disagree with bin metadata")
    for epoch in arrays:
        mm = schema["arrays"][epoch]
        if mm["bin_width_seconds"] != dt or mm["first_bin_seconds"] != first or not np.array_equal(mm["event_timestamps"], left):
            raise ValueError("Epoch binning differs")
    summary, cq, tq, bq = missingness(arrays)
    retention = retention_table(arrays)
    write_json(out / "missingness_summary.json", summary)
    for filename, table in [("column_qc.csv", cq), ("trial_qc.csv", tq), ("time_bin_qc.csv", bq), ("inclusion_criteria.csv", retention)]:
        table.to_csv(out / filename, index=False)
    plot_qc(arrays, cq, tq, bq, retention, out)
    print(f"NWB {schema['nwb_version']}: {len(trials)} trials, {len(units)} spike rows; choice/fdbk {arrays['choice'].shape}.", flush=True)
    print(f"Missingness: {summary['choice']['nan_fraction']:.2%}; identical masks = {summary['choice_fdbk_masks_identical']}; partial time courses = {summary['choice']['partial_trial_column_timecourses']}.", flush=True)
    print(retention.to_string(index=False), flush=True)
    reference_manifest = verify_reference_files(reference_dir)
    print("Verifying exact count fingerprints against all NWB spike trains...", flush=True)
    mapping, fingerprints = identify_columns(arrays, spikes, dt)
    fingerprints.to_csv(out / "spike_fingerprints.csv", index=False)
    mapped = pd.DataFrame({"array_column": np.arange(len(mapping)), "nwb_spike_row": mapping,
                           "nwb_unit_id": units.id.to_numpy()[mapping],
                           "annotation_unit_name_unverified": units.unit_name.to_numpy()[mapping],
                           "annotation_quality_unverified": units.quality.to_numpy()[mapping],
                           "actual_spike_count": [len(spikes[u]) for u in mapping],
                           "annotation_n_spikes_unverified": units.n_spikes.to_numpy()[mapping]})
    mapped.to_csv(out / "verified_column_mapping.csv", index=False)
    units["actual_spike_count"] = [len(s) for s in spikes]
    units["n_spikes_annotation_matches"] = units.n_spikes == units.actual_spike_count
    units.to_csv(out / "unit_annotation_audit.csv", index=False)
    rows, cols = select_complete(arrays, .98)
    if len(cols) != 7:
        raise ValueError("Primary subset differs from audited seven-column population")
    print(f"Verifying shared exact event timing on {len(rows)} trials x {len(cols)} columns, both epochs...", flush=True)
    events = verify_simultaneous(arrays, spikes, mapping, rows, cols, dt, first)
    events.to_csv(out / "retained_event_validation.csv", index=False)
    behavioral, clocks = verify_behavior(trials, reference_dir, events, first)
    write_json(out / "behavior_alignment.json", behavioral)
    clocks.to_csv(out / "behavior_clock_residuals.csv", index=False)
    plot_alignment(events, clocks, out)
    other_audit = audit_other_columns(arrays, spikes, mapping, events, dt)
    other_audit.to_csv(out / "all_columns_event_audit.csv", index=False)
    print("Identity, simultaneous activity, and behavioral trial correspondence verified. Fitting shared PCA.", flush=True)
    retained = trials.iloc[rows].copy()
    retained.insert(0, "array_trial_row", rows)
    retained.to_csv(out / "retained_trials.csv", index=False)
    excluded = trials.drop(index=rows).copy()
    excluded.insert(0, "array_trial_row", excluded.index)
    excluded["exclusion_reason"] = "Missing at least one selected column/bin in either epoch"
    excluded.to_csv(out / "excluded_trials.csv", index=False)
    chosen_mapping = mapped.iloc[cols].copy()
    chosen_mapping.to_csv(out / "retained_units.csv", index=False)
    # Conversion happens ONLY after empirical count, identity and alignment gates.
    rates = {name: counts_to_hz(x[rows][:, :, cols], dt) for name, x in arrays.items()}
    observations = np.concatenate([r.reshape(-1, len(cols)) for r in rates.values()])
    sd = observations.std(axis=0)
    nonconstant = sd > 1e-12
    pd.DataFrame({"array_column": cols, "std_hz": sd, "included_in_pca": nonconstant}).to_csv(out / "normalization_qc.csv", index=False)
    if nonconstant.sum() < 2:
        raise ValueError("Fewer than two nonconstant neural features")
    fit_cols = cols[nonconstant]
    rates = {e: r[:, :, nonconstant] for e, r in rates.items()}
    observations = np.concatenate([r.reshape(-1, len(fit_cols)) for r in rates.values()])
    fitted = PopulationPCA.fit(observations)
    scores = {e: fitted.transform(r) for e, r in rates.items()}
    trajectories = {e: fitted.transform(r.mean(axis=0)) for e, r in rates.items()}
    np.savez_compressed(out / "retained_rates_hz.npz", **rates, array_trial_rows=rows, array_columns=fit_cols,
                        nwb_unit_ids=units.id.to_numpy()[mapping[fit_cols]], time_left_edges_seconds=left,
                        time_centers_seconds=left + dt / 2, bin_width_seconds=dt)
    np.savez_compressed(out / "pca_model.npz", mean_hz=fitted.mean_hz, scale_hz=fitted.scale_hz,
                        components=fitted.model.components_, pca_center=fitted.model.mean_,
                        explained_variance=fitted.model.explained_variance_,
                        explained_variance_ratio=fitted.model.explained_variance_ratio_,
                        singular_values=fitted.model.singular_values_, array_columns=fit_cols,
                        array_trial_rows=rows, n_samples=fitted.model.n_samples_)
    np.savez_compressed(out / "pca_trial_scores.npz", **scores, array_trial_rows=rows)
    pd.DataFrame({"pc": np.arange(1, len(fit_cols) + 1), "explained_variance_ratio": fitted.model.explained_variance_ratio_,
                  "cumulative_explained_variance_ratio": np.cumsum(fitted.model.explained_variance_ratio_)}).to_csv(out / "explained_variance.csv", index=False)
    trajectory_rows = []
    for epoch, z in trajectories.items():
        for i, t in enumerate(left):
            trajectory_rows.append({"epoch": epoch, "bin_left_edge_seconds": t, "bin_center_seconds": t + dt / 2,
                                    **{f"PC{j + 1}": float(z[i, j]) for j in range(z.shape[1])}})
    pd.DataFrame(trajectory_rows).to_csv(out / "mean_trajectories.csv", index=False)
    plot_pca(fitted, trajectories, left, dt, out)
    # Scaling sensitivity keeps precisely the same trials and columns.
    center_fit = PopulationPCA.fit(observations, normalization="center")
    sensitivity = [{"minimum_column_coverage": .98, "normalization": "center", "status": "complete", "n_columns": len(fit_cols),
                    "n_trials": len(rows), "pc1_fraction": center_fit.model.explained_variance_ratio_[0],
                    "pc1_pc2_fraction": center_fit.model.explained_variance_ratio_[:2].sum()}]
    # Inclusion sensitivity: each variant gets its own common normalization/basis.
    # Axes from different variants must not be compared as identical coordinates.
    for threshold in [.98, .95, .90]:
        rr, cc = select_complete(arrays, threshold)
        candidate_events = events[events.trial_row.isin(rr)]
        check = audit_other_columns(arrays, spikes, mapping, candidate_events, dt, columns=cc)
        check.to_csv(out / f"event_validation_coverage_{int(threshold * 100)}.csv", index=False)
        if not check.all_available_columns_share_exact_start.all():
            failures = check.loc[~check.all_available_columns_share_exact_start]
            sensitivity.append({"minimum_column_coverage": threshold, "normalization": "zscore",
                                "status": "blocked: exact shared event alignment fails", "n_columns": len(cc),
                                "n_trials": len(rr), "failed_trial_epochs": len(failures),
                                "pc1_fraction": np.nan, "pc1_pc2_fraction": np.nan})
            print(f"Sensitivity {threshold:.0%} blocked: {len(failures)} trial–epoch alignment failures. Primary PCA remains verified.", flush=True)
            continue
        xx = np.concatenate([counts_to_hz(x[rr][:, :, cc], dt).reshape(-1, len(cc)) for x in arrays.values()])
        varying = xx.std(axis=0) > 1e-12
        ff = PopulationPCA.fit(xx[:, varying])
        sensitivity.append({"minimum_column_coverage": threshold, "normalization": "zscore", "status": "complete", "n_columns": int(varying.sum()),
                            "n_trials": len(rr), "pc1_fraction": ff.model.explained_variance_ratio_[0],
                            "pc1_pc2_fraction": ff.model.explained_variance_ratio_[:2].sum()})
    pd.DataFrame(sensitivity).to_csv(out / "pca_sensitivity.csv", index=False)
    # Keep original labels, with counts before and after exclusion, for selection-bias QC.
    counts = trials.groupby(["player", "reward"], dropna=False).size().rename("all_trials").to_frame()
    counts["retained_trials"] = retained.groupby(["player", "reward"], dropna=False).size()
    counts["retained_trials"] = counts.retained_trials.fillna(0).astype(int)
    counts["retained_fraction"] = counts.retained_trials / counts.all_trials
    counts.to_csv(out / "original_label_retention.csv")
    versions = {p: importlib.metadata.version(p) for p in ["numpy", "scipy", "pandas", "h5py", "scikit-learn", "matplotlib", "pynwb", "pytest", "nbformat", "nbclient"]}
    root = Path(__file__).resolve().parents[2]
    code_paths = [*sorted((root / "src/project_neuro").glob("*.py")), root / "scripts/06_preprocessing_pca.py"]
    provenance = {"input_sha256": hashlib.sha256(Path(nwb_path).read_bytes()).hexdigest(),
                  "input_bytes": Path(nwb_path).stat().st_size, "nwb_identifier": schema["identifier"],
                  "dandiset": "001435", "dandiset_version": "draft", "asset_path": "sub-Lalo/sub-Lalo_ses-20230223.nwb",
                  "author_commit": reference_manifest["commit"], "python": platform.python_version(), "packages": versions,
                  "code_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
                  "git_revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip(),
                  "git_worktree_dirty": bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout),
                  "array_axes": ["trial", "time_bin", "verified_spike_row"], "bin_width_seconds": dt,
                  "time_coordinates": "stored values are bin left edges; plot centers = left edge + 0.05 s",
                  "coverage_threshold": .98, "joint_complete_trials_required": True, "imputation": None,
                  "normalization": "one pooled mean and population SD (ddof=0) per neural feature across both epochs, all retained trial-bins",
                  "pca_fit": "full SVD of concatenated single-trial observations from both epochs; one common basis",
                  "n_observations": len(observations), "n_trials": len(rows), "n_neural_columns": len(fit_cols),
                  "randomness": "none: deterministic full SVD; no sampling, smoothing, or model selection by condition",
                  "inference": "descriptive full-session fit, no held-out or statistical condition-difference claims"}
    write_json(out / "provenance.json", provenance)
    result = {"status": "complete", "pca_permitted": True, "input_sha256": provenance["input_sha256"],
              "n_trials": len(rows), "n_neural_columns": len(fit_cols), "array_columns": fit_cols.tolist(),
              "nwb_spike_rows": mapping[fit_cols].tolist(), "n_event_checks": len(events),
              "all_column_event_conflicts": int((~other_audit.all_available_columns_share_exact_start).sum()),
              "pc1_fraction": float(fitted.model.explained_variance_ratio_[0]),
              "pc1_pc2_fraction": float(fitted.model.explained_variance_ratio_[:2].sum())}
    write_report(out, schema, summary, retention, result, behavioral, chosen_mapping)
    write_json(out / "run_status.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def write_report(out, schema, missing, retention, result, behavioral, mapping):
    lines = ["# Lalo 2023-02-23: NWB audit and initial PCA", "",
             "## Schema and missingness (before PCA)", "",
             f"NWB {schema['nwb_version']}; subject Lalo; {schema['n_trials']} behavioral trials; {schema['n_units']} stored spike-train rows.",
             "`processing/ecephys/choice` and `fdbk` are BinnedAlignedSpikes arrays of shape (1022, 60, 30).",
             "The embedded extension declares [unit,event,bin], but the file uses [trial,bin,column]. `event_timestamps` stores relative bin left edges, not absolute event times. No units_region is stored.",
             "The actual layout and count units were verified through exact count fingerprints against raw spikes, not inferred from shape.", "",
             f"Each array has {missing['choice']['nan_count']:,} NaNs ({missing['choice']['nan_fraction']:.4%}). The masks match exactly. Missingness is by trial–column block across all 60 bins; zero partial time courses. Rows 1003–1021 (trial numbers 1004–1022) are entirely missing. All 30 columns together yield zero complete trials.", "",
             "| Minimum column coverage | Columns | Joint complete trials | Excluded trials |",
             "|---|---:|---:|---:|"]
    lines += [f"| {r.minimum_column_coverage:.0%} | {r.n_columns} | {r.n_complete_joint_trials} | {r.trials_excluded} |" for r in retention.itertuples()]
    lines += ["", "## Verification before fitting", "",
              "For each of 30 columns: three distinct high-count trials per epoch were searched against every raw spike train over the entire recording, with unrestricted event offset and sub-bin phase. All six matches uniquely identified the same NWB spike row. All 30 mappings were distinct; see verified_column_mapping.csv and spike_fingerprints.csv.",
              f"Primary columns: {result['array_columns']}; NWB spike rows/IDs: {result['nwb_spike_rows']}. All {result['n_event_checks']} retained trial–epoch combinations have one nonempty exact window-start interval shared by every selected neural column. Thus this subset contains simultaneous activity.",
              "The same 1,003 trials are retained in both epochs. All shared behavioral-source columns (including trial number, player, reward, choices) and trial start times match row for row. Separate affine clock checks map each inferred neural trial to the identical behavioral row as its unique nearest match. Maximum residuals are recorded in behavior_alignment.json; clocks are not synchronized to millisecond precision.",
              "Author source defines Lalo as agent 1: player=1 is actor and player=0 observer. Original labels are preserved. The initial plots compare only choice and fdbk; no role/outcome contrast is inferred.",
              "Author get_rates_per_unit uses numpy.histogram and returns counts without division; timepoints=timebins[:-1]. Raw-spike fingerprints independently reproduce the 100 ms counts. Convert to Hz by dividing by 0.1; zero counts remain zero and NaNs are never imputed. The window is [-3,+3) seconds, with plotted bin centers -2.95 to +2.95 seconds.", "",
              "## PCA specification and results", "",
              f"{result['n_neural_columns']} nonconstant sorted neural channels and {result['n_trials']} trials; 120,360 joint single-trial observations. A column is eligible if at least 98% of trial-bin entries are finite in each epoch. Retain only trials finite for every selected bin/channel in both epochs. No baseline subtraction, smoothing, or imputation.",
              "Fit one neuron mean and SD (ddof=0) across concatenated choice/fdbk single-trial activity. Standardize both epochs with those same parameters; fit centered full-SVD PCA once. Project both single-trial arrays and their grand means using the identical transform. Saved PCA center is retained, even though standardized means are numerically near zero.",
              f"PC1 explains {result['pc1_fraction']:.2%}; PC1+PC2 explain {result['pc1_pc2_fraction']:.2%} of standardized SINGLE-TRIAL variance. These percentages do not describe variance of the mean trajectories. See pca_sensitivity.csv for the 95%/90% inclusion audits and unscaled, centered-rate comparison. A sensitivity fit is blocked if any exact event-alignment check fails; its variance fractions remain empty. Completed sensitivity fits each use their own shared basis.", "",
              "## Limitations and interpretation", "",
              "- Sorted channels include possible multiunit activity. All 52 n_spikes annotations disagree with actual spike-train lengths. Cluster names, quality, and other per-row annotations are retained as unverified; no good-only filter or anatomical claim uses them. Verified identities here are NWB spike-train rows/IDs, not independently certified original cluster identities.",
              f"- Checking all available columns gives {result['all_column_event_conflicts']} exact shared-event failures (feedback rows 686 and 897 in this run), outside the selected population. Their cause is unresolved; no timestamps or counts were repaired. The primary seven-column analysis passes exact checks on those trials too. Other columns must not inherit the primary subset's timing validation.",
              "- Coverage selection may bias toward stable channels; it retains 7/30 exported channels and 1003/1022 behavioral trials. No claim that the other 22 NWB spike rows occur in these arrays. See original_label_retention.csv for selection by original player/reward codes.",
              "- Choice and feedback windows can overlap in physical recording time. Their concatenation weights both alignments equally for a descriptive fit; it does not create independent observations for a statistical test.",
              "- Grand-mean trajectories are exploratory. Separation, PC magnitude, or explained variance is not statistical evidence of a condition effect. No behavioral Bayesian model, dPCA, TDR, significance test, or cross-session pooling is used.",
              "- Data are from one subject/session; no generalization or held-out performance claim. Independent cluster-quality and precise hardware-event metadata remain limitations.", "",
              "## Reproduce", "", "From the repository root:", "", "```bash",
              ".venv/bin/python scripts/06_preprocessing_pca.py",
              ".venv/bin/python -m pytest -q",
              ".venv/bin/python scripts/07_execute_pca_notebook.py", "```", "",
              "References are cached in data/reference/chen_2026 with SHA256 checksums and pinned author commit 34ed82a7f34137da3d8e97347140a4f9ef4353d7. No author model code is imported or run.",
              "Source: https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025/tree/34ed82a7f34137da3d8e97347140a4f9ef4353d7 ; dataset: https://dandiarchive.org/dandiset/001435 ; paper: https://doi.org/10.1038/s41586-025-09885-0", "",
              "## Output files", ""]
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    lines += [f"- `{name}`" for name in files if name != "README.md"]
    (out / "README.md").write_text("\n".join(lines) + "\n")
