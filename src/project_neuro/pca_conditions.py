"""Exploratory condition trajectories in a shared, single-trial PCA basis.

Each population fit pools BOTH epochs and ALL retained trials. Conditions are
only used for averaging after fitting. No model is fitted per condition.
"""
import json
import os
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/project_neuro_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .nwb_qc import select_complete
from .pca import PopulationPCA, counts_to_hz, participation_ratio
from .spike_validation import (audit_other_columns, verify_behavior,
                               verify_reference_files, verify_simultaneous)


CONDITIONS = (
    ("actor_rewarded", "Actor + rewarded", 1, 1),
    ("actor_unrewarded", "Actor + unrewarded", 1, 0),
    ("observer_rewarded", "Observer + rewarded", 0, 1),
    ("observer_unrewarded", "Observer + unrewarded", 0, 0),
)


def verify_condition_labels(trials, reference_dir, subject="Lalo", session="20230223"):
    """Require the inspected, checksum-pinned source interpretation for Lalo.

    Explicitly use CURRENT-trial player and outcome for both alignments. Some
    author raster plots shift choice labels to previous-trial outcomes; that
    convention is intentionally not copied for this current-trial comparison.
    """
    if subject not in ("Lalo", "Offenbach"):
        raise ValueError("Unverified subject identity")
    recorded_agent = 1 if subject == "Lalo" else 0
    root = Path(reference_dir)
    manifest = verify_reference_files(root)
    if manifest["commit"] != "34ed82a7f34137da3d8e97347140a4f9ef4353d7":
        raise ValueError("A different author revision requires a fresh role/reward audit")
    anchors = {
        "pyTdr/tdrLoadSessionData.py": ['agent_id = 0 if subject_name == "O" else 1'],
        "pyTdr/tdrGetTaskVars.py": ['if subject_name == "L":', 'task_var["actor"] = -task_var["actor"] + 1'],
        "spikes/spike_utils.py": ['actor_observer = "actor" if player == agent_idx else "observer"',
                                  'if reward == 1:', 'condition = f"rew_{actor_observer}"', 'condition = f"no_rew_{actor_observer}"'],
    }
    evidence = []
    for filename, quotes in anchors.items():
        lines = (root / filename).read_text().splitlines()
        for quote in quotes:
            hits = [i + 1 for i, line in enumerate(lines) if quote in line]
            if not hits:
                raise ValueError(f"Condition-label evidence missing: {filename}: {quote}")
            evidence.append({"file": filename, "lines": hits, "source_excerpt": quote})
    for name in ("player", "reward"):
        vals = trials[name].to_numpy(float)
        if not np.isfinite(vals).all() or not np.isin(vals, [0, 1]).all():
            raise ValueError(f"Unknown or missing {name} labels: stop condition analysis")
    return {"subject": subject, "session": session, "author_commit": manifest["commit"],
            "recorded_agent": recorded_agent,
            "player_to_role": {str(i): "actor" if i == recorded_agent else "observer" for i in (0, 1)},
            "reward_to_outcome": {"0": "unrewarded", "1": "rewarded"}, "evidence": evidence,
            "trial_label_reference": "current trial, unchanged between choice and fdbk; no shifting",
            "interpretation": "Reward groups at choice are retrospective outcome groups, not evidence of a reward response before delivery"}


def condition_masks(trials):
    """Four exhaustive, disjoint masks; reject unknown labels and empty cells."""
    for col in ("player", "reward"):
        vals = trials[col].to_numpy(float)
        if not np.isfinite(vals).all() or not np.isin(vals, [0, 1]).all():
            raise ValueError(f"Unverified {col} labels")
    masks = {name: (trials.player.to_numpy() == player) & (trials.reward.to_numpy() == reward)
             for name, _, player, reward in CONDITIONS}
    if not all(m.any() for m in masks.values()):
        raise ValueError("At least one role/outcome cell has zero trials")
    return masks


def project_condition_means(rates, trials, fitted):
    """Use one unchanged fitted transform for all condition/epoch means."""
    masks = condition_masks(trials)
    trajectories = {}
    for epoch, activity in rates.items():
        if activity.ndim != 3 or len(activity) != len(trials) or not np.isfinite(activity).all():
            raise ValueError("Rates and condition rows must match and be complete")
        trajectories[epoch] = {name: fitted.transform(activity[mask].mean(axis=0)) for name, mask in masks.items()}
    return trajectories


def _save(fig, out, name):
    for suffix in ("png", "svg"):
        path = out / f"{name}.{suffix}"
        fig.savefig(path, dpi=170, bbox_inches="tight", metadata={"Date": None} if suffix == "svg" else None)
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def plot_conditions(trajectories, fitted, n_by_condition, left, title, out, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True, sharex=True, sharey=True)
    zero = int(np.flatnonzero(np.isclose(left, 0, atol=1e-8))[0])
    for ax, epoch in zip(axes, ("choice", "fdbk")):
        for cond, label, player, reward in CONDITIONS:
            z = trajectories[epoch][cond]
            color = "#bd5c17" if player == 1 else "#2466a0"
            ax.plot(z[:, 0], z[:, 1], color=color, ls="-" if reward else "--", lw=1.8,
                    label=f"{label} (n={n_by_condition[cond]})")
            ax.scatter(z[0, 0], z[0, 1], color=color, marker="o", s=18)
            ax.scatter(z[-1, 0], z[-1, 1], color=color, marker="s", s=18)
            ax.scatter(z[zero, 0], z[zero, 1], color=color, marker="*", s=85)
            for k in range(0, len(z) - 1, 15):
                ax.annotate("", xy=z[k + 1, :2], xytext=z[k, :2], arrowprops={"arrowstyle": "->", "color": color})
        ratios = fitted.model.explained_variance_ratio_ * 100
        ax.set(title=f"{epoch} alignment", xlabel=f"PC1 ({ratios[0]:.2f}% single-trial variance)",
               ylabel=f"PC2 ({ratios[1]:.2f}% single-trial variance)")
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(0, color="0.85", lw=.6)
        ax.axvline(0, color="0.85", lw=.6)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle(f"{title}: same-trial role × outcome\nOne shared basis for all conditions and both epochs; exploratory means")
    fig.supxlabel("Standardized PC units. Circle: start; square: end; star: [0, 0.1) s bin. No smoothing or condition balancing.", fontsize=9)
    _save(fig, out, name)


def plot_spectra(spectra, summary, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    complete = summary[summary.status == "complete"]
    for row in complete.itertuples():
        d = spectra[spectra.analysis == row.analysis]
        label = f"{row.n_columns} columns / {row.n_trials} trials"
        axes[0].plot(d.pc, d.explained_variance_ratio * 100, "o-", ms=3, label=label)
        axes[1].plot(d.pc, d.cumulative_explained_variance_ratio * 100, "o-", ms=3, label=label)
    axes[0].set(xlabel="Principal component", ylabel="Explained single-trial variance (%)")
    axes[1].set(xlabel="Number of components", ylabel="Cumulative variance (%)", ylim=(0, 102))
    labels = [f"{r.n_columns} cols\n{r.n_trials} trials" for r in complete.itertuples()]
    axes[2].bar(labels, complete.participation_ratio)
    axes[2].scatter(labels, complete.n_columns, color="k", marker="_", s=100, label="Feature count (upper bound)")
    axes[2].set(ylabel="Participation ratio", title="Descriptive effective covariance dimension")
    for ax in axes[:2]:
        ax.legend(fontsize=8)
    axes[2].legend(fontsize=7)
    fig.suptitle("Neuron-selection sensitivity: full-session shared PCA; different fits have different axes")
    _save(fig, out, "pca_selection_sensitivity")


def investigate_boundary_failures(arrays, spikes, mapping, seed_events, failures, columns, dt, first, out):
    """Expose exact contradictory inequalities; never relax timing or alter counts."""
    from .spike_validation import feasible_starts
    bounds, recon, float_tests, findings = [], [], [], []
    lattice_hz = 30000  # tested numerical lattice, not an assumed hardware-clock metadata value
    lattice_error = max(float(np.max(np.abs(s * lattice_hz - np.rint(s * lattice_hz)))) for s in spikes if len(s))
    for failure in failures.itertuples():
        epoch, row = failure.epoch, failure.trial_row
        seed = seed_events[(seed_events.epoch == epoch) & (seed_events.trial_row == row)].iloc[0]
        trial_bounds = []
        for col in columns:
            s = spikes[mapping[col]]
            counts = arrays[epoch][row, :, col].astype(int)
            local = feasible_starts(s, counts, dt, seed.window_start_low_seconds - .02, seed.window_start_high_seconds + .02)
            if len(local) != 1:
                raise ValueError("Boundary diagnostic needs one nearby interval per column")
            lo, hi = local[0]
            p = np.searchsorted(s, (lo + hi) / 2, side="left")
            cs = np.r_[0, counts.cumsum()]
            ss = np.r_[-np.inf, s, np.inf]
            lowers, uppers = ss[p + cs] - np.arange(len(cs)) * dt, ss[p + cs + 1] - np.arange(len(cs)) * dt
            jl, ju = int(lowers.argmax()), int(uppers.argmin())
            item = {"epoch": epoch, "trial_row": row, "array_column": int(col), "nwb_spike_row": int(mapping[col]),
                    "lower_exclusive_seconds": float(lowers[jl]), "upper_inclusive_seconds": float(uppers[ju]),
                    "lower_constraint_bin_boundary": jl, "upper_constraint_bin_boundary": ju,
                    "lower_constraint_spike_seconds": float(ss[p + cs][jl]),
                    "upper_constraint_spike_seconds": float(ss[p + cs + 1][ju])}
            trial_bounds.append(item)
            bounds.append(item)
        lower = max(trial_bounds, key=lambda b: b["lower_exclusive_seconds"])
        upper = min(trial_bounds, key=lambda b: b["upper_inclusive_seconds"])
        boundary = (lower["lower_exclusive_seconds"] + upper["upper_inclusive_seconds"]) / 2
        for shift in (-1, 0, 1):
            start = boundary + shift / lattice_hz
            for col in columns:
                counts = arrays[epoch][row, :, col].astype(int)
                got = np.diff(np.searchsorted(spikes[mapping[col]], start + np.arange(len(counts) + 1) * dt, side="left"))
                for b in np.flatnonzero(got != counts):
                    recon.append({"epoch": epoch, "trial_row": row, "shift_lattice_ticks": shift, "array_column": int(col),
                                  "bin": int(b), "stored_count": int(counts[b]), "reconstructed_count": int(got[b])})
        # Test the author's relative-time np.histogram convention near the tie.
        base_event = boundary - first
        bins = np.arange(first, first + arrays[epoch].shape[1] * dt + dt, dt)
        for ulps in range(-20, 21):
            event = base_event + ulps * np.spacing(base_event)
            bad = [int(c) for c in columns if not np.array_equal(
                np.histogram(spikes[mapping[c]] - event, bins=bins)[0], arrays[epoch][row, :, c])]
            float_tests.append({"epoch": epoch, "trial_row": row, "event_shift_ulps": ulps,
                                "event_seconds": event, "n_mismatching_columns": len(bad), "mismatching_columns": ";".join(map(str, bad))})
        findings.append({"epoch": epoch, "trial_row": int(row), "trial_number": int(row + 1),
                         "lower_column": lower["array_column"], "upper_column": upper["array_column"],
                         "required_start_strictly_greater_than": lower["lower_exclusive_seconds"],
                         "required_start_less_than_or_equal_to": upper["upper_inclusive_seconds"],
                         "intersection_width_seconds": upper["upper_inclusive_seconds"] - lower["lower_exclusive_seconds"],
                         "lower_adjusted_lattice_tick": int(round(lower["lower_exclusive_seconds"] * lattice_hz)),
                         "upper_adjusted_lattice_tick": int(round(upper["upper_inclusive_seconds"] * lattice_hz))})
    pd.DataFrame(bounds).to_csv(out / "alignment_failure_95_bounds.csv", index=False)
    pd.DataFrame(recon).to_csv(out / "alignment_failure_95_reconstruction.csv", index=False)
    pd.DataFrame(float_tests).to_csv(out / "alignment_failure_95_float_tests.csv", index=False)
    report = {"status": "blocked", "failed_trial_epochs": findings, "tested_lattice_hz": lattice_hz,
              "maximum_spike_lattice_residual_ticks": lattice_error,
              "interpretation": "Opposite boundary assignments at the same adjusted timestamp; no nonempty common start interval. Counts are individually reproducible but not jointly reproducible under the audited bin convention.",
              "cause_limit": "Quantization or an earlier preprocessing difference is possible; the original conversion metadata do not establish the cause. No tolerance change, count correction, or trial exclusion used to rescue the 95% fit."}
    (out / "alignment_failure_95.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def run_condition_analysis(arrays, trials, spikes, mapping, primary_events, primary_fit,
                           dt, first, left, reference_dir, out):
    """Revalidate populations, then fit/project and save all identity/QC tables."""
    out = Path(out)
    label_verification = verify_condition_labels(trials, reference_dir)
    (out / "condition_label_verification.json").write_text(json.dumps(label_verification, indent=2) + "\n")
    rows98, cols98 = select_complete(arrays, .98)
    rows90, cols90 = select_complete(arrays, .90)
    rows95, cols95 = select_complete(arrays, .95)
    if len(cols98) != 7 or len(cols90) != 13 or not np.isin(rows90, rows98).all() or not np.isin(cols98, cols90).all():
        raise ValueError("Audited population identities/nesting changed; stop comparison")
    print(f"Revalidating 90% population: {len(cols90)} columns, {len(rows90)} trials, both epochs...", flush=True)
    events90 = verify_simultaneous(arrays, spikes, mapping, rows90, cols90, dt, first)
    events90.to_csv(out / "retained_event_validation_coverage_90.csv", index=False)
    behavioral90, clocks90 = verify_behavior(trials, reference_dir, events90, first)
    (out / "behavior_alignment_coverage_90.json").write_text(json.dumps(behavioral90, indent=2) + "\n")
    clocks90.to_csv(out / "behavior_clock_residuals_coverage_90.csv", index=False)
    check95 = audit_other_columns(arrays, spikes, mapping, primary_events[primary_events.trial_row.isin(rows95)], dt, columns=cols95)
    check95.to_csv(out / "event_validation_coverage_95.csv", index=False)
    failures = check95.loc[~check95.all_available_columns_share_exact_start]
    if len(failures):
        investigation = investigate_boundary_failures(arrays, spikes, mapping, primary_events, failures, cols95, dt, first, out)
    else:
        investigation = {"status": "passed", "failed_trial_epochs": []}
        (out / "alignment_failure_95.json").write_text(json.dumps(investigation, indent=2) + "\n")
    check90 = audit_other_columns(arrays, spikes, mapping, events90, dt, columns=cols90)
    check90.to_csv(out / "event_validation_coverage_90.csv", index=False)
    check98 = audit_other_columns(arrays, spikes, mapping, primary_events, dt, columns=cols98)
    check98.to_csv(out / "event_validation_coverage_98.csv", index=False)
    if not check90.all_available_columns_share_exact_start.all() or not check98.all_available_columns_share_exact_start.all():
        raise ValueError("Event audit failed before condition PCA")

    populations = [("coverage_98", .98, rows98, cols98, primary_fit),
                   ("coverage_90", .90, rows90, cols90, None),
                   ("coverage_98_matched_trials", .98, rows90, cols98, None)]
    # If a new audited file resolves the 95% conflict, treat it as another valid fit.
    if not len(failures):
        populations.append(("coverage_95", .95, rows95, cols95, None))
    summaries, spectra, memberships, identities, counts_table, curve_rows, distances = [], [], [], [], [], [], []
    model_archive, models = {}, {}
    full_masks = condition_masks(trials)
    for name, cutoff, rows, cols, fitted in populations:
        kept = trials.iloc[rows]
        masks = condition_masks(kept)
        rates = {e: counts_to_hz(x[rows][:, :, cols], dt) for e, x in arrays.items()}
        observations = np.concatenate([x.reshape(-1, len(cols)) for x in rates.values()])
        if fitted is None:
            fitted = PopulationPCA.fit(observations)
        elif len(fitted.mean_hz) != len(cols) or not np.allclose(fitted.mean_hz, observations.mean(0), atol=1e-12):
            raise ValueError("Primary PCA normalization does not match retained population")
        models[name] = fitted
        eigenvalues = fitted.model.explained_variance_
        pr = participation_ratio(eigenvalues)
        summaries.append({"analysis": name, "minimum_column_coverage": cutoff, "status": "complete",
                          "n_columns": len(cols), "n_trials": len(rows), "n_observations": len(observations),
                          "event_checks": 2 * len(rows), "pc1_fraction": fitted.model.explained_variance_ratio_[0],
                          "pc1_pc2_fraction": fitted.model.explained_variance_ratio_[:2].sum(),
                          "participation_ratio": pr, "participation_ratio_per_column": pr / len(cols),
                          "trial_control": name == "coverage_98_matched_trials"})
        for j, (ev, ratio) in enumerate(zip(eigenvalues, fitted.model.explained_variance_ratio_)):
            spectra.append({"analysis": name, "pc": j + 1, "eigenvalue": ev, "explained_variance_ratio": ratio,
                            "cumulative_explained_variance_ratio": fitted.model.explained_variance_ratio_[:j + 1].sum()})
        for i, col in enumerate(cols):
            identities.append({"analysis": name, "feature_index": i, "array_column": int(col), "nwb_spike_row": int(mapping[col])})
        for cond, label, player, reward in CONDITIONS:
            mask = masks[cond]
            counts_table.append({"analysis": name, "condition": cond, "label": label, "player": player, "reward": reward,
                                 "n_trials": int(mask.sum()), "all_behavioral_trials": int(full_masks[cond].sum()),
                                 "retained_fraction": float(mask.sum() / full_masks[cond].sum())})
            memberships.extend({"analysis": name, "array_trial_row": int(r), "nwb_trial_id": int(trials.iloc[r].id),
                                "trial_num": int(trials.iloc[r].trial_num), "player": player, "reward": reward,
                                "condition": cond} for r in rows[mask])
        trajectories = project_condition_means(rates, kept, fitted)
        for epoch, curves in trajectories.items():
            for cond, z in curves.items():
                for b in range(len(left)):
                    for pc in range(z.shape[1]):
                        curve_rows.append({"analysis": name, "epoch": epoch, "condition": cond,
                                           "bin": b, "bin_left_edge_seconds": left[b], "bin_center_seconds": left[b] + dt / 2,
                                           "pc": pc + 1, "score": float(z[b, pc]), "n_trials": int(masks[cond].sum())})
            for ca, cb in combinations(curves, 2):
                diff = curves[ca] - curves[cb]
                distances.append({"analysis": name, "epoch": epoch, "condition_a": ca, "condition_b": cb,
                                  "pc1_pc2_rms_distance": float(np.sqrt(np.mean(np.sum(diff[:, :2] ** 2, axis=1)))),
                                  "all_pc_rms_distance_per_sqrt_column": float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)) / len(cols))),
                                  "interpretation": "descriptive whole-window curve distance, no significance or held-out claim"})
        plot_conditions(trajectories, fitted, {k: int(m.sum()) for k, m in masks.items()}, left,
                        f"{len(cols)} columns / {len(rows)} trials", out, f"condition_trajectories_{name}")
        for key, value in {"mean_hz": fitted.mean_hz, "scale_hz": fitted.scale_hz, "components": fitted.model.components_,
                           "pca_center": fitted.model.mean_, "eigenvalues": eigenvalues,
                           "explained_variance_ratio": fitted.model.explained_variance_ratio_, "array_trial_rows": rows,
                           "array_columns": cols, "nwb_spike_rows": mapping[cols]}.items():
            model_archive[f"{name}__{key}"] = value
    if len(failures):
        summaries.append({"analysis": "coverage_95", "minimum_column_coverage": .95,
                          "status": "blocked: exact shared event alignment fails", "n_columns": len(cols95), "n_trials": len(rows95),
                          "event_checks": len(check95), "failed_trial_epochs": len(failures), "trial_control": False})
    summary, spectrum = pd.DataFrame(summaries), pd.DataFrame(spectra)
    summary.to_csv(out / "sensitivity_summary.csv", index=False)
    spectrum.to_csv(out / "sensitivity_explained_variance.csv", index=False)
    pd.DataFrame(counts_table).to_csv(out / "condition_counts.csv", index=False)
    pd.DataFrame(memberships).sort_values(["analysis", "array_trial_row"]).to_csv(out / "condition_trial_membership.csv", index=False)
    pd.DataFrame(identities).to_csv(out / "sensitivity_population_identities.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(out / "condition_trajectories.csv", index=False)
    pd.DataFrame(distances).to_csv(out / "condition_curve_distances.csv", index=False)
    np.savez_compressed(out / "condition_pca_models.npz", **model_archive)
    plot_spectra(spectrum, summary, out)
    control = {"trial_overlap_count": len(np.intersect1d(rows98, rows90)),
               "trials_only_in_98": np.setdiff1d(rows98, rows90).tolist(),
               "columns_shared": np.intersect1d(cols98, cols90).tolist(),
               "columns_added_at_90": np.setdiff1d(cols90, cols98).tolist(),
               "comparison": "7/1003 vs 7/879 isolates trial-selection effect within seven columns; 7/879 vs 13/879 holds trials fixed while adding columns. Each population has its own PCA axes and normalization; signs and PC ordering cannot be aligned by name."}
    (out / "selection_comparison.json").write_text(json.dumps(control, indent=2) + "\n")
    return summary, investigation
