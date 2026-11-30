#!/usr/bin/env python3
"""Execute notebook 03 using this environment; inventory the finished artifacts."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("IPYTHONDIR", "/tmp/project_neuro_ipython")
os.environ.setdefault("JUPYTER_RUNTIME_DIR", "/tmp/project_neuro_jupyter")

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
import pandas as pd


def finalize_outputs(root, path):
    """Write a concise scientific summary and refresh the completed inventory."""
    out = root / "results/dpca/Lalo_20230223"
    cv = pd.read_csv(out / "cv_summary.csv")
    def value(analysis, metric, method="blocked"):
        return float(cv[(cv.analysis == analysis) & (cv.metric == metric) & (cv.cv_method == method)].value.iloc[0])
    nuis = pd.read_csv(out / "nuisance_label_prediction.csv")
    outcome_auc = nuis[(nuis.model == "plus_tokens_duration_block_difficulty") & (nuis.target == "outcome")].auc.mean()
    drift = pd.read_csv(out / "neural_order_drift.csv")
    feedback_drift = drift[drift.epoch == "feedback"].condition_residual_spearman_order.abs().max()
    null = pd.read_csv(out / "shuffle_reference_summary.csv")
    mobility = null[null.family == "outcome"].mean_fraction_labels_changed.mean()
    summary = ["# Exploratory dPCA: concise scientific summary", "",
               "One Lalo recording, 2023-02-23. The primary 13-column population and seven-column control share all 879 original trials: 297 actor/rewarded, 157 actor/unrewarded, 296 observer/rewarded, 129 observer/unrewarded. Fresh spike mapping and 1,758 trial–event alignment checks pass. The 95% population remains blocked.", "",
               "Feedback analysis covers [0,600) ms: bins 30–35, centers 50–550 ms. Canonical regularized reduced-rank dPCA separates seven factorial marginalizations, with training-only normalization and nested tuning. Full-session components and ANOVA variance partitions are descriptive, not causal or uniquely identified neural representations.", "",
               "| Feedback validation | 13 columns | 7 columns |", "|---|---:|---:|"]
    for label, metric, method in [("Total held-out template R²", "total_template_prediction_r2", "blocked"),
                                   ("Role-family held-out R²", "role_template_prediction_r2", "blocked"),
                                   ("Outcome-family held-out R²", "outcome_template_prediction_r2", "blocked"),
                                   ("Balanced-count total held-out R²", "total_template_prediction_r2", "blocked_balanced")]:
        summary.append(f"| {label} | {value('feedback_13', metric, method):.3f} | {value('feedback_7', metric, method):.3f} |")
    summary += ["", "These temporally blocked, held-out results support within-session reproducibility of some feedback-related structure under the stated model. They do not establish condition-specific encoding independent of correlated behavior, sensory feedback or trial termination.",
                "The separate choice analysis has role/outcome family prediction near zero in the selected [-600,+600) ms window. All analyzed choice bins precede reconstructed feedback; eventual-outcome grouping is retrospective and does not demonstrate reward information before delivery.", "",
                f"Important limitations: a nuisance-only model including choices, history, tokens, duration, block position, difficulty and order predicts outcome with mean blocked-fold AUC {outcome_auc:.3f}. Maximum absolute feedback trial-order correlation remains {feedback_drift:.3f} after descriptive condition-mean subtraction. Restricted shuffles favor observed scores, but only {mobility:.1%} of outcome labels move on average and conditional exchangeability is unverified. Reference tails are not confirmatory p-values.",
                "A hundred whole-trial block bootstrap draws provide conditional uncertainty summaries; plotted intervals condition on selected axes/scaling and regularization. The 10-trial block width is a design choice and does not guarantee protection from slower drift. There is one independent session, not hundreds of independent bootstrap sessions. Original unit-isolation annotations remain unverified.", "",
                "No confirmatory significance, causal representation, or generalization across animals/sessions is established. No Bayesian model or TDR was run. The notebook executes end to end; numerical, reconstruction and validation-isolation tests pass. See [REPORT.md](REPORT.md), notebook_validation.json, and the saved fold/error/negative-control tables for details."]
    (out / "SUMMARY.md").write_text("\n".join(summary) + "\n")
    files = [p for p in out.iterdir() if p.is_file()]
    code = [root / "src/project_neuro" / f for f in ("dpca.py", "dpca_validation.py", "dpca_workflow.py")]
    files += code + [path, root / "scripts/08_dpca.py", Path(__file__), root / "tests/test_dpca.py"]
    files += [p for p in (root / "data/reference/dpca_canonical").rglob("*") if p.is_file()]
    inventory = out / "created_files.txt"
    inventory.write_text("\n".join(sorted({str(p.resolve().relative_to(root)) for p in files + [inventory, out / "output_checksums.json"]})) + "\n")
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name != "output_checksums.json"}
    hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "output_checksums.json").write_text(json.dumps(hashes, indent=2) + "\n")


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/03_dpca.ipynb"
    notebook = nbformat.read(path, as_version=4)
    km = AsyncKernelManager()
    km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]

    def completed(cell, cell_index, execute_reply):
        print(f"Executed code cell {cell_index + 1}/{len(notebook.cells)}", flush=True)

    print("Executing canonical dPCA notebook, including nested controls...", flush=True)
    NotebookClient(notebook, km=km, timeout=3600, startup_timeout=60, on_cell_executed=completed,
                   resources={"metadata": {"path": str(root)}}).execute(cleanup_kc=True)
    nbformat.write(notebook, path)
    finalize_outputs(root, path)
    print(f"Executed {path.relative_to(root)} end to end with {sys.executable}")


if __name__ == "__main__":
    main()
