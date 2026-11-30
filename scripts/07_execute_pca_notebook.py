#!/usr/bin/env python3
"""Execute notebook 02 using this interpreter's kernel; preserve all outputs."""
from pathlib import Path
import hashlib
import json
import os
import sys

os.environ.setdefault("IPYTHONDIR", "/tmp/project_neuro_ipython")
os.environ.setdefault("JUPYTER_RUNTIME_DIR", "/tmp/project_neuro_jupyter")

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/02_preprocessing_pca.ipynb"
    notebook = nbformat.read(path, as_version=4)
    km = AsyncKernelManager()
    # Select this exact environment without modifying the user's kernel registry.
    km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    def completed(cell, cell_index, execute_reply):
        print(f"Executed code cell {cell_index + 1}/{len(notebook.cells)}", flush=True)

    print("Starting notebook kernel in the project environment...", flush=True)
    NotebookClient(notebook, km=km, timeout=600, startup_timeout=60, on_cell_executed=completed,
                   resources={"metadata": {"path": str(root)}}).execute(cleanup_kc=True)
    nbformat.write(notebook, path)
    out = root / "results/pca/Lalo_20230223"
    created = [path, Path(__file__), root / "scripts/06_preprocessing_pca.py",
               root / "tests/conftest.py", root / "tests/test_preprocessing_pca.py", root / "tests/test_pca_conditions.py"]
    created += [root / "src/project_neuro" / name for name in
                ["nwb_qc.py", "pca.py", "pca_workflow.py", "spike_validation.py", "pca_conditions.py"]]
    created += [p for p in (root / "data/reference/chen_2026").rglob("*") if p.is_file()]
    inventory = out / "created_files.txt"
    created += [p for p in out.iterdir() if p.is_file()] + [inventory, out / "output_checksums.json"]
    inventory.write_text("\n".join(sorted({str(p.resolve().relative_to(root)) for p in created})) + "\n")
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in out.iterdir() if p.is_file() and p.name != "output_checksums.json"}
    hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "output_checksums.json").write_text(json.dumps(hashes, indent=2) + "\n")
    report = out / "README.md"
    text = report.read_text()
    if "## Output files" in text:
        text = text.split("## Output files")[0] + "## Output files\n\n"
        text += "Exact created-file inventory: `created_files.txt`. Output checksums: `output_checksums.json`.\n\n"
        text += "\n".join(f"- `{p.name}`" for p in sorted(out.iterdir()) if p.is_file()) + "\n"
        report.write_text(text)
        hashes[str(report.relative_to(root))] = hashlib.sha256(report.read_bytes()).hexdigest()
        (out / "output_checksums.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(f"Executed {path.relative_to(root)} end to end with {sys.executable}")


if __name__ == "__main__":
    main()
