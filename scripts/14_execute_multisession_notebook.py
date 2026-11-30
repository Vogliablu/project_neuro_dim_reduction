#!/usr/bin/env python3
"""Execute notebook 05 in this venv and inventory all pilot artifacts."""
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


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/05_multisession_validation.ipynb"
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    out = root / "results/multisession_validation"
    out.mkdir(parents=True, exist_ok=True)
    validation = out / "notebook_validation.json"
    validation.write_text(json.dumps({"notebook": str(path.relative_to(root)), "execution": "running"}) + "\n")
    km = AsyncKernelManager()
    km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    def completed(cell, cell_index, execute_reply):
        print(f"Executed code cell {cell_index + 1}/{len(notebook.cells)}", flush=True)
    print("Executing independent-session pilot validation...", flush=True)
    client = NotebookClient(notebook, km=km, timeout=1800, startup_timeout=60, on_cell_executed=completed,
                            resources={"metadata": {"path": str(root)}})
    try:
        client.execute(cleanup_kc=True)
    except BaseException as exc:
        validation.write_text(json.dumps({"notebook": str(path.relative_to(root)), "execution": "failed or interrupted",
                                          "error": f"{type(exc).__name__}: {exc}"}, indent=2) + "\n")
        raise
    finally:
        nbformat.write(notebook, path)
    out = root / "results/multisession_validation"
    files = [p for p in out.rglob("*") if p.is_file()]
    files += [path, Path(__file__), root / "scripts/12_download_pilot_sessions.py", root / "scripts/13_multisession_validation.py",
              root / "tests/test_multisession.py"]
    files += [root / "src/project_neuro" / name for name in ("session_analysis.py", "multisession.py", "tdr_statistics.py")]
    files += [p for p in (root / "data/reference/multisession").rglob("*") if p.is_file()]
    inventory = out / "created_files.txt"
    files += [inventory, out / "output_checksums.json"]
    inventory.write_text("\n".join(sorted({str(p.relative_to(root)) for p in files})) + "\n")
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in out.rglob("*") if p.is_file() and p.name != "output_checksums.json"}
    hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "output_checksums.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(f"Executed {path.relative_to(root)} end to end with {sys.executable}")


if __name__ == "__main__":
    main()
