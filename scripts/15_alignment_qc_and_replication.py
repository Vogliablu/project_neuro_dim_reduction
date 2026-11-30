#!/usr/bin/env python3
"""Run exact alignment diagnostics and QC-conditioned replication offline."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_neuro.alignment_replication import run_alignment_replication

if __name__ == "__main__":
    print(run_alignment_replication(ROOT))
