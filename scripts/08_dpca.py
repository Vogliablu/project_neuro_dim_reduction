#!/usr/bin/env python3
"""Run the audited single-session exploratory canonical dPCA workflow."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_neuro.dpca_workflow import run_dpca

if __name__ == "__main__":
    run_dpca(ROOT)
