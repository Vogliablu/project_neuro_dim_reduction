#!/usr/bin/env python3
"""Run the verified single-session TDR workflow."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_neuro.tdr_workflow import run_tdr

if __name__ == "__main__":
    run_tdr(ROOT)
