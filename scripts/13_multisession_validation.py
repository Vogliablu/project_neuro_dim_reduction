#!/usr/bin/env python3
"""Run the prespecified, independently audited pilot sessions offline."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_neuro.multisession import run_multisession


if __name__ == "__main__":
    print(run_multisession(ROOT))
