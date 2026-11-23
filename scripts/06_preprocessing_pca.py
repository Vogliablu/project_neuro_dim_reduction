#!/usr/bin/env python3
"""Run the audited Lalo PCA workflow from the repository root (offline)."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_neuro.pca_workflow import run_workflow


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nwb", type=Path, default=ROOT / "data/raw/sub-Lalo_ses-20230223.nwb")
    p.add_argument("--references", type=Path, default=ROOT / "data/reference/chen_2026")
    p.add_argument("--out", type=Path, default=ROOT / "results/pca/Lalo_20230223")
    args = p.parse_args()
    run_workflow(args.nwb, args.references, args.out)


if __name__ == "__main__":
    main()
