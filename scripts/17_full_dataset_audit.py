#!/usr/bin/env python3
"""Audit the binned session collection without fitting any neural model."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_neuro.dataset_audit import audit_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binned-dir", type=Path, default=Path("data/binned_47"))
    parser.add_argument("--archive", type=Path, default=Path("data/drive/neural_preprocessed_data-001.zip"))
    parser.add_argument("--out", type=Path, default=Path("results/full_dataset_audit"))
    parser.add_argument("--cache-dir", action="append", type=Path, default=[Path("data/behavior_test")],
                        help="Search another directory for already extracted, CRC-matching NWBs")
    parser.add_argument("--temp-root", type=Path, help="Existing scratch directory with free space for one NWB")
    arguments = parser.parse_args()
    audit_dataset(ROOT / arguments.binned_dir, ROOT / arguments.archive, ROOT / arguments.out,
                  cache_dirs=[ROOT / path for path in arguments.cache_dir], temp_root=arguments.temp_root)


if __name__ == "__main__":
    main()
