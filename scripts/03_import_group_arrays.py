#!/usr/bin/env python3
"""Use the group's existing trials.csv and feedback.npy as-is; validate shape/indices.

The group's Fisher-information scripts use feedback shape [trial, time, global neuron]
with NaN for neurons outside a session; and CSV row mapping via neural_index.
This program does NOT fabricate a data recording or change source files.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_inputs(trials_path, feedback_path):
    t = pd.read_csv(trials_path, low_memory=False)
    x = np.load(feedback_path, mmap_mode='r')
    need = ['neural_index', 'session_id', 'subject', 'role', 'reward']
    missing = [k for k in need if k not in t]
    if missing:
        raise ValueError(f'Missing columns {missing}; inspect original CSV mapping')
    if x.ndim != 3:
        raise ValueError(f'Expected [trial,time,neuron], got {x.shape}')
    ids = pd.to_numeric(t.neural_index, errors='raise').to_numpy(dtype=int)
    if len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= len(x)):
        raise ValueError('neural_index must uniquely map CSV rows to feedback.npy rows')
    return t, x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trials', required=True)
    ap.add_argument('--feedback', required=True)
    args = ap.parse_args()
    t, x = load_inputs(args.trials, args.feedback)
    print('feedback shape [trial, time, global_neuron]:', x.shape)
    print('CSV rows:', len(t), 'CSV columns:', list(t.columns))
    print('Subjects/sessions:', t.groupby(['subject', 'session_id']).size().to_string())
    print('Role labels:', t.role.value_counts(dropna=False).to_dict())
    print('Reward labels:', t.reward.value_counts(dropna=False).to_dict())
    print('Finite data fraction:', np.isfinite(x).mean())
    print('INFO: This is only an inventory; no PCA outputs are claimed.')


if __name__ == '__main__':
    main()
