#!/usr/bin/env python3
"""Print NWB schema BEFORE hardcoding trial/event column names.

Example: python scripts/02_inspect_nwb.py data/raw/path/file.nwb
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file', type=Path)
    a = ap.parse_args()
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(a.file), 'r', load_namespaces=True) as io:
        n = io.read()
        print('Session ID:', n.session_id)
        print('Session description:', n.session_description)
        print('Session start:', n.session_start_time)
        print('Units:', len(n.units) if n.units is not None else 'MISSING')
        if n.units is not None:
            print('Unit columns:', n.units.colnames)
            if len(n.units):
                print('Unit 0 spike count:', len(n.units.get_unit_spike_times(0)))
        print('Intervals:', list(n.intervals.keys()))
        if n.trials is not None:
            print('Trial count:', len(n.trials), 'trial columns:', n.trials.colnames)
            print('First two trials (transposed):')
            print(n.trials.to_dataframe().head(2).transpose().to_string(max_rows=100))
        print('Processing modules:', list(n.processing.keys()))
        for name, module in n.processing.items():
            print('Processing', name, 'contains:', list(module.data_interfaces.keys()))
        print('Acquisition:', list(n.acquisition.keys()))
        print('Stimulus:', list(n.stimulus.keys()))
    print('\nDo not assume event names until they have been checked against the paper.')


if __name__ == '__main__':
    main()
