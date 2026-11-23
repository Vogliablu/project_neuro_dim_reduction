#!/usr/bin/env python3
"""Convert ONE inspected NWB session to the group's CSV + NumPy convention.

Explicit mapping is required because the DANDI NWB task-event field names
have not been validated here. Use 02_inspect_nwb.py first.

Only spike timestamps are read; raw high-frequency ElectricalSeries is not
materialized in RAM. The output is an event-aligned [trial,time,unit] rate array.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nwb',type=Path,required=True)
    p.add_argument('--event-column',required=True,help='Absolute event time, e.g. verified outcome onset column')
    p.add_argument('--role-column',required=True,help='Must label this recorded animal as actor/observer')
    p.add_argument('--reward-column',required=True,help='Reward binary 0/1')
    p.add_argument('--choice-column',required=True,help='This animal\'s chosen side, left/right')
    p.add_argument('--subject',required=True,help='Recorded monkey identity, e.g. M1')
    p.add_argument('--session',required=True,help='Unique session label')
    p.add_argument('--trial-column',default=None,help='Optional, chronological trial number')
    p.add_argument('--time-start',type=float,default=-2.95)
    p.add_argument('--fps',type=float,default=10.)
    p.add_argument('--n-bins',type=int,default=65)
    p.add_argument('--out',default='data/converted')
    a=p.parse_args()
    from pynwb import NWBHDF5IO
    path=Path(a.out);path.mkdir(parents=True,exist_ok=True)
    with NWBHDF5IO(str(a.nwb),'r',load_namespaces=True) as io:
        n=io.read()
        if n.trials is None or n.units is None:
            raise ValueError('This NWB must have both n.trials and n.units; inspect schema.')
        trials=n.trials.to_dataframe()
        mapping=[a.event_column,a.role_column,a.reward_column,a.choice_column]
        if a.trial_column:mapping.append(a.trial_column)
        missing=[c for c in mapping if c not in trials.columns]
        if missing:raise ValueError(f'Missing NWB trial columns {missing}. Inspect schema; no guesswork.')
        ev=pd.to_numeric(trials[a.event_column],errors='raise').to_numpy(float)
        if not np.all(np.isfinite(ev)) or not np.all(np.diff(ev)>0):
            raise ValueError('Event timestamps must be finite and strictly chronological.')
        nt=len(trials);nu=len(n.units)
        tcenter=a.time_start+np.arange(a.n_bins)/a.fps
        # counts in non-overlapping, half-open, equal-width bins, converted to Hz.
        edges=np.r_[tcenter-.5/a.fps,tcenter[-1]+.5/a.fps]
        rates=np.empty((nt,a.n_bins,nu),dtype=np.float32)
        for unit in range(nu):
            sp=np.sort(np.asarray(n.units.get_unit_spike_times(unit),dtype=np.float64))
            for j, t in enumerate(ev):
                bins=np.searchsorted(sp,t+edges,side='left')
                rates[j,:,unit] = np.diff(bins)*a.fps
            if unit%20==0:print('Processed units:',unit+1,'/',nu,flush=True)
        columns={
            'neural_index':np.arange(nt,dtype=int),
            'subject':a.subject,
            'session_id':a.session,
            'trial':pd.to_numeric(trials[a.trial_column],errors='raise') if a.trial_column else np.arange(1,nt+1),
            'role':trials[a.role_column].to_numpy(),
            'reward':trials[a.reward_column].to_numpy(),
            'choice':trials[a.choice_column].to_numpy(),
        }
        out_trials=pd.DataFrame(columns)
        out_trials.to_csv(path/'trials.csv',index=False)
        np.save(path/'feedback.npy',rates)
        np.save(path/'unit_ids.npy',np.asarray(n.units.id[:]))
        (path/'provenance.txt').write_text(
            f'NWB: {a.nwb}\nEvent column: {a.event_column}\nRole: {a.role_column}\n'
            f'Reward: {a.reward_column}\nChoice: {a.choice_column}\n'
            f'Time centers: start={a.time_start}s, sampling={a.fps}Hz, bins={a.n_bins}\n'
            'Rate computation: non-overlapping bin counts divided by duration.\n'
            'Raw spiking data is unfiltered by unit quality; inspect metadata before interpretation.\n'
        )
        print(f'Exported {nt} trials x {a.n_bins} bins x {nu} units to {path}')

if __name__=='__main__':main()
