#!/usr/bin/env python3
"""Create a clearly-labelled synthetic group-format dataset for testing only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default='data/synthetic')
    args=ap.parse_args()
    path=Path(args.out);path.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2026)
    n,nt,p=320,65,30
    role=rng.choice(['actor','observer'],size=n)
    reward=rng.choice([0,1],size=n,p=[.65,.35])
    choice=np.zeros(n,int)
    s=1
    for t in range(n):
        if t and rng.uniform()<.16:s=1-s
        choice[t]=s
    # Columns 0,1,2 are separated, while others have mixed selectivity.
    ts=-2.95+np.arange(nt)*.1
    ev=1/(1+np.exp(-10*(ts-.05)))
    ar=np.where(role=='actor',1.,-1.)
    outcome=1-reward
    preswitch=np.full(n,-3.,float)
    switched=np.where(choice[1:]!=choice[:-1])[0]
    for i in range(n):
        future=switched[switched>=i]
        if len(future):preswitch[i]=-min(future[0]-i+1,3)
    x=rng.normal(0,.6,size=(n,nt,p))
    e=ev[None,:,None]
    x += e*(np.where(role=='actor',1.,0.)[:,None,None]*outcome[:,None,None]*np.eye(1,p,0).reshape(1,1,p)*2.0)
    x += e*(np.where(role=='observer',1.,0.)[:,None,None]*outcome[:,None,None]*np.eye(1,p,1).reshape(1,1,p)*2.0)
    x += e*(preswitch[:,None,None]+3)*np.eye(1,p,2).reshape(1,1,p)*.65
    x += e*ar[:,None,None]*np.eye(1,p,3).reshape(1,1,p)*.8
    # Shared non-selective temporal modulation
    x += np.sin(ts[None,:,None]*3)*np.linspace(.2,1.0,p)[None,None,:]*.7
    np.save(path/'feedback.npy',x.astype('float32'))
    t=pd.DataFrame({'neural_index':np.arange(n),'subject':'M1','session_id':'DEMO',
                    'trial':np.arange(1,n+1),'role':role,'reward':reward,
                    'choice':np.where(choice==1,'right','left')})
    t.to_csv(path/'trials.csv',index=False)
    print('Created SYNTHETIC test data:',path.resolve())


if __name__=='__main__':main()
