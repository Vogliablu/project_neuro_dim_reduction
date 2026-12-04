"""Run the temporal extension without writing to either source dataset or earlier release."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project_neuro.temporal_inputs import OUT, RELEASE, PILOTS, extract
from project_neuro.temporal_fit import estimate, verify_saved_reference


def postfeedback(key):
    extract(key)
    return estimate(key)


def check_pilot():
    records=[]
    for key in PILOTS:
        d=OUT/'sessions'/key
        e=pd.read_csv(d/'eligibility.csv')
        rep=pd.read_csv(d/'replication.csv')
        a=pd.read_csv(d/'angles.csv')
        assert len(e)==18 and set(rep.population)=={'good','good_mua'} and rep.max_angle_error.max()<1e-8
        assert e.query("window==0").eligible.all() and set(a.window)==set(range(9))
        assert np.allclose(a.delta,a.observer_se-a.actor_se)
        assert ((a.valid_draws>0)&(a.valid_draws<=a.attempted)).all()
        actual=[verify_saved_reference(key,p) for p in rep.population]
        records.append(dict(session=key,window_fits=len(a),first_window_max_error_deg=max(v['temporal_angle_error_deg'] for v in actual),
                            min_bootstrap_valid=a.valid_draws.min(),max_bootstrap_valid=a.valid_draws.max()))
    pd.DataFrame(records).to_csv(OUT/'pilot_checks.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['pilot','cohort','choice_pilot','prechoice','report'])
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    keys=pd.read_csv(RELEASE/'validation/session_audit.csv').session.to_list()
    if args.stage=='report':
        from project_neuro.temporal_report import publish
        publish(keys)
        return
    func=postfeedback
    if args.stage=='pilot':
        keys=PILOTS
    elif args.stage=='cohort':
        check_pilot()
        keys=[s for s in keys if s not in PILOTS]
    else:
        from project_neuro.temporal_choice import assess_choice
        func=assess_choice
        if args.stage=='choice_pilot':
            keys=PILOTS
        else:
            for key in PILOTS:
                path=OUT/'sessions'/key/'choice_status.csv'
                if not path.exists():
                    raise ValueError('Run choice_pilot before extending the feasibility audit')
            keys=[s for s in keys if s not in PILOTS]
    with threadpool_limits(limits=1),ProcessPoolExecutor(args.workers) as pool:
        for session in pool.map(func,keys):
            print(args.stage,session,flush=True)
    if args.stage=='pilot':
        check_pilot()


if __name__=='__main__':
    main()
