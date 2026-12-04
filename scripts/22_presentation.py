"""Fit presentation analyses once, then regenerate figures from numerical outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
from project_neuro.presentation_analysis import OUT,RELEASE,fit_recording,pca_subspaces
from project_neuro.temporal_inputs import PILOTS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['pilot','fit','plot','all','smoke'])
    p.add_argument('--width',type=float,default=.6)
    p.add_argument('--step',type=float,default=.1)
    p.add_argument('--pre-start',type=float,default=-3.)
    p.add_argument('--draws',type=int,default=200)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    global OUT
    if a.stage=='smoke':
        import project_neuro.presentation_analysis as analysis
        OUT=OUT/'smoke'
        analysis.OUT=OUT
    for d in ['pca','dpca','tdr_static','tdr_temporal','evidence_accumulation','supplementary']:
        (OUT/d).mkdir(parents=True,exist_ok=True)
    if a.stage in ['pilot','fit','all','smoke']:
        import json
        (OUT/'configuration.json').write_text(json.dumps(vars(a),indent=2))
        keys=pd.read_csv(RELEASE/'validation/session_audit.csv').session.to_list()
        if a.stage in ['pilot','smoke']: keys=list(PILOTS[:1] if a.stage=='smoke' else PILOTS)
        with ProcessPoolExecutor(a.workers) as pool:
            for key in pool.map(fit_recording,[(k,a.width,a.step,10 if a.stage=='smoke' else a.draws,a.pre_start) for k in keys]):
                print(key,flush=True)
    if a.stage in ['plot','all']:
        pca_subspaces()
        from project_neuro.presentation_figures import publish
        publish()

if __name__=='__main__':main()
