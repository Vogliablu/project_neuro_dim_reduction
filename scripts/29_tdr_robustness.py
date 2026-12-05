"""Fit forward logistic readouts or regenerate figures from saved statistics."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
import hashlib
import json
from project_neuro.tdr_robustness import OUT,RELEASE,run_recording,geometry_analysis


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','plot','all'])
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    sources=[p for directory in ['tdr','multisession','validation'] for p in (RELEASE/directory).rglob('*') if p.is_file()]
    before={str(p.relative_to(RELEASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    geometry_analysis()
    if a.stage in ['fit','all']:
        keys=pd.read_csv(RELEASE/'tdr/session_results.csv').query("population=='good_mua'").session.to_list()
        results=[]
        with ProcessPoolExecutor(a.workers) as pool:
            for result in pool.map(run_recording,keys):
                results.append(result);print(result['session'],result['eligible'],flush=True)
        pd.DataFrame(results).to_csv(OUT/'prediction_results.csv',index=False)
    if a.stage in ['plot','all']:
        from project_neuro.tdr_robustness_figures import publish
        publish()
    after={str(p.relative_to(RELEASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    assert before==after,'A released source artifact changed'
    (OUT/'source_artifacts.json').write_text(json.dumps(dict(unchanged=True,sha256=before),indent=2))


if __name__=='__main__':main()
