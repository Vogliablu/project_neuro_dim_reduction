"""Stage the corrected cohort. Each method needs an independently validated pilot."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project_neuro.corrected_audit import OUT, audit_all
from project_neuro.corrected_models import fit_one
from project_neuro.population_data import PILOTS

METHODS = ('pca','dpca','tdr')


def run(sessions, methods, workers):
    with threadpool_limits(limits=1), ProcessPoolExecutor(workers) as pool:
        table = []
        for rows in pool.map(fit_one, [(s, methods) for s in sessions]):
            print(rows[0]['session'], [(r['method'], r['population'], r['reason']) for r in rows if r['reason']], flush=True)
            table.extend(rows)
    return pd.DataFrame(table)


def pilot_checks(pilot):
    checks = []
    for session in PILOTS:
        for method in METHODS:
            status = pilot[(pilot.session == session) & (pilot.method == method)]
            # Good+MUA is the fixed primary population. Check every model that passed its QC.
            excluded = status[status.status == 'excluded']
            # An identified zero-variance training unit is a resolved local exclusion.
            passed = all(str(reason).startswith('Constant training unit IDs') for reason in excluded.reason)
            local = '; '.join(f'{r.population}: {r.reason}' for r in excluded.itertuples())
            for row in status[status.status == 'eligible'].itertuples():
                folder = OUT/method/session/row.population
                with np.load(folder/'model.npz') as m:
                    passed &= len(np.unique(m['rows'])) == row.n_trials and len(np.unique(m['units'])) == row.n_units
                    if method == 'pca':
                        passed &= np.allclose(m['components'] @ m['components'].T, np.eye(row.n_units))
                        passed &= np.isclose(pd.read_csv(folder/'spectrum.csv').variance_fraction.sum(),1)
                    elif method == 'dpca':
                        folds = pd.read_csv(folder/'folds.csv')
                        passed &= sum(~folds.balanced) == 5 and np.isfinite(folds.template_r2).all()
                        passed &= np.isclose(pd.read_csv(folder/'variance.csv').target_variance_fraction.sum(),1)
                    else:
                        passed &= np.allclose(m['axes'].T @ m['axes'], m['display'].T @ m['display'])
                        a = pd.read_csv(folder/'angles.csv')
                        passed &= np.allclose(a.delta_degrees, a.observer_outcome__switch_evidence - a.actor_outcome__switch_evidence)
                        passed &= bool((a.loc[a.variant == 'primary','n_valid'] > 0).all())
            checks.append(dict(session=session, method=method, passed=bool(passed), local_exclusions=local, fitted_populations=len(status)-len(excluded)))
    return pd.DataFrame(checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['audit','pilot','cohort','report'])
    p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    if args.stage == 'audit':
        audit_all(args.workers)
        return
    audit = pd.read_csv(OUT/'validation/session_audit.csv')
    if args.stage == 'pilot':
        pilot = run(PILOTS, METHODS, args.workers)
        pilot.to_csv(OUT/'pilot_eligibility.csv',index=False)
        pilot_checks(pilot).to_csv(OUT/'pilot_checks.csv', index=False)
    elif args.stage == 'cohort':
        pilot = pd.read_csv(OUT/'pilot_eligibility.csv')
        checks = pilot_checks(pilot).groupby('method')
        gate = checks.passed.all() & (checks.fitted_populations.sum() > 0)
        others = audit.loc[~audit.session.isin(PILOTS),'session']
        result = run(others, list(gate[gate].index), args.workers) if gate.any() else pd.DataFrame()
        held = [dict(session=s, subject=audit.set_index('session').loc[s,'subject'], method=m,
                     population=pop, status='excluded',reason='Pilot validation did not pass')
                for m in gate[~gate].index for s in others for pop in ('good','good_mua')]
        pd.concat([pilot,result,pd.DataFrame(held)],ignore_index=True).to_csv(OUT/'session_eligibility.csv',index=False)
    else:
        from project_neuro.corrected_report import publish
        publish()


if __name__ == '__main__':
    main()
