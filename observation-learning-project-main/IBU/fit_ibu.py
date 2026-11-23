"""Fit IBU independently by subject and target role, retaining complete history."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import pandas as pd

from ibu import HAZARD, KAPPA, P_REWARD, fit, predict, prepare_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--n-starts', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Use an empty output directory')
    if args.n_starts < 1:
        parser.error('--n-starts must be positive')
    trials = pd.read_csv(args.trials)
    if 'subject' not in trials or trials.subject.isna().any():
        parser.error('Input requires a complete subject column')
    predictions, parameters, attempts = [], [], []
    for subject in sorted(trials.subject.unique()):
        for role in ('Actor', 'Observer'):
            sequence = prepare_sequence(trials, subject, role)
            params, nll, diagnostics = fit(sequence, args.n_starts, args.seed)
            result = predict(sequence, params)
            # Each row comes from its own independently fitted target-role model.
            predictions.append(result.loc[result.role.eq(role)])
            parameters.append(dict(subject=subject, role=role, **asdict(params),
                                   nll=nll, n_targets=int(sequence.mask.sum()),
                                   n_parameters=3 if role == 'Actor' else 4))
            attempts.extend(dict(subject=subject, role=role, **row) for row in diagnostics)
            print(f'{subject}/{role}: N={sequence.mask.sum()}, NLL={nll:.6f}', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions).sort_values(['subject', 'source_file', 'trial_num']).to_csv(
        args.out / 'ibu_predictions.csv', index=False)
    pd.DataFrame(parameters).to_csv(args.out / 'ibu_parameters.csv', index=False)
    pd.DataFrame(attempts).to_csv(args.out / 'ibu_optimization.csv', index=False)
    info = dict(model='IBU', fixed_parameters=dict(bias=0., kappa=KAPPA,
                p_reward=P_REWARD, hazard=HAZARD), n_starts=args.n_starts, seed=args.seed,
                evaluation='In-sample MLE; no cross-validation',
                role_fitting='Independent models; complete subject chronology for each model')
    (args.out / 'ibu_run_info.json').write_text(json.dumps(info, indent=2) + '\n')


if __name__ == '__main__':
    main()
