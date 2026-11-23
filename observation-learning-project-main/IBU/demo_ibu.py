"""Synthetic IBU example; these parameters are illustrative, not fitted."""
import numpy as np
import pandas as pd

from ibu import IBUParameters, predict, prepare_sequence


def synthetic_trials(n=80):
    rng = np.random.default_rng(125)
    parts = []
    for session in ('first', 'second'):
        actor = rng.choice([-1, 1], n)
        own = rng.choice([-1, 1], n)
        role = np.where(rng.integers(0, 2, n) == 0, 'Actor', 'Observer')
        own[role == 'Actor'] = actor[role == 'Actor']
        parts.append(pd.DataFrame(dict(source_file=session, subject='example',
            trial_num=np.arange(1, n + 1), role=role, actor_choice=actor,
            current_choice=own, reward=rng.binomial(1, .35, n),
            touched_polls=rng.integers(1, 13, n))))
    return pd.concat(parts, ignore_index=True)


if __name__ == '__main__':
    trials = synthetic_trials(8)
    seq = prepare_sequence(trials, 'example', 'Observer')
    result = predict(seq, IBUParameters(sigma=1.2, alpha=.6, g=.8, gamma=.2))
    print('Synthetic observations and illustrative parameters; not fitted results.')
    print(result[['source_file', 'trial_num', 'role', 'incongruency_nr',
                  'belief_prior', 'belief_post', 'belief_update', 'switch_probability']].to_string(index=False))
