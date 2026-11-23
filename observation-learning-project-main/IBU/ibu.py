"""IBU: evidence gain g, incongruency readout, and alpha/sigma decision rule."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, ndtr, ndtri

P_REWARD = 0.15
HAZARD = 0.05
KAPPA = 50.0
EPS = 1e-10
LATENT_LIMIT = float(np.log((1 - 1e-12) / 1e-12))
BOUNDS = [(np.log(.01), np.log(10.)), (.001, 1.), (.02, 20.), (None, None)]


@dataclass(frozen=True)
class IBUParameters:
    sigma: float = 1.2
    alpha: float = .6
    g: float = 1.0
    gamma: float = 0.0

    def theta(self):
        values = np.array([self.sigma, self.alpha, self.g, self.gamma], dtype=float)
        if not np.isfinite(values).all() or self.sigma <= 0:
            raise ValueError('Parameters must be finite and sigma must be positive')
        values[0] = np.log(self.sigma)
        for value, (low, high) in zip(values, BOUNDS):
            if (low is not None and value < low) or (high is not None and value > high):
                raise ValueError('Parameters outside the original IBU fitting bounds')
        return values

    @classmethod
    def from_theta(cls, theta):
        return cls(float(np.exp(theta[0])), *map(float, theta[1:]))


@dataclass
class IBUSequence:
    data: pd.DataFrame
    reset: np.ndarray
    actor: np.ndarray
    own: np.ndarray
    reward: np.ndarray
    polls: np.ndarray
    evidence_count: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    target_role: str


def prepare_sequence(trials, subject, role):
    """Keep the full subject chronology; select likelihood targets by role only.

    Supply complete observations, including final trials and both roles. If
    actual_switch_next is present, retain those original targets verbatim.
    """
    if role not in ('Actor', 'Observer'):
        raise ValueError('role must be Actor or Observer')
    required = ['source_file', 'subject', 'trial_num', 'role', 'actor_choice',
                'current_choice', 'reward', 'touched_polls']
    missing = set(required) - set(trials)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    data = trials.loc[trials.subject.eq(subject)].copy()
    data = data.sort_values(['source_file', 'trial_num'], kind='stable').reset_index(drop=True)
    if data.empty or data[required].isna().any().any():
        raise ValueError('Empty subject sequence or missing observations')
    if data.duplicated(['source_file', 'trial_num']).any():
        raise ValueError('Duplicate subject/session/trial')
    if not data.role.isin(['Actor', 'Observer']).all():
        raise ValueError('Unexpected role')
    for name in ('actor_choice', 'current_choice'):
        if not data[name].isin([-1, 1]).all():
            raise ValueError('Choices must be -1/+1')
    if not data.reward.isin([0, 1]).all():
        raise ValueError('reward must be 0/1')
    for name in ('trial_num', 'touched_polls'):
        values = data[name].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any() or not (values == np.floor(values)).all():
            raise ValueError(f'{name} must contain nonnegative finite integers')
    if 'hazard' in data and not np.allclose(data.hazard, HAZARD, rtol=0, atol=1e-12):
        raise ValueError('This IBU uses fixed hazard=0.05')
    if 'p_reward' in data and not np.allclose(data.p_reward, P_REWARD, rtol=0, atol=1e-12):
        raise ValueError('This IBU uses fixed p_reward=0.15')
    own = data.current_choice.to_numpy(float)
    reward = data.reward.to_numpy(float)
    reset = data.source_file.ne(data.source_file.shift()).to_numpy()
    counts = np.zeros(len(data), dtype=float)
    count = 0
    for i in range(len(data)):
        if reset[i] or own[i] != own[i - 1]:
            count = 0
        count = 0 if reward[i] else count + 1
        counts[i] = count
    # An IBU-named column can preserve explicitly supplied original counts.
    if 'ibu_evidence_count' in data:
        counts = data.ibu_evidence_count.to_numpy(float)
        if not np.isfinite(counts).all() or (counts < 0).any() or not (counts == np.floor(counts)).all():
            raise ValueError('ibu_evidence_count must contain nonnegative finite integers')
    if 'actual_switch_next' not in data:
        group = data.groupby('source_file', sort=False)
        following = group.current_choice.shift(-1)
        consecutive = group.trial_num.shift(-1).eq(data.trial_num + 1)
        data['actual_switch_next'] = np.where(consecutive, own != following, np.nan)
    y = data.actual_switch_next.to_numpy(float)
    if not np.isin(y[np.isfinite(y)], [0, 1]).all() or np.isinf(y).any():
        raise ValueError('actual_switch_next must be 0/1 or missing')
    mask = np.isfinite(y) & data.role.eq(role).to_numpy()
    return IBUSequence(data, reset, data.actor_choice.to_numpy(float), own, reward,
                       data.touched_polls.to_numpy(float), counts,
                       np.nan_to_num(y), mask, role)


def incongruency(actor_choice, own_choice, reward):
    """D_NR = 1 when Actor and focal choices differ AND reward is absent."""
    return ((np.asarray(actor_choice) != np.asarray(own_choice)) &
            (np.asarray(reward) == 0)).astype(float)


@njit(cache=True)
def _belief_recursion(reset, actor, reward, polls, g):
    """Posterior log odds and analytic derivative with respect to g."""
    n = len(actor)
    priors, posteriors, derivative = np.zeros(n), np.zeros(n), np.zeros(n)
    previous, previous_grad = 0., 0.
    for i in range(n):
        if reset[i]:
            prior, grad = 0., 0.
        else:
            p = 1. / (1. + math.exp(-previous))
            pm = HAZARD + (1. - 2. * HAZARD) * p
            prior = math.log(pm) - math.log1p(-pm)
            slope = (1. - 2. * HAZARD) * p * (1. - p) / (pm * (1. - pm))
            grad = slope * previous_grad
        evidence = actor[i] * KAPPA if reward[i] else actor[i] * polls[i] * np.log1p(-P_REWARD)
        value = prior + g * evidence
        grad += evidence
        if value <= -LATENT_LIMIT or value >= LATENT_LIMIT:
            value = min(max(value, -LATENT_LIMIT), LATENT_LIMIT)
            grad = 0.
        priors[i], posteriors[i], derivative[i] = prior, value, grad
        previous, previous_grad = value, grad
    return priors, posteriors, derivative


def belief_update(sequence, g):
    """Apply hazard, then add g times reward/nonreward log evidence."""
    if not np.isfinite(g) or g <= 0:
        raise ValueError('g must be positive and finite')
    prior, posterior, _ = _belief_recursion(sequence.reset, sequence.actor,
                                           sequence.reward, sequence.polls, g)
    return prior, posterior


def _readout_terms(posterior, sequence, parameters):
    q_raw = expit(-sequence.own * posterior)
    zq = ndtri(np.clip(q_raw, EPS, 1 - EPS))
    inverse_sd = 1. / (parameters.sigma * np.sqrt(np.maximum(sequence.evidence_count, 1)))
    d = incongruency(sequence.actor, sequence.own, sequence.reward)
    z = parameters.alpha * zq + (parameters.alpha - 1) * inverse_sd + parameters.gamma * d
    return z, q_raw, zq, inverse_sd, d


def switch_readout(posterior, sequence, parameters):
    """Gaussian alpha/sigma readout with additive gamma * D_NR."""
    parameters.theta()
    z, *_ = _readout_terms(posterior, sequence, parameters)
    return np.clip(ndtr(z), EPS, 1 - EPS)


def predict(sequence, parameters):
    """Replay one target-role model across ALL observations, including other roles."""
    parameters.theta()
    if sequence.target_role == 'Actor' and parameters.gamma != 0:
        raise ValueError('Actor models require gamma=0')
    prior, posterior = belief_update(sequence, parameters.g)
    result = sequence.data.copy()
    result['ibu_evidence_count'] = sequence.evidence_count
    result['incongruency_nr'] = incongruency(sequence.actor, sequence.own, sequence.reward)
    result['belief_prior'] = prior
    result['belief_post'] = posterior
    result['belief_update'] = posterior - prior
    result['switch_probability'] = switch_readout(posterior, sequence, parameters)
    result['target_role'] = sequence.target_role
    result['likelihood_target'] = sequence.mask
    return result


def objective(theta, sequence):
    """Stable masked NLL and gradient for [log(sigma), alpha, g, gamma]."""
    parameters = IBUParameters.from_theta(theta)
    _, posterior, derivative = _belief_recursion(sequence.reset, sequence.actor,
                                                sequence.reward, sequence.polls, parameters.g)
    z, q_raw, zq, inverse_sd, d = _readout_terms(posterior, sequence, parameters)
    y, take = sequence.target, sequence.mask
    logp, log1mp = log_ndtr(z), log_ndtr(-z)
    nll = -np.sum((y * logp + (1 - y) * log1mp)[take])
    logpdf = -.5 * z * z - .5 * np.log(2 * np.pi)
    dz = -y * np.exp(logpdf - logp) + (1 - y) * np.exp(logpdf - log1mp)
    dz[~take] = 0.
    dq_dl = -sequence.own * q_raw * (1 - q_raw)
    dq_dl[(q_raw <= EPS) | (q_raw >= 1 - EPS)] = 0.
    dzq_dq = np.exp(.5 * zq * zq + .5 * np.log(2 * np.pi))
    gradient = np.array([
        np.sum(dz * (1 - parameters.alpha) * inverse_sd),
        np.sum(dz * (zq + inverse_sd)),
        np.sum(dz * parameters.alpha * dzq_dq * dq_dl * derivative),
        np.sum(dz * d)])
    return float(nll), gradient


def fit(sequence, n_starts=8, seed=42, initial=None):
    """Independent target-role MLE. Actor: sigma/alpha/g; Observer: + gamma."""
    if not sequence.mask.any() or n_starts < 1:
        raise ValueError('Need likelihood targets and at least one optimization start')
    initial = initial or IBUParameters()
    if sequence.target_role == 'Actor' and initial.gamma != 0:
        raise ValueError('Actor initial gamma must be zero')
    free = np.array([0, 1, 2] if sequence.target_role == 'Actor' else [0, 1, 2, 3])
    rng = np.random.default_rng(seed)
    starts = [initial.theta()]
    for _ in range(n_starts - 1):
        theta = initial.theta()
        theta += rng.normal(0, [.2, .15, .4, .5])
        for j, (low, high) in enumerate(BOUNDS):
            theta[j] = np.clip(theta[j], -np.inf if low is None else low,
                               np.inf if high is None else high)
        starts.append(theta)

    def evaluate(x):
        theta = np.zeros(4)
        theta[free] = x
        loss, gradient = objective(theta, sequence)
        return loss, gradient[free]

    diagnostics, accepted = [], []
    for i, theta in enumerate(starts):
        opt = minimize(evaluate, theta[free], method='L-BFGS-B', jac=True,
                       bounds=[BOUNDS[j] for j in free],
                       options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-6, 'maxls': 60})
        projected = opt.jac.copy()
        for j, index in enumerate(free):
            low, high = BOUNDS[index]
            if low is not None and opt.x[j] <= low + 1e-7 and projected[j] > 0:
                projected[j] = 0.
            if high is not None and opt.x[j] >= high - 1e-7 and projected[j] < 0:
                projected[j] = 0.
        ok = bool(np.isfinite(opt.fun) and (opt.success or np.max(np.abs(projected)) < 1e-3))
        diagnostics.append(dict(start=i, nll=float(opt.fun), accepted=ok,
                                iterations=int(opt.nit), message=str(opt.message)))
        if ok:
            accepted.append(opt)
    if not accepted:
        raise RuntimeError('No optimization start converged')
    best = min(accepted, key=lambda item: item.fun)
    if min(row['nll'] for row in diagnostics) < best.fun - 1e-4:
        raise RuntimeError('An unconverged fit beats the accepted optimum')
    if best.fun > min(evaluate(theta[free])[0] for theta in starts) + 1e-4:
        raise RuntimeError('Fit worsened the initial likelihood')
    theta = np.zeros(4)
    theta[free] = best.x
    return IBUParameters.from_theta(theta), float(best.fun), diagnostics
