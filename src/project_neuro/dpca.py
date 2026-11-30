"""Canonical ridge reduced-rank dPCA (Kobak/Brendel et al., 2016).

Matches the augmented-data solution in the pinned official Python source:
min_{F,D; F.T F=I} ||X_phi-F D X||_F^2 + gamma ||D||_F^2,
gamma = (regularizer * ||X||_F^2)^2. Each marginal has its own encoder and
decoder; axes from different marginalizations are generally NOT orthogonal.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


FACTORS = ("role", "outcome", "time")
MARGINALS = tuple("_".join(s) for n in range(1, 4) for s in combinations(FACTORS, n))


def marginalize(tensor):
    """Equal-cell-weight functional ANOVA, dense arrays including grand mean.

    Input: neuron x role x outcome x time. All 2^3 subsets reconstruct input
    exactly, and their squared norms add because factorial axes are balanced.
    Equal means over cells do not assume equal numbers of contributing trials.
    """
    x = np.asarray(tensor, float)
    if x.ndim != 4 or x.shape[1:3] != (2, 2) or not np.isfinite(x).all():
        raise ValueError("Expected finite [neuron,2 roles,2 outcomes,time] tensor")
    effects = {}
    for n in range(4):
        for subset in combinations(range(3), n):
            axes = tuple(a + 1 for a in range(3) if a not in subset)
            effect = x.mean(axis=axes, keepdims=True) if axes else x.copy()
            for lower, value in effects.items():
                if set(lower).issubset(subset):
                    effect = effect - value
            effects[subset] = effect
    return {("_".join(FACTORS[a] for a in key) if key else "grand"):
            np.broadcast_to(value, x.shape).copy() for key, value in effects.items()}


def condition_tensor(rates, labels):
    """Trial x time x neuron -> neuron x role x outcome x time.

    Role index 0=actor (player 1), 1=observer (player 0).
    Outcome index 0=rewarded (reward 1), 1=unrewarded (reward 0).
    Original labels are never shifted. Every cell must contain complete trials.
    """
    x, y = np.asarray(rates, float), np.asarray(labels)
    if x.ndim != 3 or y.shape != (len(x), 2) or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Complete rates and verified binary trial labels required")
    tensor = np.empty((x.shape[2], 2, 2, x.shape[1]))
    counts = np.empty((2, 2), int)
    for r, player in enumerate((1, 0)):
        for o, reward in enumerate((1, 0)):
            mask = (y[:, 0] == player) & (y[:, 1] == reward)
            counts[r, o] = mask.sum()
            if not mask.any():
                raise ValueError("Empty role x outcome cell")
            tensor[:, r, o] = x[mask].mean(0).T
    return tensor, counts


@dataclass
class TrialNormalizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, rates):
        x = np.asarray(rates, float)
        if x.ndim != 3 or not np.isfinite(x).all():
            raise ValueError("Normalizer requires finite trial x time x neuron rates")
        mean, sd = x.mean((0, 1)), x.std((0, 1), ddof=0)
        if np.any(sd <= 1e-12):
            raise ValueError("Constant training feature: do not silently change population")
        return cls(mean, sd)

    def transform(self, rates):
        x = np.asarray(rates, float)
        if x.shape[-1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("Invalid projection data")
        return (x - self.mean) / self.scale


@dataclass
class DemixedPCA:
    regularizer: float = .01
    n_components: int = 2

    def fit(self, tensor):
        x = np.asarray(tensor, float)
        marginalize(x)  # validate before reshape
        if not np.isfinite(self.regularizer) or self.regularizer < 0 or self.n_components < 1:
            raise ValueError("Invalid regularization/rank")
        self.shape_ = x.shape
        self.center_ = x.mean((1, 2, 3), keepdims=True)
        xc = x - self.center_
        xx = xc.reshape(x.shape[0], -1)
        self.total_variance_ = float(np.sum(xx ** 2))
        if self.total_variance_ <= 1e-20:
            raise ValueError("No centered condition-mean variance")
        self.gamma_ = (self.regularizer * self.total_variance_) ** 2
        gram = xx @ xx.T + self.gamma_ * np.eye(len(xx))
        inverse = np.linalg.pinv(gram, rcond=1e-12, hermitian=True)
        self.encoders_, self.decoders_, self.ranks_ = {}, {}, {}
        for name, target in marginalize(xc).items():
            if name == "grand":
                continue
            yy = target.reshape(len(xx), -1)
            regression = yy @ xx.T @ inverse
            # Equivalent to SVD(C @ [X, sqrt(gamma)*I]), i.e. canonical
            # regularized reduced-rank regression, NOT PCA of X_phi itself.
            eigenvalues, eigenvectors = np.linalg.eigh(regression @ gram @ regression.T)
            rank_bound = (x.shape[3] - 1) if "time" in name else 1
            k = min(self.n_components, rank_bound, len(xx))
            f = eigenvectors[:, np.argsort(eigenvalues)[::-1][:k]]
            d = f.T @ regression
            for j in range(k):
                sign = 1 if f[np.argmax(np.abs(f[:, j])), j] >= 0 else -1
                f[:, j] *= sign
                d[j] *= sign
            self.encoders_[name], self.decoders_[name], self.ranks_[name] = f, d, k
        return self

    def centered(self, tensor):
        x = np.asarray(tensor, float)
        if x.shape != self.shape_ or not np.isfinite(x).all():
            raise ValueError("Projection tensor must match fitted neuron/factor/time dimensions")
        return x - self.center_

    def transform(self, tensor):
        xc = self.centered(tensor)
        xx = xc.reshape(xc.shape[0], -1)
        return {m: (d @ xx).reshape((len(d),) + xc.shape[1:]) for m, d in self.decoders_.items()}

    def reconstruct_marginals(self, tensor):
        scores = self.transform(tensor)
        return {m: (self.encoders_[m] @ z.reshape(z.shape[0], -1)).reshape(self.shape_)
                for m, z in scores.items()}

    def reconstruct(self, tensor):
        return self.center_ + sum(self.reconstruct_marginals(tensor).values())

    def diagnostics(self, tensor):
        xc = self.centered(tensor)
        targets = marginalize(xc)
        predictions = self.reconstruct_marginals(tensor)
        denom = float(np.sum((xc - targets["grand"]) ** 2))
        rows = []
        for name, pred in predictions.items():
            target = targets[name]
            energy = float(np.sum(target ** 2))
            error = float(np.sum((target - pred) ** 2))
            rows.append({"marginalization": name, "target_variance": energy,
                         "target_variance_fraction": energy / denom,
                         "reconstruction_sse": error,
                         "target_reconstruction_r2": 1 - error / energy if energy > 1e-20 else np.nan,
                         "reconstruction_energy_fraction": float(np.sum(pred ** 2) / denom)})
        scores = self.transform(tensor)
        component_rows = []
        for name, z in scores.items():
            zm = marginalize(z)
            for j in range(len(z)):
                total = float(np.sum((z[j] - zm["grand"][j]) ** 2))
                neural_component = self.encoders_[name][:, j, None] * z[j].reshape(1, -1)
                gain = float((np.sum(xc ** 2) - np.sum((xc.reshape(xc.shape[0], -1) - neural_component) ** 2)) / denom)
                for factor in MARGINALS:
                    component_rows.append({"target_marginalization": name, "component": j + 1,
                                           "source_marginalization": factor,
                                           "score_variance_fraction": float(np.sum(zm[factor][j] ** 2) / total) if total > 1e-20 else np.nan,
                                           "single_component_full_variance_reduction": gain})
        return rows, component_rows
