"""Finite-data PCA with one shared neuron normalization across epochs.

Observations are simultaneous population vectors; columns are neural features.
These descriptive transforms do not establish differences between conditions.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


def participation_ratio(eigenvalues):
    """Effective covariance dimension: (sum(lambda))**2 / sum(lambda**2).

    This is descriptive dimensionality of the fitted covariance, not a count
    of task variables or a bias-corrected estimate of latent signal dimension.
    """
    values = np.asarray(eigenvalues, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("Expected a finite nonnegative spectrum with positive total variance")
    weights = values / values.sum()
    return float(1 / np.sum(weights ** 2))


def counts_to_hz(counts, bin_width_seconds):
    """Convert verified counts; preserve NaNs and reject invalid finite values."""
    x = np.asarray(counts, dtype=float)
    if not np.isfinite(bin_width_seconds) or bin_width_seconds <= 0:
        raise ValueError("Bin duration must be finite and positive")
    finite = x[np.isfinite(x)]
    if np.isinf(x).any() or (finite < 0).any() or not np.allclose(finite, np.round(finite), atol=1e-10, rtol=0):
        raise ValueError("Expected nonnegative integer counts or NaNs")
    return x / bin_width_seconds


@dataclass
class PopulationPCA:
    """Store training-only mean/SD and PCA center; reuse unchanged on projection."""
    mean_hz: np.ndarray
    scale_hz: np.ndarray
    model: PCA
    normalization: str

    @classmethod
    def fit(cls, observations, normalization="zscore"):
        x = np.asarray(observations, dtype=float)
        if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
            raise ValueError("PCA requires finite [observation, neuron] data with >=2 of each")
        sd = x.std(axis=0, ddof=0)
        if (sd <= 1e-12).any():
            raise ValueError("Remove and report constant neurons before PCA")
        if normalization not in {"zscore", "center"}:
            raise ValueError("normalization must be zscore or center")
        scale = sd if normalization == "zscore" else np.ones(x.shape[1])
        mean = x.mean(axis=0)
        model = PCA(svd_solver="full").fit((x - mean) / scale)
        return cls(mean, scale, model, normalization)

    def transform(self, activity):
        x = np.asarray(activity, dtype=float)
        if x.ndim < 2 or x.shape[-1] != len(self.mean_hz) or not np.isfinite(x).all():
            raise ValueError("Projection requires finite activity with the fitted neuron count")
        shape = x.shape[:-1] + (self.model.n_components_,)
        return self.model.transform(((x - self.mean_hz) / self.scale_hz).reshape(-1, x.shape[-1])).reshape(shape)

    def inverse_transform(self, scores):
        z = np.asarray(scores, dtype=float)
        if z.ndim < 2 or not np.isfinite(z).all() or z.shape[-1] != self.model.n_components_:
            raise ValueError("Invalid component scores")
        shape = z.shape[:-1] + (len(self.mean_hz),)
        return (self.model.inverse_transform(z.reshape(-1, z.shape[-1])) * self.scale_hz + self.mean_hz).reshape(shape)
