"""Published OLS TDR coefficient geometry, independent of PCA/dPCA components."""
from dataclasses import dataclass

import numpy as np


AXES = ("actor_outcome", "observer_outcome", "switch_evidence")
PAIRS = ((0, 1), (0, 2), (1, 2))


def positive_qr(coefficients):
    b = np.asarray(coefficients, float)
    if b.ndim != 2 or b.shape[0] < b.shape[1] or not np.isfinite(b).all() or np.linalg.matrix_rank(b) < b.shape[1]:
        raise ValueError("Nondegenerate finite coefficient columns required for QR")
    q, r = np.linalg.qr(b, mode="reduced")
    signs = np.where(np.diag(r) >= 0, 1., -1.)
    return q * signs, signs[:, None] * r


def vector_angle(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Comparable finite vectors required")
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if scale <= 1e-14:
        raise ValueError("Angle undefined for a zero/near-zero axis")
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / scale, -1., 1.))))


def gram_embedding(axes):
    """Three display vectors preserving signed dot products/angles exactly."""
    v = np.asarray(axes, float)
    gram = v.T @ v
    values, vectors = np.linalg.eigh(gram)
    return np.sqrt(np.clip(values, 0, None))[:, None] * vectors.T


def weighted_regression(response, target, choice=None, nuisance=None, weights=None):
    y, t = np.asarray(response, float), np.asarray(target, float)
    if y.ndim != 2 or t.shape != (len(y),):
        raise ValueError("Expected trial x neuron response and one target per trial")
    columns = [t]
    if choice is not None:
        columns.append(np.asarray(choice, float))
    if nuisance is not None:
        n = np.asarray(nuisance, float)
        if n.ndim != 2 or len(n) != len(y):
            raise ValueError("Nuisance rows must match")
        columns.extend(n.T)
    columns.append(np.ones(len(y)))
    x = np.column_stack(columns)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Never replace missing neural activity/targets with zeros")
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Regression design is rank deficient")
    coef = np.linalg.lstsq(x * np.sqrt(w[:, None]), y * np.sqrt(w[:, None]), rcond=None)[0].T
    qr_columns = coef[:, :2] if choice is not None else coef[:, :1]
    q, r = positive_qr(qr_columns)
    return {"coefficients": coef, "q": q, "r": r, "axis": q[:, 0],
            "design_condition_number": float(np.linalg.cond(x)), "n_trials": len(y)}


def cell_counts(target, choice, levels):
    return {(float(t), float(c)): int(np.sum((target == t) & (choice == c))) for t in levels for c in (-1, 1)}


def balancing_weights(target, choice):
    cells = np.column_stack([target, choice])
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return 1 / counts[inverse]


@dataclass
class TDRModel:
    mean: np.ndarray
    scale: np.ndarray
    axes: np.ndarray
    regressions: dict
    choice_column: str
    scaling: str

    def project(self, counts):
        x = np.asarray(counts, float)
        if x.shape[-1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("Finite matched neural counts required")
        return ((x - self.mean) / self.scale) @ self.axes

    def angles(self):
        return {f"{AXES[a]}__{AXES[b]}": vector_angle(self.axes[:, a], self.axes[:, b]) for a, b in PAIRS}


def fit_tdr(counts, behavior, scaling="zscore", choice_column="choice_actor", balanced=False,
            nuisance_columns=(), omit_choice=False):
    x = np.asarray(counts, float)
    if x.ndim != 2 or len(behavior) != len(x) or not np.isfinite(x).all():
        raise ValueError("Complete simultaneous counts and matching behavioral rows required")
    mean, sd = x.mean(0), x.std(0, ddof=0)
    if scaling not in ("zscore", "center_only") or np.any(sd <= 1e-12):
        raise ValueError("Invalid scaling or constant neural feature")
    scale = sd if scaling == "zscore" else np.ones(x.shape[1])
    z = (x - mean) / scale
    choice = behavior[choice_column].to_numpy(float)
    if not np.isin(choice, [-1, 1]).all():
        raise ValueError("Unverified left/right codes")
    regs = {}
    for axis in AXES:
        if axis == "switch_evidence":
            target = behavior.N_preswitch.to_numpy(float)
            mask = np.isfinite(target)
            levels, minimum = (-3, -2, -1), 10
        else:
            player = 1 if axis == "actor_outcome" else 0
            target = behavior.I_unrewarded.to_numpy(float)
            mask = behavior.player.to_numpy() == player
            levels, minimum = (0, 1), 5
        cc = cell_counts(target[mask], choice[mask], levels)
        if min(cc.values()) <= minimum:
            raise ValueError(f"{axis}: insufficient cell counts (> {minimum} required): {cc}")
        nuisance = None
        stats = {}
        if nuisance_columns:
            values = behavior.loc[mask, list(nuisance_columns)].to_numpy(float)
            nm, ns = values.mean(0), values.std(0)
            if (ns <= 1e-12).any():
                raise ValueError("Constant nuisance predictor")
            nuisance = (values - nm) / ns
            stats = {"nuisance_mean": nm, "nuisance_scale": ns}
        w = balancing_weights(target[mask], choice[mask]) if balanced else None
        reg = weighted_regression(z[mask], target[mask], None if omit_choice else choice[mask], nuisance, w)
        regs[axis] = {**reg, **stats, "training_mask": mask, "cell_counts": cc}
    axes = np.column_stack([regs[a]["axis"] for a in AXES])
    return TDRModel(mean, scale, axes, regs, choice_column, scaling)
