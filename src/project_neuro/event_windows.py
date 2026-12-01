"""Event-window support and clock diagnostics for the 47-session collection."""

from datetime import datetime

import numpy as np

from .binned_session import CLOCK_ATOL_S


def reference_seconds(values, reference):
    """Diagnostic conversion of candidate Unix times using the declared timezone."""
    epoch = datetime.fromisoformat(reference)
    if epoch.utcoffset() is None:
        raise ValueError("Reference epoch needs an explicit timezone")
    return np.asarray(values) - epoch.timestamp()


def bound_summary(values, bound, *, lower):
    """Positive difference means outside the bound. Missing bounds stay unknown."""
    delta = np.asarray(bound) - values if lower else values - np.asarray(bound)
    known = delta[np.isfinite(delta)]
    quantiles = np.quantile(known, [0, .05, .5, .95, 1]) if known.size else [np.nan] * 5
    return dict(known=len(known), missing=len(delta)-len(known),
                violated=int(np.sum(known > CLOCK_ATOL_S)),
                **dict(zip(("min_s", "p05_s", "median_s", "p95_s", "max_s"), quantiles)))


def raw_window_counts(trains, anchors, edges):
    """Return trial × disjoint bin × unit counts using half-open physical windows."""
    anchors, edges = np.asarray(anchors), np.asarray(edges)
    if (anchors.ndim != 1 or edges.ndim != 1 or len(edges) < 2 or not np.isfinite(anchors).all()
            or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)):
        raise ValueError("Expected finite trial timestamps and increasing relative edges")
    absolute_edges = anchors[:, None] + edges
    return np.stack([np.diff(np.searchsorted(train, absolute_edges), axis=1)
                     for train in trains], axis=-1)


def check_split(train, test, starts, ends):
    """Reject shared trial IDs or any intersection of half-open physical supports."""
    if np.intersect1d(train, test).size:
        raise ValueError("Shared trial across folds")
    order = train[np.argsort(starts[train])]
    prior = np.searchsorted(starts[order], ends[test], side="left") - 1
    used = prior >= 0
    if np.any(np.maximum.accumulate(ends[order])[prior[used]] > starts[test][used]):
        raise ValueError("Overlapping recording times across folds")
