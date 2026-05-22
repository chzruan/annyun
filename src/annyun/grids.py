"""Grid validation utilities."""

import warnings
import numpy as np


def is_log_spaced(a, rtol=1e-6):
    """True if `a` is positive and uniformly spaced in log."""
    a = np.asarray(a, dtype=float)
    if a.size < 3 or np.any(a <= 0):
        return False
    d = np.diff(np.log(a))
    return np.allclose(d, d[0], rtol=rtol)


def validate_grids(*, logM, r, k=None):
    """Validate user-provided grids; raise ValueError on hard errors, warn on soft ones."""
    logM = np.asarray(logM)
    r = np.asarray(r)
    if logM.ndim != 1 or logM.size < 2:
        raise ValueError("logM must be a 1D array with at least 2 entries")
    if np.any(np.diff(logM) <= 0):
        raise ValueError("logM must be strictly increasing")
    if r.ndim != 1 or r.size < 2:
        raise ValueError("r must be a 1D array with at least 2 entries")
    if np.any(r <= 0):
        raise ValueError("r entries must be strictly positive")
    if not is_log_spaced(r):
        warnings.warn(
            "r is not log-spaced; mcfit expects log spacing — accuracy may degrade",
            UserWarning,
            stacklevel=2,
        )
    if k is not None:
        k = np.asarray(k)
        if k.ndim != 1 or k.size < 2:
            raise ValueError("k must be a 1D array with at least 2 entries")
        if np.any(k <= 0):
            raise ValueError("k entries must be strictly positive")
        if not is_log_spaced(k):
            warnings.warn(
                "k is not log-spaced; mcfit expects log spacing — accuracy may degrade",
                UserWarning,
                stacklevel=2,
            )
