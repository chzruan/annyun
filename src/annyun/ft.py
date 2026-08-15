"""mcfit-based Hankel transforms (real-space 2PCF <-> Fourier power spectrum)."""

import warnings
from functools import lru_cache

import numpy as np
from mcfit import xi2P, P2xi


@lru_cache(maxsize=16)
def _build_transform(kind, shape, data):
    """Construct (and reuse) an mcfit transform for one grid.

    The transform precomputes coefficients from the grid alone, so rebuilding
    it for every call is pure setup cost -- and ``paired_k_from_r`` is called
    once per regrid, which happens per component per evaluation.
    """
    grid = np.frombuffer(data, dtype=float).reshape(shape).copy()
    factory = xi2P if kind == "xi2P" else P2xi
    return factory(grid, l=0, lowring=True)


def _transform(kind, grid):
    array = np.ascontiguousarray(np.asarray(grid, dtype=float))
    return _build_transform(kind, array.shape, array.tobytes())


def paired_k_from_r(r):
    """Return mcfit's paired log-spaced k grid for a given log-spaced r."""
    return np.asarray(_transform("xi2P", r).y)


def paired_r_from_k(k):
    """Return mcfit's paired log-spaced r grid for a given log-spaced k."""
    return np.asarray(_transform("P2xi", k).y)


def _move_axis_to_last(a, axis):
    """Move `axis` to the last position; return (moved, perm) so we can undo."""
    a = np.asarray(a)
    ndim = a.ndim
    if axis < 0:
        axis = ndim + axis
    perm = [i for i in range(ndim) if i != axis] + [axis]
    return np.transpose(a, perm), perm


def _move_axis_back(a, perm):
    """Undo `_move_axis_to_last`."""
    inv = np.argsort(perm)
    return np.transpose(a, inv)


def interp_along_last_logx(x_old, values, x_new, *, bounds_error=True, name="field"):
    """Linearly interpolate signed values along the last axis in ``log(x)``.

    This is intended for regridding Hankel-transform products between two
    positive logarithmic grids. It interpolates the value itself, not
    ``log(value)``, so signed correlation functions and power spectra are
    handled correctly.

    ``bounds_error=False`` clamps to the end values outside the source range
    rather than extrapolating, which produces a plausible flat tail instead of
    an error. That is worth knowing about, so it warns when it actually
    happens; ``name`` identifies the field in the message.
    """
    x_old = np.asarray(x_old, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    values = np.asarray(values, dtype=float)
    if x_old.ndim != 1 or x_new.ndim != 1:
        raise ValueError("x_old and x_new must be 1D arrays")
    if values.shape[-1] != x_old.size:
        raise ValueError(
            f"values last axis has size {values.shape[-1]}; expected {x_old.size}"
        )
    if np.any(x_old <= 0.0) or np.any(x_new <= 0.0):
        raise ValueError("x grids must be strictly positive")
    if np.any(np.diff(x_old) <= 0.0):
        raise ValueError("x_old must be strictly increasing")
    eps = 1e-12 * (np.log(x_old[-1]) - np.log(x_old[0]))
    out_of_bounds = (
        np.log(x_new[0]) < np.log(x_old[0]) - eps
        or np.log(x_new[-1]) > np.log(x_old[-1]) + eps
    )
    if out_of_bounds:
        if bounds_error:
            raise ValueError(
                f"x_new range [{x_new[0]:.6g}, {x_new[-1]:.6g}] falls outside "
                f"x_old range [{x_old[0]:.6g}, {x_old[-1]:.6g}]"
            )
        warnings.warn(
            f"{name} was clamped to its edge values: the requested range "
            f"[{x_new[0]:.6g}, {x_new[-1]:.6g}] extends outside the available "
            f"[{x_old[0]:.6g}, {x_old[-1]:.6g}]. The result carries a flat "
            "tail there, not an extrapolation.",
            UserWarning,
            stacklevel=2,
        )
    if x_old.size == 1:
        return np.broadcast_to(
            values[..., :1], values.shape[:-1] + (x_new.size,)
        ).copy()
    # Every row shares x_old and x_new, so the bracketing search is identical
    # for all of them; doing it once turns a per-row np.interp loop over
    # N_M**2 rows into a single gather. The arithmetic below is np.interp's own
    # (fp[i] + slope * (x - xp[i]), then clamped outside the source range), so
    # this stays bit-identical to the loop it replaces.
    log_old = np.log(x_old)
    log_new = np.log(x_new)
    index = np.clip(np.searchsorted(log_old, log_new) - 1, 0, log_old.size - 2)
    lower_x = log_old[index]
    flat = values.reshape(-1, x_old.size)
    lower_y = flat[:, index]
    slope = (flat[:, index + 1] - lower_y) / (log_old[index + 1] - lower_x)
    out = lower_y + slope * (log_new - lower_x)
    below = log_new < log_old[0]
    above = log_new > log_old[-1]
    if np.any(below):
        out[:, below] = flat[:, :1]
    if np.any(above):
        out[:, above] = flat[:, -1:]
    return out.reshape(values.shape[:-1] + (x_new.size,))


def xi2pk_along_axis(r, xi, axis=-1):
    """xi(r, ...) -> (k, P(k, ...)) along `axis`.

    Parameters
    ----------
    r : 1-D array, log-spaced
    xi : N-D array whose `axis` dimension has size r.size
    axis : int, default -1

    Returns
    -------
    k : 1-D array (paired log-spaced k grid from mcfit)
    Pk : N-D array, same shape as xi
    """
    r = np.asarray(r)
    xi = np.asarray(xi)
    xi_moved, perm = _move_axis_to_last(xi, axis)
    # mcfit transforms along the last axis of an N-D input, so the whole cube
    # goes through in one call instead of N_M**2 python-level calls.
    H = _transform("xi2P", r)
    k = np.asarray(H.y)
    _, Pk = H(np.ascontiguousarray(xi_moved, dtype=float), extrap=False)
    return k, _move_axis_back(np.asarray(Pk), perm)


def pk2xi_along_axis(k, Pk, axis=-1):
    """P(k, ...) -> (r, xi(r, ...)) along `axis`.

    Parameters
    ----------
    k : 1-D array, log-spaced
    Pk : N-D array whose `axis` dimension has size k.size
    axis : int, default -1

    Returns
    -------
    r : 1-D array (paired log-spaced r grid from mcfit)
    xi : N-D array, same shape as Pk
    """
    k = np.asarray(k)
    Pk = np.asarray(Pk)
    Pk_moved, perm = _move_axis_to_last(Pk, axis)
    H = _transform("P2xi", k)
    r = np.asarray(H.y)
    _, xi = H(np.ascontiguousarray(Pk_moved, dtype=float), extrap=False)
    return r, _move_axis_back(np.asarray(xi), perm)
