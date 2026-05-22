"""mcfit-based Hankel transforms (real-space 2PCF <-> Fourier power spectrum)."""

import numpy as np
from mcfit import xi2P, P2xi


def paired_k_from_r(r):
    """Return mcfit's paired log-spaced k grid for a given log-spaced r."""
    H = xi2P(np.asarray(r), l=0, lowring=True)
    return np.asarray(H.y)


def paired_r_from_k(k):
    """Return mcfit's paired log-spaced r grid for a given log-spaced k."""
    H = P2xi(np.asarray(k), l=0, lowring=True)
    return np.asarray(H.y)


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
    flat = xi_moved.reshape(-1, r.size)
    H = xi2P(r, l=0, lowring=True)
    k = np.asarray(H.y)
    Pk = np.empty_like(flat)
    for i in range(flat.shape[0]):
        _, Pk[i] = H(flat[i], extrap=False)
    Pk_cube = Pk.reshape(xi_moved.shape)
    return k, _move_axis_back(Pk_cube, perm)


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
    flat = Pk_moved.reshape(-1, k.size)
    H = P2xi(k, l=0, lowring=True)
    r = np.asarray(H.y)
    xi = np.empty_like(flat)
    for i in range(flat.shape[0]):
        _, xi[i] = H(flat[i], extrap=False)
    xi_cube = xi.reshape(Pk_moved.shape)
    return r, _move_axis_back(xi_cube, perm)
