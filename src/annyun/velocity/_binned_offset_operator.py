"""Factorised quadrature for the binned satellite-offset velocity convolution.

The reference ("lattice") evaluation of
:func:`annyun.velocity.convolved_binned_two_halo_channel` visits, for every
mass cell ``(a, b)`` and every offset kernel, the full ``(r, y, mu)`` lattice:
it interpolates the cell's pair factor and eight central moments in ``log R``
at ``R = |r - y|``, converts to raw moments, rotates the tensors by
``gamma = R_hat . r_hat`` and contracts with the Gauss-Legendre ``mu`` weights
and the trapezoid offset measure.  With a 2048-node offset grid and 16 ``mu``
nodes that is ~5e6 lattice points times nine fields per cell, for a few
hundred cells.

This module evaluates *the same sums* in a different association.  On each
source interval ``[r_n, r_{n+1}]`` the interpolants are linear in the local
coordinate ``t = (log R - log r_n) / (log r_{n+1} - log r_n)``, so every
lattice product ``F(R) m_k(R)`` (pair factor times an undressed raw moment,
``m_20 = c_20 + m_10**2`` and so on) is a polynomial of degree at most five in
``t`` whose coefficients ``P_k[n, p]`` depend on the cell tables only.  The
azimuth-averaged rotation coefficients are polynomials in ``gamma``.  Hence

    sum_mu w_mu gamma_mu**j F(R_mu) m_k(R_mu)
        = sum_n sum_p [ sum_{mu -> n} w_mu gamma_mu**j t_mu**p ] P_k[n, p]

for each output radius ``r`` and offset node ``y``.  The bracket is a sparse
operator that depends only on the two grids and the ``mu`` order -- not on the
cell, the HOD, the cosmology or the kernel -- and is built once and cached.
The kernel enters only through the trapezoid weights of the offset integral,
which are applied to the operator before the (small, dense) contraction with
the per-cell polynomial coefficients.  The isotropic Gaussian residual
commutes with the rotation, so it is applied after the integration with the
same second- and fourth-order algebra as :func:`dress_with_isotropic_residual`.

Every lattice point of the reference evaluation contributes to exactly the
same product with the same weight; only the order of the floating-point sums
and the polynomial form of the interpolants differ, so the two evaluations
agree to roundoff.  Points whose ``R`` falls below the source grid carry a
zero pair factor in the reference evaluation and are simply not entered into
the operator.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from ..profile_geometry import close_compact_support

FloatArray = NDArray[np.float64]

#: undressed lattice products, in the order used by the polynomial coefficient
#: array: the pair factor alone (for ``D``) and the eight raw moments.
LATTICE_FIELDS = ("F", "m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
#: raw densities produced by the channel, in the order of the rotation table.
OUTPUT_DENSITIES = ("D", "J10", "J20", "J02", "J30", "J12", "J40", "J22", "J04")
#: polynomial degree in ``t`` of ``F * field`` (both linear interpolants).
_FIELD_DEGREE = {
    "F": 1, "m10": 2, "m20": 3, "m02": 2, "m30": 4, "m12": 3, "m40": 5, "m22": 4, "m04": 2,
}
_MAX_DEGREE = 5
_N_COEFF = _MAX_DEGREE + 1
_GAMMA_POWERS = 5  # gamma**0 .. gamma**4

#: azimuth-averaged rotation of the axisymmetric raw moment tensors from the
#: host-pair axis into the galaxy-separation frame, expanded in monomials of
#: ``g = gamma`` -- exactly ``_rotate_axisymmetric_raw_moments`` with
#: ``q = 1 - g**2`` multiplied out:  {output: {(field, power): coefficient}}.
ROTATION_TABLE: dict[str, dict[tuple[str, int], float]] = {
    "D": {("F", 0): 1.0},
    "J10": {("m10", 1): 1.0},
    "J20": {("m20", 2): 1.0, ("m02", 0): 1.0, ("m02", 2): -1.0},
    "J02": {("m02", 0): 0.5, ("m02", 2): 0.5, ("m20", 0): 0.5, ("m20", 2): -0.5},
    "J30": {("m30", 3): 1.0, ("m12", 1): 3.0, ("m12", 3): -3.0},
    "J12": {("m30", 1): 0.5, ("m30", 3): -0.5, ("m12", 1): -0.5, ("m12", 3): 1.5},
    "J40": {
        ("m40", 4): 1.0,
        ("m22", 2): 6.0, ("m22", 4): -6.0,
        ("m04", 0): 1.0, ("m04", 2): -2.0, ("m04", 4): 1.0,
    },
    "J22": {
        ("m40", 2): 0.5, ("m40", 4): -0.5,
        ("m22", 0): 0.5, ("m22", 2): -2.5, ("m22", 4): 3.0,
        ("m04", 0): 1.0 / 6.0, ("m04", 2): 1.0 / 3.0, ("m04", 4): -0.5,
    },
    "J04": {
        ("m40", 0): 3.0 / 8.0, ("m40", 2): -3.0 / 4.0, ("m40", 4): 3.0 / 8.0,
        ("m22", 0): 3.0 / 4.0, ("m22", 2): 3.0 / 2.0, ("m22", 4): -9.0 / 4.0,
        ("m04", 0): 3.0 / 8.0, ("m04", 2): 1.0 / 4.0, ("m04", 4): 3.0 / 8.0,
    },
}


def _gamma_power_degrees() -> tuple[tuple[int, int], ...]:
    """The ``(j, p)`` combinations the operator must carry.

    Odd powers of ``gamma`` multiply only ``m10``, ``m30``, ``m12`` (degree
    <= 4); even powers multiply the pair factor and the even moments
    (degree <= 5).  That is 6 + 5 + 6 + 5 + 6 = 28 weight arrays.
    """
    needed: dict[int, int] = {}
    for terms in ROTATION_TABLE.values():
        for (field, power), _ in terms.items():
            needed[power] = max(needed.get(power, 0), _FIELD_DEGREE[field])
    return tuple((j, p) for j in sorted(needed) for p in range(needed[j] + 1))


JP_COMBINATIONS = _gamma_power_degrees()
_JP_INDEX = {jp: i for i, jp in enumerate(JP_COMBINATIONS)}


def rotation_coefficient_tensor() -> FloatArray:
    """``C[out, field, j]`` with ``J_out = sum_{field, j} C * I[field, j]``."""
    tensor = np.zeros((len(OUTPUT_DENSITIES), len(LATTICE_FIELDS), _GAMMA_POWERS))
    for o, out in enumerate(OUTPUT_DENSITIES):
        for (field, power), coefficient in ROTATION_TABLE[out].items():
            tensor[o, LATTICE_FIELDS.index(field), power] = coefficient
    return tensor


# --------------------------------------------------------------------------- #
# the grid-only operator
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class OffsetQuadratureOperator:
    """``sum_{mu -> n} w_mu gamma**j t**p`` on the ``(r, y)`` lattice, as sparse matrices.

    Rows are ``(output radius, source interval)`` flattened as
    ``r_index * n_intervals + n``; columns are offset-grid nodes ``y[:n_y]``.
    ``matrices[i]`` holds the weights for ``JP_COMBINATIONS[i]``; all share one
    index structure.  Lattice points whose halo separation falls below the
    source grid (zero pair factor in the reference evaluation) or above it
    (never reached by a convolvable output node) are absent.
    """

    r: FloatArray
    y: FloatArray
    mu_order: int
    tolerance: float
    matrices: tuple[csr_matrix, ...]

    @property
    def n_intervals(self) -> int:
        return self.r.size - 1

    @property
    def n_y(self) -> int:
        return self.y.size

    @property
    def nnz(self) -> int:
        return int(self.matrices[0].nnz)

    @property
    def nbytes(self) -> int:
        first = self.matrices[0]
        return int(
            first.indices.nbytes + first.indptr.nbytes
            + sum(m.data.nbytes for m in self.matrices)
        )

    def contract(self, kappa: FloatArray) -> FloatArray:
        """Offset-integrate the operator with kernel weights ``kappa`` ``(n_y, n_kernels)``.

        Returns ``(n_jp, n_r * n_intervals, n_kernels)``.
        """
        kappa = np.asarray(kappa, dtype=float)
        if kappa.ndim != 2 or kappa.shape[0] != self.n_y:
            raise ValueError("kappa must have shape (n_y, n_kernels)")
        out = np.empty((len(self.matrices), self.r.size * self.n_intervals, kappa.shape[1]))
        for i, matrix in enumerate(self.matrices):
            out[i] = matrix @ kappa
        return out


def _lattice_weights(
    r_rows: FloatArray,
    row_offset: int,
    y_nodes: FloatArray,
    mu_y: FloatArray,
    mu_weights: FloatArray,
    source_r: FloatArray,
    log_source_r: FloatArray,
    tolerance: float,
) -> tuple[NDArray[np.int64], FloatArray]:
    """Lattice points of a block of output radii: unique ``(row, y)`` keys and their 28 weights.

    Uses the very same ``R`` and ``gamma`` as the reference geometry builder.
    """
    from .geometry import _separation_geometry  # local import: geometry imports this module

    n_intervals = source_r.size - 1
    n_y = y_nodes.size
    R, gamma = _separation_geometry(r_rows, y_nodes, mu_y, tolerance=tolerance)
    lower_edge = float(source_r[0])
    upper_edge = float(source_r[-1])
    keep = ~((R < lower_edge * (1.0 - 1e-12)) | (R > upper_edge * (1.0 + 1e-12)))
    log_R = np.log(np.clip(R, lower_edge, upper_edge))
    index = np.clip(np.searchsorted(log_source_r, log_R) - 1, 0, n_intervals - 1)
    lower_x = log_source_r[index]
    t = (log_R - lower_x) / (log_source_r[index + 1] - lower_x)
    r_index = (row_offset + np.arange(r_rows.size))[:, None, None]
    y_index = np.arange(n_y)[None, :, None]
    key = ((r_index * n_intervals + index) * n_y + y_index)[keep]
    unique, inverse = np.unique(key, return_inverse=True)
    inverse = inverse.ravel()
    gamma_k = gamma[keep]
    t_k = t[keep]
    w_k = np.broadcast_to(mu_weights[None, None, :], R.shape)[keep]
    gamma_powers = [np.ones_like(gamma_k)]
    for _ in range(1, _GAMMA_POWERS):
        gamma_powers.append(gamma_powers[-1] * gamma_k)
    t_powers = [np.ones_like(t_k)]
    for _ in range(1, _N_COEFF):
        t_powers.append(t_powers[-1] * t_k)
    weights = np.empty((len(JP_COMBINATIONS), unique.size))
    for i, (j, p) in enumerate(JP_COMBINATIONS):
        weights[i] = np.bincount(
            inverse, weights=w_k * gamma_powers[j] * t_powers[p], minlength=unique.size
        )
    return unique, weights


def build_offset_quadrature_operator(
    *,
    r: FloatArray,
    y_nodes: FloatArray,
    mu_order: int,
    tolerance: float,
    radius_chunk_size: int = 16,
) -> OffsetQuadratureOperator:
    """Build the grid-only operator for output/source grid ``r`` and offset nodes ``y_nodes``."""
    r = np.asarray(r, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    if r.ndim != 1 or r.size < 2 or np.any(np.diff(r) <= 0.0) or r[0] <= 0.0:
        raise ValueError("r must be a strictly increasing positive 1D grid")
    if y_nodes.ndim != 1 or y_nodes.size < 2 or np.any(y_nodes <= 0.0):
        raise ValueError("y_nodes must be a positive 1D grid")
    mu_y, mu_weights = np.polynomial.legendre.leggauss(int(mu_order))
    log_r = np.log(r)
    n_intervals = r.size - 1
    n_y = y_nodes.size
    keys: list[NDArray[np.int64]] = []
    weights: list[FloatArray] = []
    for start in range(0, r.size, int(radius_chunk_size)):
        stop = min(start + int(radius_chunk_size), r.size)
        unique, block = _lattice_weights(
            r[start:stop], start, y_nodes, mu_y, mu_weights, r, log_r, tolerance
        )
        keys.append(unique)
        weights.append(block)
    key = np.concatenate(keys)  # sorted: blocks are disjoint and increasing in r
    data = np.concatenate(weights, axis=1)
    rows = key // n_y
    cols = (key - rows * n_y).astype(np.int32)
    n_rows = r.size * n_intervals
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n_rows), out=indptr[1:])
    matrices = tuple(
        csr_matrix((data[i], cols, indptr), shape=(n_rows, n_y), copy=False)
        for i in range(data.shape[0])
    )
    return OffsetQuadratureOperator(
        r=r, y=y_nodes, mu_order=int(mu_order), tolerance=float(tolerance), matrices=matrices
    )


# --------------------------------------------------------------------------- #
# module-level cache: the operator depends on the grids only
# --------------------------------------------------------------------------- #

_OPERATOR_CACHE: "OrderedDict[tuple, OffsetQuadratureOperator]" = OrderedDict()
_OPERATOR_CACHE_SIZE = 4


def _digest(array: FloatArray) -> str:
    return hashlib.sha1(np.ascontiguousarray(array, dtype=float).tobytes()).hexdigest()


def offset_quadrature_operator(
    *,
    r: FloatArray,
    y: FloatArray,
    y_cover: float,
    mu_order: int,
    tolerance: float,
    radius_chunk_size: int = 16,
    use_cache: bool = True,
) -> OffsetQuadratureOperator:
    """Return the (cached) operator for grid ``r``, offset grid ``y`` up to ``y_cover``.

    ``y_cover`` is the largest compact support any kernel can have on this
    grid (twice the largest halo radius of the binning); kernels with smaller
    supports simply carry zero weights beyond their own edge.  A cached
    operator covering at least the requested nodes is reused.
    """
    y = np.asarray(y, dtype=float)
    n_y = int(np.count_nonzero(y <= float(y_cover) * (1.0 + 1e-12)))
    if n_y < 2:
        raise ValueError("offset grid does not resolve the kernel supports")
    key = (_digest(r), _digest(y), int(mu_order), float(tolerance))
    if use_cache:
        cached = _OPERATOR_CACHE.get(key)
        if cached is not None and cached.n_y >= n_y:
            _OPERATOR_CACHE.move_to_end(key)
            return cached
    operator = build_offset_quadrature_operator(
        r=r, y_nodes=y[:n_y], mu_order=mu_order, tolerance=tolerance,
        radius_chunk_size=radius_chunk_size,
    )
    if use_cache:
        _OPERATOR_CACHE[key] = operator
        _OPERATOR_CACHE.move_to_end(key)
        while len(_OPERATOR_CACHE) > _OPERATOR_CACHE_SIZE:
            _OPERATOR_CACHE.popitem(last=False)
    return operator


def clear_offset_quadrature_operator_cache() -> None:
    """Drop every cached grid operator."""
    _OPERATOR_CACHE.clear()


def offset_quadrature_operator_cache_info() -> dict[str, object]:
    """Number of cached operators and their total size in bytes."""
    return {
        "entries": len(_OPERATOR_CACHE),
        "nbytes": int(sum(op.nbytes for op in _OPERATOR_CACHE.values())),
    }


# --------------------------------------------------------------------------- #
# per-kernel weights (trapezoid measure on the closed compact support)
# --------------------------------------------------------------------------- #


def _trapezoid_weights(nodes: FloatArray) -> FloatArray:
    weights = np.empty_like(nodes)
    weights[0] = 0.5 * (nodes[1] - nodes[0])
    weights[-1] = 0.5 * (nodes[-1] - nodes[-2])
    weights[1:-1] = 0.5 * (nodes[2:] - nodes[:-2])
    return weights


def kernel_offset_weights(
    y: FloatArray,
    kernel_y: FloatArray,
    maximum_y: float,
    n_y: int,
    context: str,
) -> tuple[FloatArray, tuple[float, float] | None]:
    """Weights ``kappa_i = trapezoid_i * 2 pi y_i**2 K(y_i)`` on the operator's ``y[:n_y]``.

    Returns the grid weights (zero beyond the compact support) and, when the
    closure appended the support edge itself, ``(y_edge, kappa_edge)``.
    This is ``np.trapezoid(2 pi y**2 K(y) * angular, active_y)`` of the
    reference evaluation, written as a weighted node sum.
    """
    active_y, active_kernel = close_compact_support(y, kernel_y, maximum_y)
    if active_y.size < 2:
        raise ValueError(f"{context} offset kernel is unresolved on transform_r")
    kappa_all = _trapezoid_weights(active_y) * (2.0 * np.pi * active_y**2 * active_kernel)
    n_grid = int(np.count_nonzero(y <= maximum_y * (1.0 + 1e-12)))
    if n_grid > n_y:
        raise ValueError(f"{context} compact support exceeds the operator's offset range")
    kappa = np.zeros(n_y)
    kappa[:n_grid] = kappa_all[:n_grid]
    closure = None
    if active_y.size > n_grid:
        closure = (float(active_y[-1]), float(kappa_all[-1]))
    return kappa, closure


def closure_plane_weights(
    *,
    r_rows: FloatArray,
    row_offset_index: NDArray[np.intp],
    y_edge: float,
    kappa_edge: float,
    mu_order: int,
    source_r: FloatArray,
    log_source_r: FloatArray,
    tolerance: float,
    n_intervals: int,
) -> tuple[NDArray[np.int64], FloatArray]:
    """The single off-grid closure node as row/weight pairs, ``(rows, (n_jp, n))``."""
    mu_y, mu_weights = np.polynomial.legendre.leggauss(int(mu_order))
    unique, weights = _lattice_weights(
        r_rows, 0, np.asarray([y_edge]), mu_y, mu_weights, source_r, log_source_r, tolerance
    )
    # keys were built with n_y = 1 and a local row offset of 0: map back
    local_rows = unique  # key = (local_r * n_intervals + n) * 1 + 0
    local_r = local_rows // n_intervals
    interval = local_rows - local_r * n_intervals
    rows = row_offset_index[local_r] * n_intervals + interval
    return rows, weights * kappa_edge


# --------------------------------------------------------------------------- #
# per-cell polynomial coefficients
# --------------------------------------------------------------------------- #


def _linear(values: FloatArray) -> FloatArray:
    """``(..., n_r) -> (..., n_intervals, 6)`` coefficients of the linear interpolant in ``t``."""
    out = np.zeros(values.shape[:-1] + (values.shape[-1] - 1, _N_COEFF))
    out[..., 0] = values[..., :-1]
    out[..., 1] = values[..., 1:] - values[..., :-1]
    return out


def _pmul(a: FloatArray, b: FloatArray) -> FloatArray:
    """Product of two degree-padded polynomials, exact when the true degree is <= 5."""
    out = np.zeros_like(a)
    for i in range(_N_COEFF):
        for j in range(_N_COEFF - i):
            out[..., i + j] += a[..., i] * b[..., j]
    return out


def cell_polynomials(pair_factor: FloatArray, central: dict[str, FloatArray]) -> FloatArray:
    """Monomial coefficients of ``F * field`` on every source interval.

    ``pair_factor`` is ``(n_cells, n_r)``; ``central`` maps the eight central
    moment names to ``(n_cells, n_r)`` tables (undressed, filled inward).
    Returns ``(n_cells, n_intervals, 6, n_fields)`` in :data:`LATTICE_FIELDS`
    order.  The raw-moment algebra is that of ``central_to_raw_moments``:
    ``m20 = c20 + m10**2``, ``m30 = c30 + 3 m10 c20 + m10**3``,
    ``m12 = c12 + m10 c02``, ``m40 = c40 + 4 m10 c30 + 6 m10**2 c20 + m10**4``,
    ``m22 = c22 + 2 m10 c12 + m10**2 c02``.
    """
    F = _linear(np.asarray(pair_factor, dtype=float))
    lin = {name: _linear(np.asarray(values, dtype=float)) for name, values in central.items()}
    mu = lin["m10"]
    mu2 = _pmul(mu, mu)
    raw = {
        "m10": mu,
        "m20": lin["c20"] + mu2,
        "m02": lin["c02"],
        "m30": lin["c30"] + 3.0 * _pmul(mu, lin["c20"]) + _pmul(mu2, mu),
        "m12": lin["c12"] + _pmul(mu, lin["c02"]),
        "m40": (
            lin["c40"] + 4.0 * _pmul(mu, lin["c30"]) + 6.0 * _pmul(mu2, lin["c20"])
            + _pmul(mu2, mu2)
        ),
        "m22": lin["c22"] + 2.0 * _pmul(mu, lin["c12"]) + _pmul(mu2, lin["c02"]),
        "m04": lin["c04"],
    }
    out = np.empty(F.shape + (len(LATTICE_FIELDS),))
    out[..., 0] = F
    for k, name in enumerate(LATTICE_FIELDS[1:], start=1):
        out[..., k] = _pmul(F, raw[name])
    return out


def dress_integrated_densities(
    integrals: FloatArray, residual: FloatArray, fourth_excess: FloatArray | None = None
) -> FloatArray:
    """Apply the isotropic Gaussian residual to integrated undressed densities.

    ``integrals`` is ``(..., 9)`` in :data:`OUTPUT_DENSITIES` order holding
    ``int K F Rot(m)`` for the undressed moments; ``residual`` broadcasts
    against the leading axes.  Because the residual is isotropic it commutes
    with the rotation, and the integral is linear, so this is
    :func:`dress_with_isotropic_residual` applied after integrating:
    ``J20 += s D``, ``J02 += s D``, ``J30 += 3 s J10``, ``J12 += s J10``,
    ``J40 += 6 s J20 + 3 s**2 D``, ``J22 += s (J20 + J02) + s**2 D``,
    ``J04 += 6 s J02 + 3 s**2 D`` (with the undressed ``J`` on the right).

    ``fourth_excess`` (optional, broadcasting like ``residual``): the excess
    ``e`` of a residual that is isotropic but not Gaussian, also unchanged by
    the rotation: ``J40 += 3 e D``, ``J22 += e D``, ``J04 += 3 e D``.
    """
    s = np.asarray(residual, dtype=float)[..., None]
    D, J10, J20, J02, J30, J12, J40, J22, J04 = (integrals[..., i : i + 1] for i in range(9))
    s2 = s * s
    if fourth_excess is not None:
        e = np.asarray(fourth_excess, dtype=float)[..., None]
        J40 = J40 + 3.0 * e * D
        J22 = J22 + e * D
        J04 = J04 + 3.0 * e * D
    return np.concatenate(
        [
            D,
            J10,
            J20 + s * D,
            J02 + s * D,
            J30 + 3.0 * s * J10,
            J12 + s * J10,
            J40 + 6.0 * s * J20 + 3.0 * s2 * D,
            J22 + s * (J20 + J02) + s2 * D,
            J04 + 6.0 * s * J02 + 3.0 * s2 * D,
        ],
        axis=-1,
    )


# --------------------------------------------------------------------------- #
# the kernel -> cell contraction
# --------------------------------------------------------------------------- #


def integrate_cells(
    operator: OffsetQuadratureOperator,
    *,
    convolvable_rows: NDArray[np.intp],
    kappa: FloatArray,
    closures: list[tuple[float, float] | None],
    kernel_cells: list[NDArray[np.intp]],
    polynomials: FloatArray,
    rotation: FloatArray,
    kernel_batch_size: int = 8,
) -> FloatArray:
    """Integrate every (kernel, cell) pair on the convolvable output nodes.

    ``kappa`` is ``(n_y, n_kernels)``; ``closures[q]`` the off-grid closure
    node of kernel ``q`` (or ``None``); ``kernel_cells[q]`` indexes the cells
    (rows of ``polynomials``) integrated with kernel ``q``; ``polynomials`` is
    ``(n_cells, n_intervals, 6, n_fields)``; ``rotation`` the
    :func:`rotation_coefficient_tensor`.  Kernels are processed in batches of
    ``kernel_batch_size`` to bound the dense intermediate
    (``n_batch x 5 x n_conv x n_intervals x 6`` doubles).  Returns the
    rotated, *undressed* densities ``(sum of len(kernel_cells), n_conv, 9)``
    in the concatenated order of ``kernel_cells``.
    """
    n_intervals = operator.n_intervals
    n_r = operator.r.size
    n_conv = convolvable_rows.size
    n_kernels = kappa.shape[1]
    n_fields = len(LATTICE_FIELDS)
    log_r = np.log(operator.r)
    batch = max(1, int(kernel_batch_size))
    outputs = []
    for first in range(0, n_kernels, batch):
        last = min(first + batch, n_kernels)
        # contract the grid operator with this batch of kernels
        ghat = operator.contract(kappa[:, first:last])  # (n_jp, n_r * n_intervals, n_batch)
        for q in range(first, last):
            closure = closures[q]
            if closure is None:
                continue
            y_edge, kappa_edge = closure
            rows, weights = closure_plane_weights(
                r_rows=operator.r[convolvable_rows], row_offset_index=convolvable_rows,
                y_edge=y_edge, kappa_edge=kappa_edge, mu_order=operator.mu_order,
                source_r=operator.r, log_source_r=log_r, tolerance=operator.tolerance,
                n_intervals=n_intervals,
            )
            ghat[:, rows, q - first] += weights
        # arrange as (n_batch, gamma power, n_conv, n_intervals * 6) with zero
        # slots for the (j, p) combinations the operator does not carry
        n_batch = last - first
        dense = np.zeros((n_batch, _GAMMA_POWERS, n_conv, n_intervals, _N_COEFF))
        ghat = ghat.reshape(len(JP_COMBINATIONS), n_r, n_intervals, n_batch)[:, convolvable_rows]
        for i, (j, p) in enumerate(JP_COMBINATIONS):
            dense[:, j, :, :, p] = np.moveaxis(ghat[i], -1, 0)
        dense = dense.reshape(n_batch, _GAMMA_POWERS * n_conv, n_intervals * _N_COEFF)
        for q in range(first, last):
            cells = kernel_cells[q]
            if cells.size == 0:
                continue
            # (n_intervals * 6, n_cells * n_fields)
            coefficients = np.moveaxis(polynomials[cells], 0, -2).reshape(
                n_intervals * _N_COEFF, cells.size * n_fields
            )
            # I[j, r, cell, field]
            integrals = (dense[q - first] @ coefficients).reshape(
                _GAMMA_POWERS, n_conv, cells.size, n_fields
            )
            # rotate: J[cell, r, out] = sum_{field, j} C[out, field, j] I[j, r, cell, field]
            outputs.append(np.einsum("okj,jrck->cro", rotation, integrals))
    if not outputs:
        return np.zeros((0, n_conv, len(OUTPUT_DENSITIES)))
    return np.concatenate(outputs, axis=0)
