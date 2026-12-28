"""Binned halo inputs and the mass-binned galaxy reduction (``BinnedHaloModel``).

This module implements the approved binned Haloemu -> Annyun contract: it
consumes *mass-bin-averaged* halo statistics (per-bin abundance, bin-pair
``xi_hh``, and bin-pair conditional pairwise-velocity moments) and applies an
HOD, satellite profiles, and residual galaxy velocity dispersions to produce
galaxy ``n_g``, ``xi_gg``, and pairwise velocity moments through fourth order.
Bin averages are never silently assigned to bin centres; the point-grid
:class:`annyun.HaloModel` remains available as a separate diagnostic path and
is not constructed from binned inputs anywhere in this module.

Conventions (identical to :mod:`annyun.velocity` and Haloemu/PairVel)
----------------------------------------------------------------------------
- Masses are ``log10(M / (Msun/h))``.  The mass *definition* (for Haloemu:
  MG-GLAM ``Mtot``, not a spherical-overdensity mass) is declared explicitly
  through :attr:`MassBinning.mass_convention` and is part of provenance.
- Distances are Mpc/h; abundances are (Mpc/h)^-3; velocities are km/s
  (order-n moments carry (km/s)^n).  ``velocity_unit`` must equal ``"km/s"``.
- Pair sign convention: ``r_vec = x2 - x1``, ``dv = v2 - v1``; coherent
  infall gives ``m10 < 0``.  ``v_t`` is one signed transverse component, so
  ``c02``/``c04``/``c22`` are per-component transverse moments.
- All ``(B, B, N_r)`` tables are bin-*pair* quantities, symmetric under
  ``(b1, b2)`` exchange, and are *pair-count-weighted* cell averages
  (weights proportional to ``n(M1) n(M2) [1 + xi_hh]``), matching Haloemu's
  ``vel_binned`` aggregation.  Central moments are defined about each cell's
  own pair-weighted mean.
- Ordered-pair bookkeeping: the four galaxy channels ``cc, cs, sc, ss`` are
  ordered; ``cs`` and ``sc`` are distinct and their sum carries the
  real-space factor of two.  Channel sums here use full ordered double sums
  with no diagonal 1/2 factors.

Exactness contract
------------------
Given a cumulative mass function ``n(>logM)`` (the Haloemu ``hmf`` product),
the following are computed *exactly* up to one-dimensional quadrature, with
no cell-constant occupation assumption: per-bin abundances, ``n_c``, ``n_s``,
``n_g``, abundance-weighted bin-mean occupations, occupation-weighted
residual dispersions, and the entire one-halo term.  The single irreducible
binning approximation is the within-cell factorization of the two-halo sums,
whose error is a within-cell covariance between the occupation product and
the mass dependence of ``xi_hh`` (or the conditional moments).  A Gruess-type
bound on that error is exposed through :meth:`BinnedHaloModel.error_budget`;
the bound is rigorous *conditional on* the stated assumption that within-cell
oscillation of the halo tables is bounded by adjacent-cell differences.
With ``occupation_weighting="cell-constant"`` the mean occupations
additionally assume cell-constant occupations; results are tagged
accordingly.

Failure policy
--------------
NaN is never a value: a NaN inside a ``VALID`` cell raises ``ValueError`` at
construction.  Physical exclusion (``EXCLUDED``) is an explicit declaration
requiring ``|1 + xi_hh| <= exclusion_tolerance``; such cells contribute
exactly zero pairs and their moments are never read.  ``MISSING`` and
``TRIMMED`` cells are handled by the ``unsupported_cells`` policy:
``"drop-with-budget"`` (default since 2026-11-25) drops the cells while
charging an explicit upper bound on the dropped pair-density fraction to the
error budget, so that every radial bin keeps the sum over the cells that do
have a value; ``"mask-r"`` (the default until then) marks every radial bin
whose slab contains such cells as unsupported (reported through coverage;
outputs are zero-density there); ``"raise"`` fails loudly.  NaNs are never
silently converted to zero pairs: a dropped cell is counted in
``error_budget().dropped_pair_fraction``.  A radial bin in which every cell
is ``MISSING`` or ``TRIMMED`` has nothing to sum and stays unsupported under
every policy.

Why the default changed.  Halo-pair tables have a smallest separation that
depends on the masses: a pair of light bins is tabulated down to, say,
0.5 Mpc/h and a pair of massive bins only to 2.5 Mpc/h.  Under ``"mask-r"``
one cell without a value blanked the whole radial bin, so the galaxy
statistic stopped at the largest of these scales although nearly all of its
pairs come from the lighter bins.  The sum over mass bins must reach the
smallest of them.  Cells inside the minimum pair separation of their two
bins should be declared ``EXCLUDED`` by the adapter (zero pairs, a physical
statement); the drop policy is for the cells that are left without a value.
"""

from __future__ import annotations

import enum
import warnings
from dataclasses import dataclass, field
from typing import Literal, Mapping, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .cosmology import validate_flat_lcdm
from .hod import HOD
from .ft import paired_k_from_r
from .profile_geometry import _IsotropicSatelliteOffsetKernels
from .radial_shape import (
    RADIAL_SHAPES,
    jeans_shape_fourth_moment,
    nfw_concentration_ratio,
    profile_shape_moments,
    radial_shape_of,
)
from .velocity import (
    GalaxyVelocityDispersions,
    GalaxyVelocityMomentsResult,
    HaloPairMoments,
    OrderedPairVelocityMoments,
    PairwiseVelocityMoments,
    _zero_moments,
    central_to_raw_moments,
    combine_one_two_halo_channels,
    convolved_binned_two_halo_channel,
    dress_with_isotropic_residual,
    PLACE_DEPENDENT_RESIDUAL_MODEL,
    isotropic_gaussian_pair_densities,
    moments_from_densities,
    raw_to_central_moments,
    require_provider_signature,
    validate_variance,
)
FloatArray = NDArray[np.float64]

_MOMENT_NAMES = ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")
_HIGHER_NAMES = ("c30", "c12", "c40", "c22", "c04")
_CHANNELS = ("cc", "cs", "sc", "ss")
_CHANNEL_TYPES = {"cc": ("c", "c"), "cs": ("c", "s"), "sc": ("s", "c"), "ss": ("s", "s")}


class CellStatus(enum.IntEnum):
    """Per ``(b1, b2, r)`` cell classification of the binned halo tables.

    ``VALID``     -- finite, trusted values.
    ``EXCLUDED``  -- physically zero pairs; ``1 + xi_hh`` must vanish to
                    ``exclusion_tolerance`` and moments there are never read.
    ``MISSING``   -- the emulator produced no value for this cell.
    ``TRIMMED``   -- outside the declared training/trust region.
    """

    VALID = 0
    EXCLUDED = 1
    MISSING = 2
    TRIMMED = 3


def _as_1d(name: str, values: ArrayLike, *, minimum_size: int = 1) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < minimum_size:
        raise ValueError(f"{name} must be a 1-D array with at least {minimum_size} entries")
    return array


@dataclass(frozen=True)
class MassBinning:
    """Explicit differential mass-bin edges and the mass-definition label.

    Parameters
    ----------
    edges : array, shape (B + 1,)
        Strictly increasing ``log10(M / (Msun/h))`` bin edges.
    mass_convention : str
        The halo-mass definition the edges refer to (for Haloemu inputs:
        ``"MG-GLAM Mtot"``).  There is no default; the caller must state it.
    """

    edges: FloatArray
    mass_convention: str

    def __post_init__(self) -> None:
        edges = _as_1d("edges", self.edges, minimum_size=2)
        if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
            raise ValueError("mass-bin edges must be finite and strictly increasing")
        if not str(self.mass_convention).strip():
            raise ValueError("mass_convention must be a non-empty explicit label")
        object.__setattr__(self, "edges", edges)

    @property
    def n_bins(self) -> int:
        return self.edges.size - 1

    @property
    def widths(self) -> FloatArray:
        return np.diff(self.edges)


@runtime_checkable
class CumulativeMassFunction(Protocol):
    """Cumulative abundance ``n(> log10 M)`` in (Mpc/h)^-3.

    Implementations may additionally provide ``density(logM)`` returning the
    differential ``dn/dlog10M``; when absent, a centred finite difference of
    ``n_greater_than`` is used (documented approximation).
    """

    def n_greater_than(self, logM: ArrayLike) -> FloatArray: ...


@dataclass(frozen=True)
class TabulatedCumulativeMassFunction:
    """Monotone (PCHIP) interpolant of a sampled cumulative mass function.

    ``n_greater`` must be positive and non-increasing on ``logM``.  Queries
    outside the sampled range raise ``ValueError`` (no extrapolation).
    """

    logM: FloatArray
    n_greater: FloatArray

    def __post_init__(self) -> None:
        logM = _as_1d("logM", self.logM, minimum_size=4)
        n_g = _as_1d("n_greater", self.n_greater)
        if n_g.shape != logM.shape:
            raise ValueError("n_greater must match the logM sample grid")
        if not np.all(np.isfinite(logM)) or np.any(np.diff(logM) <= 0.0):
            raise ValueError("logM samples must be finite and strictly increasing")
        if not np.all(np.isfinite(n_g)) or np.any(n_g <= 0.0):
            raise ValueError("n_greater samples must be finite and positive")
        if np.any(np.diff(n_g) > 0.0):
            raise ValueError("n_greater must be non-increasing in logM")
        from scipy.interpolate import PchipInterpolator

        object.__setattr__(self, "logM", logM)
        object.__setattr__(self, "n_greater", n_g)
        interpolant = PchipInterpolator(logM, n_g, extrapolate=False)
        object.__setattr__(self, "_interpolant", interpolant)
        object.__setattr__(self, "_derivative", interpolant.derivative())

    def _require_in_range(self, logM: FloatArray) -> None:
        if np.any(logM < self.logM[0]) or np.any(logM > self.logM[-1]):
            raise ValueError(
                "cumulative mass function queried outside its sampled range "
                f"[{self.logM[0]:.4g}, {self.logM[-1]:.4g}]; extrapolation is disabled"
            )

    def n_greater_than(self, logM: ArrayLike) -> FloatArray:
        array = np.asarray(logM, dtype=float)
        self._require_in_range(array)
        return np.asarray(self._interpolant(array), dtype=float)

    def density(self, logM: ArrayLike) -> FloatArray:
        """Differential ``dn/dlog10M = -d n(>logM) / dlog10M``."""
        array = np.asarray(logM, dtype=float)
        self._require_in_range(array)
        return np.asarray(-self._derivative(array), dtype=float)


@dataclass(frozen=True)
class BinnedCoverage:
    """Declared support of a set of binned halo inputs.

    ``flags`` carries provenance-relevant caveats (for example a Tinker
    bias extension above the training mass cap, or a degraded c12 route).
    """

    logM_min: float
    logM_max: float
    r_min: float
    r_max: float
    gravity: str
    redshift: float
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class BinnedHaloPairTables:
    """Bin-pair halo tables on a shared radial grid.

    Shapes: ``r`` is ``(N_r,)`` (Mpc/h); every moment table and ``xi_hh``
    is ``(B, B, N_r)``; ``status`` is an integer ``(B, B, N_r)`` array of
    :class:`CellStatus` values.  The five higher-order moments are optional
    as a complete group.  All tables must be symmetric under bin exchange to
    ``symmetry_tolerance`` (relative, checked on finite cells); ``status``
    must be exactly symmetric.  NaN is permitted only where
    ``status != VALID``; ``EXCLUDED`` cells require finite ``xi_hh`` with
    ``|1 + xi_hh| <= exclusion_tolerance``.
    """

    r: FloatArray
    xi_hh: FloatArray
    m10: FloatArray
    c20: FloatArray
    c02: FloatArray
    status: NDArray[np.int64]
    c30: FloatArray | None = None
    c12: FloatArray | None = None
    c40: FloatArray | None = None
    c22: FloatArray | None = None
    c04: FloatArray | None = None
    r_edges: FloatArray | None = None
    r_convention: str = "arithmetic-midpoint"
    weight_sum: FloatArray | None = None
    symmetry_tolerance: float = 1e-8
    exclusion_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        r = _as_1d("r", self.r)
        if not np.all(np.isfinite(r)) or np.any(r <= 0.0) or np.any(np.diff(r) <= 0.0):
            raise ValueError("r must be finite, positive, and strictly increasing")
        object.__setattr__(self, "r", r)
        status = np.asarray(self.status)
        if status.ndim != 3 or status.shape[0] != status.shape[1]:
            raise ValueError("status must have shape (B, B, N_r)")
        if status.shape[2] != r.size:
            raise ValueError("status radial axis must match r")
        valid_codes = {int(code) for code in CellStatus}
        if not set(np.unique(status).tolist()) <= valid_codes:
            raise ValueError(f"status contains values outside {sorted(valid_codes)}")
        if np.any(status != status.transpose(1, 0, 2)):
            raise ValueError("status must be exactly symmetric under bin exchange")
        object.__setattr__(self, "status", status.astype(np.int64))
        shape = status.shape

        higher_present = [getattr(self, name) is not None for name in _HIGHER_NAMES]
        if any(higher_present) and not all(higher_present):
            raise ValueError(
                "higher binned moments must provide all of c30, c12, c40, c22, c04"
            )

        is_valid = status == CellStatus.VALID
        is_excluded = status == CellStatus.EXCLUDED
        for name in ("xi_hh",) + _MOMENT_NAMES:
            values = getattr(self, name)
            if values is None:
                continue
            array = np.asarray(values, dtype=float)
            if array.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
            if not np.all(np.isfinite(array[is_valid])):
                raise ValueError(
                    f"{name} contains non-finite values inside VALID cells; "
                    "NaN is only representable where status != VALID"
                )
            self._check_symmetry(name, array, is_valid | is_excluded)
            object.__setattr__(self, name, array)

        xi_excluded = np.asarray(self.xi_hh, dtype=float)[is_excluded]
        if xi_excluded.size:
            if not np.all(np.isfinite(xi_excluded)):
                raise ValueError(
                    "EXCLUDED cells must declare finite xi_hh with 1 + xi_hh == 0"
                )
            worst = float(np.max(np.abs(1.0 + xi_excluded)))
            if worst > float(self.exclusion_tolerance):
                raise ValueError(
                    "EXCLUDED cells must satisfy |1 + xi_hh| <= "
                    f"exclusion_tolerance; found {worst:.3e}"
                )

        if self.r_edges is not None:
            edges = _as_1d("r_edges", self.r_edges, minimum_size=2)
            if edges.size != r.size + 1 or np.any(np.diff(edges) <= 0.0):
                raise ValueError("r_edges must be strictly increasing with size N_r + 1")
            inside = (r >= edges[:-1]) & (r <= edges[1:])
            if not bool(np.all(inside)):
                raise ValueError("each r value must lie inside its r_edges cell")
            object.__setattr__(self, "r_edges", edges)
        if self.weight_sum is not None:
            ws = np.asarray(self.weight_sum, dtype=float)
            if ws.shape != shape:
                raise ValueError(f"weight_sum must have shape {shape}")
            object.__setattr__(self, "weight_sum", ws)

    def _check_symmetry(self, name: str, array: FloatArray, mask: NDArray[np.bool_]) -> None:
        transposed = array.transpose(1, 0, 2)
        both = mask & mask.transpose(1, 0, 2)
        # NaN is legal outside VALID cells -- an EXCLUDED cell need not carry
        # moments at all -- but it must not disable the comparison everywhere
        # else: np.max over a selection containing NaN returns NaN, and
        # NaN > tolerance is False, which silently accepts an asymmetric table.
        # Drop only the non-finite cells and still check every finite one.
        both &= np.isfinite(array) & np.isfinite(transposed)
        if not np.any(both):
            return
        difference = float(np.max(np.abs(array[both] - transposed[both]), initial=0.0))
        scale = max(1.0, float(np.max(np.abs(array[both]), initial=0.0)))
        if difference / scale > float(self.symmetry_tolerance):
            raise ValueError(
                f"{name} is asymmetric under bin exchange: relative difference "
                f"{difference / scale:.3e} exceeds symmetry_tolerance="
                f"{float(self.symmetry_tolerance):.3e}"
            )

    @property
    def n_bins(self) -> int:
        return int(self.status.shape[0])

    @property
    def has_higher_order(self) -> bool:
        return self.c30 is not None


@dataclass(frozen=True)
class BinnedHaloInputs:
    """Validated, provenance-carrying binned halo inputs for one realization.

    ``n_bin`` is the per-bin abundance in (Mpc/h)^-3.  When ``cumulative_n``
    is supplied, its edge differences must reproduce ``n_bin`` to
    ``n_bin_consistency_rtol`` (this catches mixing inputs from different
    emulator artifacts).  ``velocity_unit`` must be ``"km/s"``.
    """

    binning: MassBinning
    n_bin: FloatArray
    tables: BinnedHaloPairTables
    coverage: BinnedCoverage
    velocity_unit: str = "km/s"
    cumulative_n: CumulativeMassFunction | None = None
    provenance: Mapping[str, object] = field(default_factory=dict)
    n_bin_consistency_rtol: float = 1e-6

    def __post_init__(self) -> None:
        n_bin = _as_1d("n_bin", self.n_bin)
        if n_bin.size != self.binning.n_bins:
            raise ValueError("n_bin must have one entry per mass bin")
        if not np.all(np.isfinite(n_bin)) or np.any(n_bin <= 0.0):
            raise ValueError("n_bin must be finite and positive")
        object.__setattr__(self, "n_bin", n_bin)
        if self.tables.n_bins != self.binning.n_bins:
            raise ValueError("tables and binning disagree on the number of mass bins")
        if self.velocity_unit != "km/s":
            raise ValueError(
                "velocity_unit must be 'km/s' (Haloemu convention); got "
                f"{self.velocity_unit!r}"
            )
        if self.cumulative_n is not None:
            edges = self.binning.edges
            n_edges = np.asarray(self.cumulative_n.n_greater_than(edges), dtype=float)
            implied = n_edges[:-1] - n_edges[1:]
            # Same trap as the symmetry gate: a NaN here would make `worst` NaN
            # and `worst > rtol` False, silently skipping the check.
            if not np.all(np.isfinite(implied)):
                raise ValueError(
                    "cumulative_n returned non-finite values on the mass-bin "
                    "edges, so it cannot be checked against n_bin"
                )
            relative = np.abs(implied - n_bin) / np.abs(n_bin)
            worst = float(np.max(relative, initial=0.0))
            if worst > float(self.n_bin_consistency_rtol):
                raise ValueError(
                    "cumulative_n edge differences disagree with n_bin "
                    f"(max relative difference {worst:.3e}); the binned tables "
                    "and the cumulative mass function must come from the same "
                    "underlying abundance"
                )


@dataclass(frozen=True)
class PerBinVelocityDispersions:
    """Cell-averaged residual variances supplied directly per mass bin.

    ``sigma_c_sq``/``sigma_s_sq`` are ``(B,)`` arrays in (km/s)^2.  These are
    used as-is (a cell-averaged input); mass dependence *within* a bin is not
    represented.  For an exact occupation-weighted treatment supply a
    callable provider together with a cumulative mass function instead.

    ``radial_shape`` (``None`` or ``"jeans"``): with ``"jeans"`` a satellite's
    variance is ``sigma_s_sq`` of its bin times the Jeans shape of its halo at
    its place (:mod:`annyun.jeans`, unit mean over a halo's satellites), as in
    :class:`annyun.velocity.HaloDispersionVelocityBias`; ``sigma_s_sq`` is
    then the variance averaged over a halo's satellites. The shape is that of
    each halo's own concentration and radius on the continuous mass axis, not
    of the bin. See :class:`BinnedHaloModel` for what it changes.
    """

    sigma_c_sq: FloatArray
    sigma_s_sq: FloatArray
    radial_shape: str | None = None

    def __post_init__(self) -> None:
        for name in ("sigma_c_sq", "sigma_s_sq"):
            values = _as_1d(name, getattr(self, name))
            if not np.all(np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, values)
        if self.radial_shape is not None and self.radial_shape not in RADIAL_SHAPES:
            raise ValueError('radial_shape must be None or "jeans"')


@dataclass(frozen=True)
class BinnedHODWeights:
    """Per-bin occupation means and residual variances with their method tag.

    ``method`` records whether means are exact abundance-weighted bin means
    (``"cumulative-quadrature"``) or cell-constant midpoint evaluations
    (``"cell-constant"``); every downstream result carries this tag.
    """

    W_c: FloatArray
    W_s: FloatArray
    sigma_c_sq: FloatArray
    sigma_s_sq: FloatArray
    W_c_range: FloatArray
    W_s_range: FloatArray
    method: str


@dataclass(frozen=True)
class BinnedErrorBudget:
    """Gruess-type within-cell factorization bounds and drop accounting.

    ``D_abs[channel]`` bounds ``|error in D_channel(r)|``; ``D_rel`` divides
    by the channel pair density (NaN where that density vanishes).
    ``dropped_pair_fraction`` is the explicit upper bound on pair density
    removed by the ``"drop-with-budget"`` policy (zero elsewhere).  The
    bounds are rigorous *conditional on* the assumption named in
    ``assumptions['within_cell_oscillation']``.
    """

    r: FloatArray
    D_abs: Mapping[str, FloatArray]
    D_rel: Mapping[str, FloatArray]
    dropped_pair_fraction: FloatArray
    assumptions: Mapping[str, object]


@dataclass(frozen=True)
class BinnedClusteringResult:
    """Galaxy clustering from binned inputs, sharing the moment pair kernel."""

    r: FloatArray
    r_valid: NDArray[np.bool_]
    n_c: float
    n_s: float
    n_g: float
    xi_gg: FloatArray
    D_total: FloatArray
    channel_D: Mapping[str, FloatArray]
    coverage: BinnedCoverage
    assumptions: Mapping[str, object]


@dataclass(frozen=True)
class CoarseningSensitivity:
    """Difference between a fine-bin and a coarsened-bin evaluation.

    This is a *coarsening-sensitivity diagnostic only*: agreement between two
    coarsenings bounds neither the fine-bin error nor the continuum limit,
    and ``convergence_claim`` is therefore always ``False``.
    """

    fine_edges: FloatArray
    coarse_edges: FloatArray
    r: FloatArray
    r_valid: NDArray[np.bool_]
    deltas: Mapping[str, FloatArray]
    convergence_claim: bool
    metadata: Mapping[str, object]


@dataclass(frozen=True)
class LiuluGalaxyIngredients:
    """Real-space galaxy ingredients for the Liulu streaming model.

    Plain arrays only; consuming these requires no Annyun types and Annyun's
    own streaming/PDF code is not involved.  ``valid`` marks radial bins that
    are both inside the declared coverage and carry positive pair density;
    moments are NaN outside.  Higher-order fields are ``None`` when the halo
    tables were second-order only.  Sign convention: ``dv = v2 - v1`` with
    infall ``m10 < 0``; ``c02``/``c04``/``c22`` are per-transverse-component.
    """

    r: FloatArray
    valid: NDArray[np.bool_]
    n_g: float
    xi_gg: FloatArray
    m10: FloatArray
    c20: FloatArray
    c02: FloatArray
    c30: FloatArray | None
    c12: FloatArray | None
    c40: FloatArray | None
    c22: FloatArray | None
    c04: FloatArray | None
    velocity_unit: str
    conventions: Mapping[str, str]
    coverage: BinnedCoverage
    error_budget: BinnedErrorBudget
    provenance: Mapping[str, object]

    def restricted(self) -> dict[str, FloatArray]:
        """Return compact arrays on the valid radial bins only."""
        keep = self.valid
        out: dict[str, FloatArray] = {"r": self.r[keep], "xi_gg": self.xi_gg[keep]}
        for name in _MOMENT_NAMES:
            values = getattr(self, name)
            if values is not None:
                out[name] = values[keep]
        return out


class BinnedHaloModel:
    """Apply an HOD to binned halo inputs and reduce the mass dimension.

    Parameters
    ----------
    inputs : BinnedHaloInputs
        Validated binned halo statistics (see the module docstring for the
        exactness contract and failure policy).
    hod : annyun.HOD
        Occupation model evaluated on ``log10(M)`` in the inputs' declared
        mass convention.
    cosmo, profile :
        Required together when the HOD populates satellites; the one-halo
        term evaluates the satellite profile on the continuous mass axis
        through ``inputs.cumulative_n`` (exact route).  ``profile=None`` is
        accepted only for central-only HODs.
    dispersions :
        A :class:`annyun.GalaxyVelocityDispersionProvider` (evaluated on the
        continuous mass axis; requires ``cumulative_n``), a
        :class:`PerBinVelocityDispersions`, or ``None`` for zero residuals.
        Either kind may declare ``radial_shape="jeans"``: a satellite's
        variance then depends on its place in the halo, the supplied
        ``sigma_s_sq`` being its mean over a halo's satellites (needs an
        :class:`annyun.NFWProfile`). Pair densities do not change. One-halo
        pairs: the pair's variance and its square are averaged over the pairs
        at each separation, halo by halo on the continuous mass axis
        (:mod:`annyun.radial_shape`), for the second and fourth moments,
        radial and transverse. Two-halo pairs, both geometries: each
        satellite keeps the variance averaged over its halo (first to third
        moments as without the shape) and the fourth moments gain
        ``<S^4>`` on the satellite's own fourth moment, averaged over the bin
        with the satellite occupation.
    occupation_weighting : {"cumulative-quadrature", "cell-constant"}
        Exact abundance-weighted bin means (requires ``cumulative_n``) or
        the tagged cell-constant midpoint approximation.
    unsupported_cells : {"mask-r", "raise", "drop-with-budget"}
        Policy for MISSING/TRIMMED cells (module docstring).  Default
        ``"drop-with-budget"``: no radial bin is lost because one cell has
        no value; read ``error_budget().dropped_pair_fraction``.
    profile_geometry : {"host_center", "convolved_fourth_order"}
        Two-halo geometry for the satellite channels.  ``"host_center"``
        (default, legacy) reads the cell pair factor and moments at the
        galaxy separation ``r`` as if both galaxies sat at their host
        centres.  ``"convolved_fourth_order"`` integrates the finite
        satellite offsets: pair factor and residual-dressed raw moments of
        every cell are read at the host separation ``|r - y|`` over the
        bin's occupation-averaged satellite-profile offset kernel, and the
        rank-1..4 moment tensors are rotated from the host-pair axis into the
        galaxy-separation frame (the binned analogue of
        ``HaloModel.galaxy_velocity_moments(profile_geometry=
        "convolved_fourth_order")``).  Requires the complete higher-order
        tables, ``profile`` and ``cosmo``.  Output nodes with
        ``r + 2 R_h,max > r[-1]`` keep the host-centre contraction and are
        counted in the result assumptions; extend the tables past the
        science range to avoid that.
    offset_grid : (float, float, int)
        Logarithmic offset grid ``(y_min, y_max, size)`` in Mpc/h on which
        the satellite offset kernels are tabulated and integrated
        (``"convolved_fourth_order"`` only).  The per-bin kernels must
        integrate to unity on it within ``geometry_normalization_tolerance``.
    geometry_mu_order, geometry_radius_chunk_size : int
        Gauss-Legendre order of the offset polar angle and the number of
        output radii per geometry chunk (memory bound).
    geometry_method : {"operator", "lattice"}
        How the convolved satellite channels are evaluated.  ``"operator"``
        (default) uses the factorised grid-only quadrature operator of
        :mod:`annyun.velocity._binned_offset_operator` -- the same sums as
        the reference, associated differently, cached across models sharing
        the ``r`` and offset grids; ``"lattice"`` is the reference evaluation
        on the full ``(r, y, mu)`` lattice (slow; for verification).
    geometry_operator_cache : bool
        Reuse the cached grid operator across models (``"operator"`` only).
    geometry_kernel_batch_size : int
        Offset kernels contracted per batch by the operator evaluation
        (bounds its dense intermediate; ``"operator"`` only).
    geometry_normalization_tolerance, geometry_negative_kernel_tolerance : float
        Kernel gates, as in ``HaloModel.galaxy_velocity_moments``.

    Raises
    ------
    ValueError
        For contract violations: occupancy below the lower mass support
        beyond ``support_occupancy_tolerance``, an empty supported radial
        range, NaNs in VALID cells, inconsistent grids, or policy breaches.
    """

    def __init__(
        self,
        inputs: BinnedHaloInputs,
        hod,
        *,
        cosmo=None,
        profile=None,
        dispersions=None,
        occupation_weighting: Literal[
            "cumulative-quadrature", "cell-constant"
        ] = "cumulative-quadrature",
        unsupported_cells: Literal["mask-r", "raise", "drop-with-budget"] = "drop-with-budget",
        quadrature_points: int = 64,
        tolerance: float = 1e-12,
        support_occupancy_tolerance: float = 1e-3,
        one_halo_quadrature_points: int = 48,
        profile_geometry: Literal["host_center", "convolved_fourth_order"] = "host_center",
        offset_grid: tuple[float, float, int] = (1.0e-5, 1.0e3, 2048),
        geometry_mu_order: int = 16,
        geometry_radius_chunk_size: int = 8,
        geometry_normalization_tolerance: float = 5e-3,
        geometry_negative_kernel_tolerance: float = 1e-7,
        geometry_method: Literal["operator", "lattice"] = "operator",
        geometry_operator_cache: bool = True,
        geometry_kernel_batch_size: int = 8,
    ) -> None:
        if not isinstance(inputs, BinnedHaloInputs):
            raise TypeError("inputs must be a BinnedHaloInputs instance")
        if profile_geometry not in {"host_center", "convolved_fourth_order"}:
            raise ValueError(
                "profile_geometry must be 'host_center' or 'convolved_fourth_order'"
            )
        if profile_geometry == "convolved_fourth_order" and not inputs.tables.has_higher_order:
            raise ValueError(
                "profile_geometry='convolved_fourth_order' rotates rank-three and "
                "rank-four tensors and requires the complete c30, c12, c40, c22, c04 tables"
            )
        y_min, y_max, y_size = offset_grid
        if not (0.0 < float(y_min) < float(y_max)) or int(y_size) < 128:
            raise ValueError("offset_grid must be (y_min, y_max, size) with 0 < y_min < y_max and size >= 128")
        self.profile_geometry = profile_geometry
        self.offset_grid = (float(y_min), float(y_max), int(y_size))
        self.geometry_mu_order = int(geometry_mu_order)
        self.geometry_radius_chunk_size = int(geometry_radius_chunk_size)
        self.geometry_normalization_tolerance = float(geometry_normalization_tolerance)
        self.geometry_negative_kernel_tolerance = float(geometry_negative_kernel_tolerance)
        if geometry_method not in {"operator", "lattice"}:
            raise ValueError("geometry_method must be 'operator' or 'lattice'")
        self.geometry_method = geometry_method
        self.geometry_operator_cache = bool(geometry_operator_cache)
        self.geometry_kernel_batch_size = int(geometry_kernel_batch_size)
        if self.geometry_kernel_batch_size <= 0:
            raise ValueError("geometry_kernel_batch_size must be positive")
        self._offset_kernels_cache: _IsotropicSatelliteOffsetKernels | None = None
        if occupation_weighting not in {"cumulative-quadrature", "cell-constant"}:
            raise ValueError(
                "occupation_weighting must be 'cumulative-quadrature' or 'cell-constant'"
            )
        if unsupported_cells not in {"mask-r", "raise", "drop-with-budget"}:
            raise ValueError(
                "unsupported_cells must be 'mask-r', 'raise', or 'drop-with-budget'"
            )
        if occupation_weighting == "cumulative-quadrature" and inputs.cumulative_n is None:
            raise ValueError(
                "occupation_weighting='cumulative-quadrature' requires "
                "inputs.cumulative_n; pass occupation_weighting='cell-constant' "
                "to accept the tagged cell-constant approximation"
            )
        self.inputs = inputs
        self.hod = hod
        self.cosmo = cosmo
        self.profile = profile
        self.occupation_weighting = occupation_weighting
        self.unsupported_cells = unsupported_cells
        self.quadrature_points = int(quadrature_points)
        if self.quadrature_points < 2:
            raise ValueError("quadrature_points must be at least 2")
        self.tolerance = float(tolerance)
        self.support_occupancy_tolerance = float(support_occupancy_tolerance)
        self.one_halo_quadrature_points = int(one_halo_quadrature_points)
        self._dispersions_input = dispersions
        # raises for a shape the model does not know: none is ignored silently
        self._radial_shape = radial_shape_of(dispersions)
        self._fourth_excess_cache: FloatArray | None = None

        self._preflight_mass_support()
        self._nodes, self._node_weights = self._build_quadrature()
        self._node_density = self._density_on_nodes()
        self._sigma_nodes = self._dispersions_on_nodes()
        self.weights = self._bin_occupations()
        self._preflight_satellites()
        self.n_c, self.n_s, self.n_g = self._number_densities()
        (
            self._pair_factor,
            self._contributing,
            self.r_valid,
            self._dropped_weight,
        ) = self._pair_factor_and_masks()
        self._preflight_radial_support()
        self._result_cache: GalaxyVelocityMomentsResult | None = None

    # ------------------------------------------------------------------ #
    # preflights
    # ------------------------------------------------------------------ #

    def _preflight_mass_support(self) -> None:
        edges = self.inputs.binning.edges
        low, high = float(edges[0]), float(edges[-1])
        tol = self.support_occupancy_tolerance
        occ_low = float(self.hod.N_c(low)) + float(self.hod.N_s(low))
        if occ_low > tol:
            raise ValueError(
                "HOD populates halos below the lower mass support: "
                f"N_c + N_s = {occ_low:.3e} at log10M = {low:.3f} exceeds "
                f"support_occupancy_tolerance = {tol:.1e}; the binned inputs "
                "cannot represent that galaxy sample"
            )
        cov = self.inputs.coverage
        if low < cov.logM_min - 1e-12 or high > cov.logM_max + 1e-12:
            raise ValueError(
                "mass-bin edges extend outside the declared coverage "
                f"[{cov.logM_min}, {cov.logM_max}]"
            )

    def _preflight_satellites(self) -> None:
        needs_profile = bool(np.any(self.weights.W_s > 0.0))
        if needs_profile and self.profile is None:
            raise ValueError(
                "the HOD populates satellites; a satellite profile (and cosmo) "
                "is required for the one-halo term"
            )
        if self.profile is not None and self.cosmo is None:
            raise ValueError("cosmo is required whenever a profile is supplied")
        if self._radial_shape is not None and self.profile is not None:
            # refuses a profile the shape is not defined for
            nfw_concentration_ratio(self._radial_shape, self.profile)
        if self.cosmo is not None:
            validate_flat_lcdm(self.cosmo)

    def _preflight_radial_support(self) -> None:
        if not bool(np.any(self.r_valid)):
            raise ValueError(
                "no supported radial bins remain after applying the coverage "
                "and unsupported-cell policy; the requested prediction has no "
                "radial support"
            )

    # ------------------------------------------------------------------ #
    # occupation weights on the continuous mass axis
    # ------------------------------------------------------------------ #

    def _build_quadrature(self) -> tuple[FloatArray, FloatArray]:
        """Per-bin Gauss-Legendre nodes/weights, flattened to (B * n_q,)."""
        edges = self.inputs.binning.edges
        x, w = np.polynomial.legendre.leggauss(self.quadrature_points)
        lo = edges[:-1][:, None]
        hi = edges[1:][:, None]
        nodes = 0.5 * (hi - lo) * x[None, :] + 0.5 * (hi + lo)
        weights = 0.5 * (hi - lo) * w[None, :]
        return nodes.reshape(-1), weights.reshape(-1)

    def _density_on_nodes(self) -> FloatArray | None:
        cumulative = self.inputs.cumulative_n
        if cumulative is None:
            return None
        density = getattr(cumulative, "density", None)
        if callable(density):
            values = np.asarray(density(self._nodes), dtype=float)
        else:
            step = 1e-5 * float(np.min(self.inputs.binning.widths))
            upper = np.asarray(cumulative.n_greater_than(self._nodes + step))
            lower = np.asarray(cumulative.n_greater_than(self._nodes - step))
            values = (lower - upper) / (2.0 * step)
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("cumulative_n implies a non-finite or negative dn/dlog10M")
        return values

    def _bin_slices(self) -> list[slice]:
        n_q = self.quadrature_points
        return [slice(b * n_q, (b + 1) * n_q) for b in range(self.inputs.binning.n_bins)]

    def _bin_occupations(self) -> BinnedHODWeights:
        B = self.inputs.binning.n_bins
        W_c_nodes = np.asarray(self.hod.N_c(self._nodes), dtype=float)
        W_s_nodes = np.asarray(self.hod.N_s(self._nodes), dtype=float)
        if not np.all(np.isfinite(W_c_nodes)) or not np.all(np.isfinite(W_s_nodes)):
            raise ValueError("HOD occupations must be finite on the mass support")
        if np.any(W_c_nodes < 0.0) or np.any(W_s_nodes < 0.0):
            raise ValueError("HOD occupations must be non-negative")
        if isinstance(self.hod, HOD) and self.hod.uses_default_pair_moments():
            self.hod.check_realizable(
                self._nodes, N_c=W_c_nodes, N_s=W_s_nodes
            )
        W_c = np.empty(B)
        W_s = np.empty(B)
        c_range = np.empty((B, 2))
        s_range = np.empty((B, 2))
        if self.occupation_weighting == "cumulative-quadrature":
            nu = self._node_density
            for b, sl in enumerate(self._bin_slices()):
                measure = self._node_weights[sl] * nu[sl]
                norm = float(np.sum(measure))
                if norm <= 0.0:
                    raise ValueError(f"bin {b} carries no abundance measure")
                W_c[b] = float(np.sum(measure * W_c_nodes[sl])) / norm
                W_s[b] = float(np.sum(measure * W_s_nodes[sl])) / norm
                c_range[b] = (W_c_nodes[sl].min(), W_c_nodes[sl].max())
                s_range[b] = (W_s_nodes[sl].min(), W_s_nodes[sl].max())
            method = "cumulative-quadrature"
        else:
            midpoints = 0.5 * (
                self.inputs.binning.edges[:-1] + self.inputs.binning.edges[1:]
            )
            W_c = np.asarray(self.hod.N_c(midpoints), dtype=float)
            W_s = np.asarray(self.hod.N_s(midpoints), dtype=float)
            for b, sl in enumerate(self._bin_slices()):
                c_range[b] = (W_c_nodes[sl].min(), W_c_nodes[sl].max())
                s_range[b] = (W_s_nodes[sl].min(), W_s_nodes[sl].max())
            method = "cell-constant"
        sigma_c, sigma_s = self._bin_dispersions(W_c_nodes, W_s_nodes)
        return BinnedHODWeights(
            W_c=W_c,
            W_s=W_s,
            sigma_c_sq=sigma_c,
            sigma_s_sq=sigma_s,
            W_c_range=c_range,
            W_s_range=s_range,
            method=method,
        )

    def _dispersions_on_nodes(self) -> tuple[FloatArray, FloatArray] | None:
        provider = self._dispersions_input
        if provider is None or isinstance(provider, PerBinVelocityDispersions):
            return None
        require_provider_signature(provider, "dispersions", ("logM",))
        evaluated = provider.evaluate(logM=self._nodes)
        if not isinstance(evaluated, GalaxyVelocityDispersions):
            raise TypeError(
                "velocity dispersion provider must return GalaxyVelocityDispersions"
            )
        sigma_c = validate_variance(
            "sigma_c_sq", np.asarray(evaluated.sigma_c_sq, dtype=float), self.tolerance
        )
        sigma_s = validate_variance(
            "sigma_s_sq", np.asarray(evaluated.sigma_s_sq, dtype=float), self.tolerance
        )
        return sigma_c, sigma_s

    def _bin_dispersions(
        self, W_c_nodes: FloatArray, W_s_nodes: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        B = self.inputs.binning.n_bins
        provider = self._dispersions_input
        if provider is None:
            zeros = np.zeros(B)
            return zeros, zeros.copy()
        if isinstance(provider, PerBinVelocityDispersions):
            if provider.sigma_c_sq.size != B:
                raise ValueError("PerBinVelocityDispersions size must match the bins")
            return provider.sigma_c_sq.copy(), provider.sigma_s_sq.copy()
        nu = self._node_density
        if self.occupation_weighting == "cell-constant" or nu is None:
            midpoints = 0.5 * (
                self.inputs.binning.edges[:-1] + self.inputs.binning.edges[1:]
            )
            evaluated = provider.evaluate(logM=midpoints)
            sigma_c = validate_variance(
                "sigma_c_sq", np.asarray(evaluated.sigma_c_sq, dtype=float), self.tolerance
            )
            sigma_s = validate_variance(
                "sigma_s_sq", np.asarray(evaluated.sigma_s_sq, dtype=float), self.tolerance
            )
            return sigma_c, sigma_s
        sigma_c_nodes, sigma_s_nodes = self._sigma_nodes
        sigma_c = np.zeros(B)
        sigma_s = np.zeros(B)
        for b, sl in enumerate(self._bin_slices()):
            measure = self._node_weights[sl] * nu[sl]
            for out, occ_nodes, sig_nodes in (
                (sigma_c, W_c_nodes, sigma_c_nodes),
                (sigma_s, W_s_nodes, sigma_s_nodes),
            ):
                weight = measure * occ_nodes[sl]
                norm = float(np.sum(weight))
                if norm > 0.0:
                    out[b] = float(np.sum(weight * sig_nodes[sl])) / norm
        return sigma_c, sigma_s

    # ------------------------------------------------------------------ #
    # number densities
    # ------------------------------------------------------------------ #

    def _number_densities(self) -> tuple[float, float, float]:
        n_bin = self.inputs.n_bin
        n_c = float(np.sum(n_bin * self.weights.W_c))
        n_s = float(np.sum(n_bin * self.weights.W_s))
        return n_c, n_s, n_c + n_s

    def number_densities(self) -> tuple[float, float, float]:
        """Return ``(n_c, n_s, n_g)`` in (Mpc/h)^-3."""
        return self.n_c, self.n_s, self.n_g

    # ------------------------------------------------------------------ #
    # pair factors, statuses, policies
    # ------------------------------------------------------------------ #

    def _pair_factor_and_masks(self):
        tables = self.inputs.tables
        status = tables.status
        is_valid = status == CellStatus.VALID
        is_excluded = status == CellStatus.EXCLUDED
        is_lost = ~(is_valid | is_excluded)

        xi = np.asarray(tables.xi_hh, dtype=float)
        pair_factor = np.zeros_like(xi)
        with np.errstate(invalid="ignore"):
            pair_factor[is_valid] = 1.0 + xi[is_valid]
        scale = max(1.0, float(np.max(np.abs(pair_factor), initial=0.0)))
        minimum = float(np.min(pair_factor, initial=0.0))
        if minimum < -self.tolerance * scale:
            raise ValueError(
                f"xi_hh contains materially negative 1 + xi_hh ({minimum:.6g}) "
                "inside VALID cells"
            )
        if minimum < 0.0:
            warnings.warn(
                "roundoff-level negative 1 + xi_hh inside VALID cells was set "
                "to zero after passing the tolerance check",
                RuntimeWarning,
                stacklevel=3,
            )
            pair_factor = np.where(pair_factor < 0.0, 0.0, pair_factor)

        lost_in_slab = np.any(is_lost, axis=(0, 1))
        dropped_weight = np.zeros(xi.shape[2])
        if self.unsupported_cells == "raise":
            if bool(np.any(is_lost)):
                counts_missing = int(np.sum(status == CellStatus.MISSING))
                counts_trimmed = int(np.sum(status == CellStatus.TRIMMED))
                raise ValueError(
                    "binned inputs contain unsupported cells "
                    f"({counts_missing} MISSING, {counts_trimmed} TRIMMED) and "
                    "unsupported_cells='raise' was requested"
                )
            r_valid = np.ones(xi.shape[2], dtype=bool)
        elif self.unsupported_cells == "mask-r":
            r_valid = ~lost_in_slab
        else:  # drop-with-budget
            # a radial bin in which EVERY cell is lost has nothing to sum: it
            # stays unsupported (a fully trimmed slab is not a zero)
            r_valid = ~np.all(is_lost, axis=(0, 1))
            w_c = self.inputs.n_bin * self.weights.W_c
            w_s = self.inputs.n_bin * self.weights.W_s
            for ir in np.nonzero(lost_in_slab)[0]:
                slab_lost = is_lost[:, :, ir]
                finite_pf = pair_factor[:, :, ir][is_valid[:, :, ir]]
                cap = float(np.max(finite_pf, initial=1.0))
                bound = 0.0
                for x_name, y_name in (("c", "c"), ("c", "s"), ("s", "c"), ("s", "s")):
                    wx = w_c if x_name == "c" else w_s
                    wy = w_c if y_name == "c" else w_s
                    bound += float(np.sum(wx[:, None] * wy[None, :] * slab_lost)) * cap
                dropped_weight[ir] = bound
        return pair_factor, is_valid, r_valid, dropped_weight

    # ------------------------------------------------------------------ #
    # two-halo channel sums
    # ------------------------------------------------------------------ #

    def _channel_weights(self, name: str) -> tuple[FloatArray, FloatArray]:
        x_type, y_type = _CHANNEL_TYPES[name]
        w_c = self.inputs.n_bin * self.weights.W_c
        w_s = self.inputs.n_bin * self.weights.W_s
        wx = w_c if x_type == "c" else w_s
        wy = w_c if y_type == "c" else w_s
        return wx, wy

    def _channel_residual(self, name: str) -> FloatArray:
        x_type, y_type = _CHANNEL_TYPES[name]
        sig = {"c": self.weights.sigma_c_sq, "s": self.weights.sigma_s_sq}
        return sig[x_type][:, None, None] + sig[y_type][None, :, None]

    def _satellite_fourth_excess(self) -> FloatArray | None:
        """Per bin, what a radial shape adds to a satellite's own fourth moment; ``None`` without one.

        ``sigma_s_sq[b]**2 * (<S^4>_b - 1)`` with ``<S^4>_b`` the mean of
        ``<S^4>`` of the haloes of the bin, weighted with their abundance and
        satellite occupation on the quadrature nodes; without a cumulative
        mass function, ``<S^4>`` at the bin midpoint. Used by the two-halo
        fourth moments. Like the two-halo dressing itself it takes one
        variance for a bin: the spread of ``sigma_s_sq`` and its correlation
        with ``<S^4>`` inside a bin are not represented.
        """
        if self._radial_shape is None or self.profile is None:
            return None
        if self._fourth_excess_cache is not None:
            return self._fourth_excess_cache
        edges = self.inputs.binning.edges
        n_bins = self.inputs.binning.n_bins
        z = float(self.inputs.coverage.redshift)
        if self._node_density is None:
            nodes = 0.5 * (edges[:-1] + edges[1:])
            slices = [slice(b, b + 1) for b in range(n_bins)]
            measure = np.asarray(self.inputs.n_bin, dtype=float)
        else:
            nodes = self._nodes
            slices = self._bin_slices()
            measure = self._node_weights * self._node_density
        occupation = np.asarray(self.hod.N_s(nodes), dtype=float)
        concentration, _ = self.profile.c_and_R(nodes, z, self.cosmo)
        eta = nfw_concentration_ratio(self._radial_shape, self.profile)
        fourth = jeans_shape_fourth_moment(np.asarray(concentration, dtype=float) / eta, eta)
        mean_fourth = np.ones(n_bins)
        for b, section in enumerate(slices):
            weight = measure[section] * occupation[section]
            norm = float(np.sum(weight))
            if norm > 0.0:
                mean_fourth[b] = float(np.sum(weight * fourth[section])) / norm
        self._fourth_excess_cache = self.weights.sigma_s_sq**2 * (mean_fourth - 1.0)
        return self._fourth_excess_cache

    def _channel_excess(self, name: str) -> FloatArray | None:
        """``(B, B, 1)`` excess of the pair residual's fourth moment for a channel; ``None`` without a shape."""
        excess_s = self._satellite_fourth_excess()
        if excess_s is None or name == "cc":
            return None
        x_type, y_type = _CHANNEL_TYPES[name]
        zeros = np.zeros_like(excess_s)
        first = excess_s if x_type == "s" else zeros
        second = excess_s if y_type == "s" else zeros
        return first[:, None, None] + second[None, :, None]

    def _dressed_raw_fields(self, name: str) -> dict[str, FloatArray]:
        """Residual-dressed raw galaxy moments per cell (host-centre algebra).

        Shares :func:`annyun.velocity.dress_with_isotropic_residual`
        with the point-grid model, so the two paths cannot drift apart, with
        the per-bin residual ``sigma_X^2[b1] + sigma_Y^2[b2]``. Values on
        non-contributing cells are zeroed after the fact; they multiply an
        exactly zero pair weight and never influence any sum.
        """
        tables = self.inputs.tables
        names = ("m10", "c20", "c02")
        if tables.has_higher_order:
            names += _HIGHER_NAMES
        central = {
            key: np.asarray(getattr(tables, key), dtype=float) for key in names
        }
        with np.errstate(invalid="ignore"):
            raw = dress_with_isotropic_residual(
                central, self._channel_residual(name), self._channel_excess(name)
            )
            raw_names = ("m10", "m20", "m02")
            if raw.has_higher_order:
                raw_names += ("m30", "m12", "m40", "m22", "m04")
            fields = {
                f"J{raw_name[1:]}": getattr(raw, raw_name)
                for raw_name in raw_names
            }
        contributing = self._contributing
        return {
            key: np.where(contributing, value, 0.0) for key, value in fields.items()
        }

    def satellite_offset_kernels(self) -> _IsotropicSatelliteOffsetKernels:
        """Occupation-averaged per-bin satellite offset kernels on ``offset_grid``.

        Each bin's profile is the ``dn/dlog10M * N_s`` weighted mean of the
        satellite profile over the bin's quadrature nodes (the tagged
        cell-constant route uses the bin midpoint), normalised on the grid;
        the compact support is the largest halo radius of the bin.  These
        are the kernels of the finite-profile two-halo velocity geometry and
        are exposed so that a caller convolving the pair density on its own
        (Freyja's xi-only density route) uses identical kernels.
        """
        if self._offset_kernels_cache is not None:
            return self._offset_kernels_cache
        if self.profile is None or self.cosmo is None:
            raise ValueError("satellite offset kernels require profile and cosmo")
        y_min, y_max, y_size = self.offset_grid
        y = np.geomspace(y_min, y_max, y_size)
        k = paired_k_from_r(y)
        edges = self.inputs.binning.edges
        n_bins = self.inputs.binning.n_bins
        z = float(self.inputs.coverage.redshift)
        if self._node_density is None:
            nodes = 0.5 * (edges[:-1] + edges[1:])
            slices = [slice(b, b + 1) for b in range(n_bins)]
            measure = np.asarray(self.inputs.n_bin, dtype=float)
        else:
            nodes = self._nodes
            slices = self._bin_slices()
            measure = self._node_weights * self._node_density
        occupation = np.asarray(self.hod.N_s(nodes), dtype=float)
        node_u_y = np.asarray(self.profile.u_r(y, nodes, z, self.cosmo), dtype=float)
        node_u_k = np.asarray(self.profile.u_k(k, nodes, z, self.cosmo), dtype=float)
        u_y = np.zeros((n_bins, y.size))
        u_k = np.ones((n_bins, k.size))
        halo_radius = np.zeros(n_bins)
        for b, section in enumerate(slices):
            weight = measure[section] * occupation[section]
            norm = float(np.sum(weight))
            if norm <= 0.0:
                continue
            u_y[b] = np.einsum("m,mr->r", weight / norm, node_u_y[section])
            u_k[b] = np.einsum("m,mk->k", weight / norm, node_u_k[section])
            _, radii = self.profile.c_and_R(
                np.concatenate((nodes[section], [edges[b + 1]])), z, self.cosmo
            )
            halo_radius[b] = float(np.max(np.asarray(radii, dtype=float)))
        self._offset_kernels_cache = _IsotropicSatelliteOffsetKernels(
            y=y,
            k=k,
            u_s_y=u_y,
            u_s_k=u_k,
            halo_radius=halo_radius,
            normalization_tolerance=self.geometry_normalization_tolerance,
            negative_tolerance=self.geometry_negative_kernel_tolerance,
        )
        return self._offset_kernels_cache

    def _two_halo_channels(self) -> OrderedPairVelocityMoments:
        if self.profile_geometry == "convolved_fourth_order":
            return self._convolved_two_halo_channels()
        return self._host_center_two_halo_channels()

    def _convolved_two_halo_channels(self) -> OrderedPairVelocityMoments:
        """Finite-profile satellite channels; ``cc`` has no offsets and keeps the host-centre sum."""
        host = self._host_center_two_halo_channels()
        tables = self.inputs.tables
        if not bool(np.any(self.weights.W_s > 0.0)):
            return host
        kernels = self.satellite_offset_kernels()
        pair_factor = self._pair_factor * self.r_valid[None, None, :]
        moments = HaloPairMoments(
            **{name: np.asarray(getattr(tables, name), dtype=float) for name in _MOMENT_NAMES}
        )
        sigma = {"c": self.weights.sigma_c_sq, "s": self.weights.sigma_s_sq}
        excess = {"c": None, "s": self._satellite_fourth_excess()}
        channels: dict[str, PairwiseVelocityMoments] = {"cc": host.cc}
        for name in ("cs", "ss"):
            wx, wy = self._channel_weights(name)
            x_type, y_type = _CHANNEL_TYPES[name]
            channels[name] = convolved_binned_two_halo_channel(
                name=name,
                r=tables.r,
                pair_factor=pair_factor,
                valid=self._contributing & self.r_valid[None, None, :],
                halo_moments=moments,
                weight_1=wx,
                weight_2=wy,
                sigma_1_sq=sigma[x_type],
                sigma_2_sq=sigma[y_type],
                offset_kernels=kernels,
                tolerance=self.tolerance,
                mu_order=self.geometry_mu_order,
                radius_chunk_size=self.geometry_radius_chunk_size,
                method=self.geometry_method,
                operator_cache=self.geometry_operator_cache,
                kernel_batch_size=self.geometry_kernel_batch_size,
                assumptions=self._assumptions(),
                excess_1=excess[x_type],
                excess_2=excess[y_type],
            )
        # Symmetric tables, symmetric kernels and swapped weights make ``sc``
        # the exact mirror of ``cs``; the ordered-pair factor of two comes from
        # summing both, as in the host-centre path.
        cs = channels["cs"]
        channels["sc"] = moments_from_densities(
            cs.D, cs.J10, cs.J20, cs.J02,
            J30=cs.J30, J12=cs.J12, J40=cs.J40, J22=cs.J22, J04=cs.J04,
            tolerance=self.tolerance, r=tables.r, pair_channel="sc", halo_term="2h",
            assumptions=dict(cs.assumptions),
        )
        return OrderedPairVelocityMoments(**channels)

    def _host_center_two_halo_channels(self) -> OrderedPairVelocityMoments:
        tables = self.inputs.tables
        r = tables.r
        channels: dict[str, PairwiseVelocityMoments] = {}
        for name in _CHANNELS:
            wx, wy = self._channel_weights(name)
            weight = wx[:, None, None] * wy[None, :, None] * self._pair_factor
            weight = weight * self.r_valid[None, None, :]
            D = np.einsum("abr->r", weight)
            raw_fields = self._dressed_raw_fields(name)
            densities = {
                key: np.einsum("abr,abr->r", weight, value)
                for key, value in raw_fields.items()
            }
            higher = (
                {key: densities[key] for key in ("J30", "J12", "J40", "J22", "J04")}
                if tables.has_higher_order
                else {}
            )
            channels[name] = moments_from_densities(
                D,
                densities["J10"],
                densities["J20"],
                densities["J02"],
                **higher,
                tolerance=self.tolerance,
                r=r,
                pair_channel=name,
                halo_term="2h",
                assumptions=self._assumptions(),
            )
        return OrderedPairVelocityMoments(**channels)

    # ------------------------------------------------------------------ #
    # one-halo term (continuous-mass exact route)
    # ------------------------------------------------------------------ #

    def _one_halo_channels(self) -> OrderedPairVelocityMoments:
        tables = self.inputs.tables
        r = tables.r
        include_higher = tables.has_higher_order
        if self.profile is None:
            zero = _zero_moments(
                np.zeros(r.size),
                self.tolerance,
                r=r,
                pair_channel="cc",
                halo_term="1h",
                include_higher_order=include_higher,
            )
            return OrderedPairVelocityMoments(
                cc=zero,
                cs=_zero_moments(np.zeros(r.size), self.tolerance, r=r,
                                 pair_channel="cs", halo_term="1h",
                                 include_higher_order=include_higher),
                sc=_zero_moments(np.zeros(r.size), self.tolerance, r=r,
                                 pair_channel="sc", halo_term="1h",
                                 include_higher_order=include_higher),
                ss=_zero_moments(np.zeros(r.size), self.tolerance, r=r,
                                 pair_channel="ss", halo_term="1h",
                                 include_higher_order=include_higher),
            )
        nu = self._node_density
        if nu is None:
            raise ValueError(
                "the one-halo term requires inputs.cumulative_n (exact "
                "continuous-mass route); no binned one-halo approximation is "
                "provided by design"
            )
        z = self.inputs.coverage.redshift
        nodes = self._nodes
        measure = self._node_weights * nu
        NcNs = np.asarray(self.hod.NcNs(nodes), dtype=float)
        NsNs_m1 = np.asarray(self.hod.NsNs_minus_1(nodes), dtype=float)
        u_r = np.asarray(self.profile.u_r(r, nodes, z, self.cosmo), dtype=float)
        lambda_ss = self._lambda_ss(r, nodes, z)
        if self._sigma_nodes is not None:
            sigma_c_nodes, sigma_s_nodes = self._sigma_nodes
        else:
            sigma_c_nodes = np.repeat(self.weights.sigma_c_sq, self.quadrature_points)
            sigma_s_nodes = np.repeat(self.weights.sigma_s_sq, self.quadrature_points)
        sigma_cs = sigma_c_nodes + sigma_s_nodes
        sigma_ss = 2.0 * sigma_s_nodes
        shape = None
        if self._radial_shape is not None:
            # the satellites' variance depends on their place: its moments over
            # the pairs at each separation, halo by halo on the mass nodes
            shape = profile_shape_moments(
                self._radial_shape,
                self.profile,
                r=r,
                logM=nodes,
                z=z,
                cosmo=self.cosmo,
                quadrature_points=self.one_halo_quadrature_points,
            )

        def channel(name: str, occupancy, kernel, pair_sigma_sq) -> PairwiseVelocityMoments:
            base = (measure * occupancy)[:, None] * kernel
            D = np.sum(base, axis=0) * self.r_valid
            J22 = None
            if shape is None:
                J20 = np.sum(base * pair_sigma_sq[:, None], axis=0) * self.r_valid
                if include_higher:
                    J22 = np.sum(base * (pair_sigma_sq**2)[:, None], axis=0) * self.r_valid
            else:
                variance, variance_sq = shape.pair_variance_moments(
                    name, sigma_c_nodes, sigma_s_nodes
                )
                J20 = np.sum(base * variance, axis=0) * self.r_valid
                if include_higher:
                    J22 = np.sum(base * variance_sq, axis=0) * self.r_valid
            gaussian = isotropic_gaussian_pair_densities(D, J20, J22)
            return moments_from_densities(
                D,
                gaussian["J10"],
                gaussian["J20"],
                gaussian["J02"],
                **{
                    key: gaussian[key]
                    for key in ("J30", "J12", "J40", "J22", "J04")
                    if key in gaussian
                },
                tolerance=self.tolerance,
                allow_signed_density=True,
                r=r,
                pair_channel=name,
                halo_term="1h",
                assumptions=self._assumptions(),
            )

        cs = channel("cs", NcNs, u_r, sigma_cs)
        sc = channel("sc", NcNs, u_r, sigma_cs)
        ss = channel("ss", NsNs_m1, lambda_ss, sigma_ss)
        cc = _zero_moments(
            np.zeros(r.size),
            self.tolerance,
            r=r,
            pair_channel="cc",
            halo_term="1h",
            include_higher_order=include_higher,
        )
        return OrderedPairVelocityMoments(cc=cc, cs=cs, sc=sc, ss=ss)

    def _lambda_ss(self, r: FloatArray, nodes: FloatArray, z: float) -> FloatArray:
        """Satellite-profile self-convolution by direct real-space quadrature.

        ``lambda_ss(r | M) = int d^3x u(x | M) u(|x - r| | M)``.  Unlike the
        Fourier route used by the point-grid ``HaloModel``, this kernel is
        exactly zero beyond twice the halo radius and non-negative everywhere,
        so the one-halo pair density carries no finite-window Hankel ringing on
        the coarse trust-floor radial grids typical of binned emulator inputs.

        The azimuth is analytic.  The polar integral is taken in the separation
        ``d = |x - r|`` rather than in ``mu``: since ``d dd = -r s dmu``,

            int_{-1}^{1} dmu u(d) = (1 / (r s)) int_{|r-s|}^{r+s} d u(d) dd,

        and the integrand ``d u(d)`` is bounded where ``u(d)`` alone diverges
        as ``1/d`` for an NFW cusp -- which happens whenever ``s`` approaches
        ``r`` and ``mu -> 1``.  Gauss-Legendre converges slowly through that
        integrable singularity and not at all quickly enough to justify the
        "accurate real-space alternative" this route is meant to be; in ``d``
        there is no singularity to converge through.  The upper limit is
        clipped to ``R_h`` so the integrand is continuous as well as bounded,
        and separations beyond ``2 R_h`` are skipped because the convolution
        vanishes there exactly.
        """
        n_q = self.one_halo_quadrature_points
        x_s, w_s = np.polynomial.legendre.leggauss(n_q)
        x_d, w_d = np.polynomial.legendre.leggauss(n_q)
        _, R_h = self.profile.c_and_R(nodes, z, self.cosmo)
        R_h = np.asarray(R_h, dtype=float)
        out = np.zeros((nodes.size, r.size))
        for i in range(nodes.size):
            R = float(R_h[i])
            if not np.isfinite(R) or R <= 0.0:
                continue
            supported = r < 2.0 * R
            if not np.any(supported):
                continue
            r_active = r[supported]
            # The s-integrand is only piecewise smooth: its d-limits switch
            # branch where the shells stop overlapping (s = r - R_h), where the
            # upper limit reaches R_h (s = R_h - r), and where |r - s| changes
            # sign (s = r). A single Gauss-Legendre panel across those kinks is
            # what limits this quadrature once the d-singularity is gone, so
            # integrate panel by panel; degenerate panels have zero width and
            # contribute nothing.
            breaks = np.sort(
                np.stack(
                    [
                        np.clip(R - r_active, 0.0, R),
                        np.clip(r_active, 0.0, R),
                        np.clip(r_active - R, 0.0, R),
                    ],
                    axis=1,
                ),
                axis=1,
            )
            edges = np.concatenate(
                [
                    np.zeros((r_active.size, 1)),
                    breaks,
                    np.full((r_active.size, 1), R),
                ],
                axis=1,
            )
            half_s = 0.5 * (edges[:, 1:] - edges[:, :-1])
            middle_s = 0.5 * (edges[:, 1:] + edges[:, :-1])
            s = (
                middle_s[:, :, None] + half_s[:, :, None] * x_s[None, None, :]
            ).reshape(r_active.size, -1)
            ws = (half_s[:, :, None] * w_s[None, None, :]).reshape(
                r_active.size, -1
            )
            s_safe = np.where(s > 0.0, s, 1.0)
            u_s = np.asarray(
                self.profile.u_r(s.ravel(), nodes[i : i + 1], z, self.cosmo),
                dtype=float,
            )[0].reshape(s.shape)
            lower = np.abs(r_active[:, None] - s)
            upper = np.minimum(r_active[:, None] + s, R)
            overlaps = upper > lower
            half = 0.5 * (upper - lower)
            middle = 0.5 * (upper + lower)
            separation = middle[:, :, None] + half[:, :, None] * x_d[None, None, :]
            u_d = np.asarray(
                self.profile.u_r(
                    separation.ravel(), nodes[i : i + 1], z, self.cosmo
                ),
                dtype=float,
            )[0].reshape(separation.shape)
            polar = half * ((separation * u_d) @ w_d)
            polar = np.where(overlaps, polar, 0.0) / (
                r_active[:, None] * s_safe
            )
            out[i, supported] = 2.0 * np.pi * np.sum(
                ws * s**2 * u_s * polar, axis=1
            )
        return out

    # ------------------------------------------------------------------ #
    # public results
    # ------------------------------------------------------------------ #

    def _assumptions(self) -> dict[str, object]:
        assumptions: dict[str, object] = {
            "mass_representation": "binned",
            "occupation_weighting": self.weights.method,
            "unsupported_cells": self.unsupported_cells,
            "residual_model": "independent_isotropic_gaussian",
            "profile_geometry": self.profile_geometry,
            "mass_convention": self.inputs.binning.mass_convention,
            "velocity_unit": self.inputs.velocity_unit,
            "r_convention": self.inputs.tables.r_convention,
        }
        if self._radial_shape is not None:
            assumptions["residual_model"] = PLACE_DEPENDENT_RESIDUAL_MODEL
            assumptions["satellite_radial_shape"] = self._radial_shape
            assumptions["two_halo_satellite_variance"] = (
                "halo_mean_with_fourth_moment_factor"
                if self.inputs.tables.has_higher_order
                else "halo_mean"
            )
        return assumptions

    def galaxy_velocity_moments(self) -> GalaxyVelocityMomentsResult:
        """All-galaxy pairwise velocity moments from the binned pair kernel.

        Radial bins outside the supported coverage carry zero pair density
        and are marked invalid; :attr:`r_valid` is the authoritative support
        mask and is also recorded in the result assumptions.
        """
        if self._result_cache is not None:
            return self._result_cache
        one_halo = self._one_halo_channels()
        two_halo = self._two_halo_channels()
        channels, total = combine_one_two_halo_channels(
            one_halo, two_halo, tolerance=self.tolerance
        )
        assumptions = self._assumptions()
        result = GalaxyVelocityMomentsResult(
            r=self.inputs.tables.r,
            n_c=self.n_c,
            n_s=self.n_s,
            n_g=self.n_g,
            one_halo=one_halo,
            two_halo=two_halo,
            channels=channels,
            total=total,
            profile_geometry=self.profile_geometry,
            assumptions=assumptions,
            numerical_tolerance=self.tolerance,
            support=self.r_valid.copy(),
            source="binned",
        )
        self._result_cache = result
        return result

    def galaxy_clustering(self) -> BinnedClusteringResult:
        """Galaxy ``xi_gg`` from exactly the same pair-density kernel.

        ``xi_gg = D_total / n_g**2 - 1`` on supported radial bins with
        positive density, NaN elsewhere, so the closure
        ``D = n_g**2 * (1 + xi_gg)`` holds identically by construction.
        """
        result = self.galaxy_velocity_moments()
        D_total = result.total.D
        xi_gg = np.full(D_total.shape, np.nan)
        usable = self.r_valid & (D_total > 0.0)
        xi_gg[usable] = D_total[usable] / self.n_g**2 - 1.0
        channel_D = {
            name: result.channels.channel(name).D for name in _CHANNELS
        }
        return BinnedClusteringResult(
            r=self.inputs.tables.r,
            r_valid=self.r_valid.copy(),
            n_c=self.n_c,
            n_s=self.n_s,
            n_g=self.n_g,
            xi_gg=xi_gg,
            D_total=D_total,
            channel_D=channel_D,
            coverage=self.inputs.coverage,
            assumptions=self._assumptions(),
        )

    def error_budget(self) -> BinnedErrorBudget:
        """Gruess bound on the within-cell factorization error per channel.

        ``|Cov(A, B)| <= osc(A) * osc(B) / 4`` per cell, with the occupation
        oscillation evaluated exactly from the HOD on the quadrature nodes
        and the ``xi_hh`` within-cell oscillation *estimated from adjacent
        cells* -- a rigorous bound only under that stated assumption.
        """
        tables = self.inputs.tables
        xi = np.asarray(tables.xi_hh, dtype=float)
        osc_xi = self._adjacent_cell_oscillation(xi)
        n_bin = self.inputs.n_bin
        D_abs: dict[str, FloatArray] = {}
        D_rel: dict[str, FloatArray] = {}
        result = self.galaxy_velocity_moments()
        for name in _CHANNELS:
            x_type, y_type = _CHANNEL_TYPES[name]
            rng = {"c": self.weights.W_c_range, "s": self.weights.W_s_range}
            rx, ry = rng[x_type], rng[y_type]
            osc_prod = rx[:, 1][:, None] * ry[:, 1][None, :] - (
                rx[:, 0][:, None] * ry[:, 0][None, :]
            )
            cell_bound = 0.25 * (
                (n_bin[:, None] * n_bin[None, :] * osc_prod)[:, :, None] * osc_xi
            )
            cell_bound = np.where(self._contributing, cell_bound, 0.0)
            bound = np.einsum("abr->r", cell_bound)
            D_abs[name] = bound
            channel_D = result.channels.channel(name).D
            with np.errstate(divide="ignore", invalid="ignore"):
                D_rel[name] = np.where(channel_D > 0.0, bound / channel_D, np.nan)
        D_total = result.total.D
        with np.errstate(divide="ignore", invalid="ignore"):
            dropped_fraction = np.where(
                (D_total + self._dropped_weight) > 0.0,
                self._dropped_weight / (D_total + self._dropped_weight),
                0.0,
            )
        return BinnedErrorBudget(
            r=tables.r,
            D_abs=D_abs,
            D_rel=D_rel,
            dropped_pair_fraction=dropped_fraction,
            assumptions={
                "bound": "Gruess: |Cov| <= osc(W_X W_Y) * osc(xi) / 4 per cell",
                "occupation_oscillation": "exact (HOD evaluated on quadrature nodes)",
                "within_cell_oscillation": (
                    "estimated from adjacent-cell differences of the binned "
                    "tables; the bound is rigorous only if within-cell "
                    "variation is bounded by neighbouring-cell variation"
                ),
                "dropped_pair_fraction": (
                    "upper bound on pair density removed by the "
                    "'drop-with-budget' policy; zero elsewhere"
                ),
            },
        )

    def _adjacent_cell_oscillation(self, table: FloatArray) -> FloatArray:
        """Estimate within-cell oscillation from adjacent-cell differences."""
        diffs = []
        for axis in (0, 1):
            forward = np.abs(np.diff(table, axis=axis))
            pad_lo = [(0, 0)] * 3
            pad_hi = [(0, 0)] * 3
            pad_lo[axis] = (1, 0)
            pad_hi[axis] = (0, 1)
            diffs.append(np.pad(forward, pad_lo, constant_values=np.nan))
            diffs.append(np.pad(forward, pad_hi, constant_values=np.nan))
        stacked = np.stack(diffs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            osc = np.nanmax(stacked, axis=0)
        return np.where(np.isfinite(osc), osc, 0.0)

    def liulu_ingredients(self) -> LiuluGalaxyIngredients:
        """Real-space galaxy ingredients for Liulu (no Annyun streaming code).

        Returns plain arrays: ``r``, ``xi_gg``, and the all-galaxy central
        moments, with ``valid`` marking supported positive-density bins.
        The LOS projection and redshift-space mapping are deliberately left
        to Liulu.
        """
        result = self.galaxy_velocity_moments()
        clustering = self.galaxy_clustering()
        total = result.total
        valid = self.r_valid & total.valid
        higher = total.has_higher_order
        return LiuluGalaxyIngredients(
            r=self.inputs.tables.r,
            valid=valid,
            n_g=self.n_g,
            xi_gg=clustering.xi_gg,
            m10=total.m10,
            c20=total.c20,
            c02=total.c02,
            c30=total.c30 if higher else None,
            c12=total.c12 if higher else None,
            c40=total.c40 if higher else None,
            c22=total.c22 if higher else None,
            c04=total.c04 if higher else None,
            velocity_unit=self.inputs.velocity_unit,
            conventions={
                "sign": "dv = v2 - v1; coherent infall gives m10 < 0",
                "transverse": "c02, c04, c22 are per signed transverse component",
                "pair_normalization": "ordered channels; D = n_g^2 (1 + xi_gg)",
                "r_convention": self.inputs.tables.r_convention,
                "mass_convention": self.inputs.binning.mass_convention,
                **(
                    {}
                    if self._radial_shape is None
                    else {"satellite_radial_shape": self._radial_shape}
                ),
            },
            coverage=self.inputs.coverage,
            error_budget=self.error_budget(),
            provenance=dict(self.inputs.provenance),
        )

    # ------------------------------------------------------------------ #
    # coarsening sensitivity
    # ------------------------------------------------------------------ #

    def coarsening_sensitivity(
        self, coarse_edges: ArrayLike
    ) -> CoarseningSensitivity:
        """Re-evaluate on exactly aggregated coarser bins and report deltas.

        The coarse tables are built by *exact* raw-density aggregation of the
        fine cells (the same algebra Haloemu uses), so the reported deltas
        isolate the resolution of the occupation weighting.  This is a
        sensitivity diagnostic; it makes no convergence claim.
        """
        coarse_edges = _as_1d("coarse_edges", np.asarray(coarse_edges, dtype=float), minimum_size=2)
        fine_edges = self.inputs.binning.edges
        positions = []
        for value in coarse_edges:
            matches = np.nonzero(np.abs(fine_edges - value) <= 1e-12)[0]
            if matches.size != 1:
                raise ValueError(
                    "every coarse edge must coincide with a fine bin edge; "
                    f"{value} is not on the fine grid"
                )
            positions.append(int(matches[0]))
        if positions != sorted(positions) or len(set(positions)) != len(positions):
            raise ValueError("coarse edges must be strictly increasing on the fine grid")
        coarse_inputs = _aggregate_binned_inputs(self.inputs, positions, coarse_edges)
        coarse_model = BinnedHaloModel(
            coarse_inputs,
            self.hod,
            cosmo=self.cosmo,
            profile=self.profile,
            dispersions=self._dispersions_input,
            occupation_weighting=self.occupation_weighting,
            unsupported_cells=self.unsupported_cells,
            quadrature_points=self.quadrature_points,
            tolerance=self.tolerance,
            support_occupancy_tolerance=self.support_occupancy_tolerance,
            one_halo_quadrature_points=self.one_halo_quadrature_points,
            profile_geometry=self.profile_geometry,
            offset_grid=self.offset_grid,
            geometry_mu_order=self.geometry_mu_order,
            geometry_radius_chunk_size=self.geometry_radius_chunk_size,
            geometry_normalization_tolerance=self.geometry_normalization_tolerance,
            geometry_negative_kernel_tolerance=self.geometry_negative_kernel_tolerance,
            geometry_method=self.geometry_method,
            geometry_operator_cache=self.geometry_operator_cache,
            geometry_kernel_batch_size=self.geometry_kernel_batch_size,
        )
        fine = self.galaxy_velocity_moments()
        coarse = coarse_model.galaxy_velocity_moments()
        fine_xi = self.galaxy_clustering().xi_gg
        coarse_xi = coarse_model.galaxy_clustering().xi_gg
        common = self.r_valid & coarse_model.r_valid
        deltas: dict[str, FloatArray] = {
            "n_g": np.asarray([self.n_g - coarse_model.n_g]),
            "xi_gg": np.where(common, fine_xi - coarse_xi, np.nan),
        }
        for name in _MOMENT_NAMES:
            fine_values = getattr(fine.total, name)
            coarse_values = getattr(coarse.total, name)
            if fine_values is None or coarse_values is None:
                continue
            deltas[name] = np.where(common, fine_values - coarse_values, np.nan)
        return CoarseningSensitivity(
            fine_edges=fine_edges.copy(),
            coarse_edges=coarse_edges.copy(),
            r=self.inputs.tables.r,
            r_valid=common,
            deltas=deltas,
            convergence_claim=False,
            metadata={
                "kind": "coarsening-sensitivity",
                "note": (
                    "differences between bin resolutions bound neither the "
                    "fine-bin error nor the continuum limit; treat as a "
                    "sensitivity estimate only"
                ),
            },
        )


def _aggregate_binned_inputs(
    inputs: BinnedHaloInputs, positions: list[int], coarse_edges: FloatArray
) -> BinnedHaloInputs:
    """Exactly aggregate fine binned inputs onto coarser edges.

    Aggregation is performed at raw pair-density level with ordered weights
    ``n_b1 n_b2 (1 + xi)``: pair counts and raw moment densities add, and the
    coarse central moments are recovered about the coarse pair-weighted mean.
    Coarse cell status: MISSING if any fine cell is MISSING, else TRIMMED if
    any is TRIMMED, else EXCLUDED if all are EXCLUDED, else VALID.
    """
    tables = inputs.tables
    n_fine = inputs.n_bin
    B_coarse = len(positions) - 1
    r_size = tables.r.size
    groups = [slice(positions[i], positions[i + 1]) for i in range(B_coarse)]
    n_coarse = np.array([float(np.sum(n_fine[g])) for g in groups])

    status_f = tables.status
    is_valid = status_f == CellStatus.VALID
    is_excluded = status_f == CellStatus.EXCLUDED
    pair_weight = np.zeros(status_f.shape)
    xi_f = np.asarray(tables.xi_hh, dtype=float)
    pair_weight[is_valid] = np.maximum(
        (n_fine[:, None, None] * n_fine[None, :, None] * (1.0 + xi_f))[is_valid], 0.0
    )

    raw_fine: dict[str, FloatArray] = {}
    if tables.has_higher_order:
        raw = central_to_raw_moments(
            m10=tables.m10, c20=tables.c20, c02=tables.c02,
            c30=tables.c30, c12=tables.c12, c40=tables.c40,
            c22=tables.c22, c04=tables.c04,
        )
        raw_names = ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
    else:
        raw = central_to_raw_moments(m10=tables.m10, c20=tables.c20, c02=tables.c02)
        raw_names = ("m10", "m20", "m02")
    for name in raw_names:
        raw_fine[name] = np.where(is_valid, np.asarray(getattr(raw, name), dtype=float), 0.0)

    status_c = np.zeros((B_coarse, B_coarse, r_size), dtype=np.int64)
    xi_c = np.full((B_coarse, B_coarse, r_size), np.nan)
    raw_c = {name: np.full((B_coarse, B_coarse, r_size), np.nan) for name in raw_names}
    for a, ga in enumerate(groups):
        for b, gb in enumerate(groups):
            block_status = status_f[ga, gb, :]
            any_missing = np.any(block_status == CellStatus.MISSING, axis=(0, 1))
            any_trimmed = np.any(block_status == CellStatus.TRIMMED, axis=(0, 1))
            all_excluded = np.all(block_status == CellStatus.EXCLUDED, axis=(0, 1))
            cell = np.where(
                any_missing,
                int(CellStatus.MISSING),
                np.where(
                    any_trimmed,
                    int(CellStatus.TRIMMED),
                    np.where(all_excluded, int(CellStatus.EXCLUDED), int(CellStatus.VALID)),
                ),
            )
            status_c[a, b, :] = cell
            w_block = pair_weight[ga, gb, :]
            w_sum = np.sum(w_block, axis=(0, 1))
            denom = n_coarse[a] * n_coarse[b]
            usable = cell == CellStatus.VALID
            xi_c[a, b, usable] = w_sum[usable] / denom - 1.0
            excluded_cell = cell == CellStatus.EXCLUDED
            xi_c[a, b, excluded_cell] = -1.0
            positive = usable & (w_sum > 0.0)
            for name in raw_names:
                numer = np.sum(w_block * raw_fine[name][ga, gb, :], axis=(0, 1))
                values = raw_c[name][a, b, :]
                values[positive] = numer[positive] / w_sum[positive]
                zero_weight = usable & ~positive
                values[zero_weight] = 0.0
                raw_c[name][a, b, :] = values

    central_kwargs = {name: raw_c[name] for name in raw_names}
    with np.errstate(invalid="ignore"):
        central = raw_to_central_moments(**central_kwargs)
    moment_tables: dict[str, FloatArray | None] = {
        "m10": np.asarray(central.m10, dtype=float),
        "c20": np.asarray(central.c20, dtype=float),
        "c02": np.asarray(central.c02, dtype=float),
    }
    for name in _HIGHER_NAMES:
        values = getattr(central, name)
        moment_tables[name] = None if values is None else np.asarray(values, dtype=float)

    coarse_tables = BinnedHaloPairTables(
        r=tables.r,
        xi_hh=xi_c,
        status=status_c,
        r_edges=tables.r_edges,
        r_convention=tables.r_convention,
        symmetry_tolerance=tables.symmetry_tolerance,
        exclusion_tolerance=max(tables.exclusion_tolerance, 1e-12),
        **moment_tables,
    )
    return BinnedHaloInputs(
        binning=MassBinning(
            edges=coarse_edges, mass_convention=inputs.binning.mass_convention
        ),
        n_bin=n_coarse,
        tables=coarse_tables,
        coverage=inputs.coverage,
        velocity_unit=inputs.velocity_unit,
        cumulative_n=inputs.cumulative_n,
        provenance={**dict(inputs.provenance), "aggregated_from_fine_edges": True},
        n_bin_consistency_rtol=inputs.n_bin_consistency_rtol,
    )
