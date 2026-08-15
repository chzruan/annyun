"""Reference adapter: Haloemu registry products -> :class:`BinnedHaloInputs`.

This is an optional *convenience* adapter for research use.  In the pipeline
architecture the production boundary adapters (and their provenance
management) are owned by Freyja; Annyun only defines and validates the typed
:class:`annyun.binned.BinnedHaloInputs` contract.  Nothing here modifies
Haloemu or its artifacts; every call is a read-only registry prediction.

What the adapter does
---------------------
- ``vel_binned``: all eight conditional pairwise-velocity moments on the
  requested mass edges (which must lie on Haloemu's ``FINE_EDGES``), the
  wide-r grid (37 arithmetic bin midpoints), per-bin abundances, and the
  aggregation ``weight_sum``.
- ``xi_hh`` (exact-bin route): evaluated at the same radii where the
  ``xi_mm`` support allows; radial bins outside that support, or below
  ``trust_r_min``, are declared ``TRIMMED`` for the whole slab.
- ``hmf``: wrapped as a :class:`HaloemuCumulativeMassFunction` so the model
  can use the exact continuous-mass occupation route; its edge differences
  are verified against ``vel_binned``'s ``n_bin``, re-binned from the fine
  grid onto the requested edges (``vel_binned`` always reports ``n_bin`` on
  ``FINE_EDGES``, whatever binning was asked for).

Status classification of emulator NaNs (never silently zeroed):
- a radial slab that is entirely NaN, below ``trust_r_min``, or outside the
  ``xi_mm`` support -> ``TRIMMED``;
- a NaN cell inside a supported slab at ``r`` below the halo-exclusion wedge
  scale ``1.5 * (R200c(M1_hi) + R200c(M2_hi))`` (the geometry used by
  Haloemu's small-r training mask) -> ``EXCLUDED`` with ``xi_hh := -1``,
  recorded in the coverage flags, when ``wedge_policy="exclude"``;
- any other NaN cell -> ``MISSING`` (handled by the model's
  ``unsupported_cells`` policy).

Degraded-input handling is loud: a non-native ``c12`` route raises by
default (``on_degraded_c12="warn"`` downgrades to a ``RuntimeWarning`` plus
a coverage flag), and an incomplete higher-moment set drops the entire
higher group with a ``RuntimeWarning`` and a coverage flag, falling back to
a second-order-only contract.

Units and conventions are inherited from Haloemu and re-declared on the
typed inputs: masses ``log10(Mtot / (Msun/h))`` (MG-GLAM ``Mtot``; not a
spherical-overdensity mass), distances Mpc/h, velocities km/s, pair sign
``dv = v2 - v1`` with infall ``m10 < 0``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .binned import (
    BinnedCoverage,
    BinnedHaloInputs,
    BinnedHaloPairTables,
    CellStatus,
    MassBinning,
)

FloatArray = NDArray[np.float64]

_MOMENTS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")
_HIGHER = ("c30", "c12", "c40", "c22", "c04")
_RHO_CRIT_0 = 2.77536627e11  # (Msun/h) / (Mpc/h)^3


@dataclass(frozen=True)
class HaloemuCumulativeMassFunction:
    """Cumulative ``n(>log10 M)`` backed by the Haloemu ``hmf`` artifact.

    ``n_greater_than`` delegates to Haloemu's own ``nbar_from_hmf_artifact``
    (PCHIP within the trained range, controlled tail above the cap), so the
    values are bit-identical to the abundances Haloemu uses internally for
    its pair weights.  ``density`` is a centred finite difference with step
    ``derivative_step`` dex (documented approximation; the interpolant is
    smooth and monotone).
    """

    artifact: object
    theta: tuple[float, ...]
    derivative_step: float = 1e-4

    def n_greater_than(self, logM) -> FloatArray:
        from haloemu.properties.bias_differential.nbar import nbar_from_hmf_artifact

        array = np.atleast_1d(np.asarray(logM, dtype=float))
        values = np.asarray(
            nbar_from_hmf_artifact(self.artifact, list(self.theta), array), dtype=float
        )
        return values.reshape(np.shape(np.asarray(logM, dtype=float)))

    def density(self, logM) -> FloatArray:
        step = float(self.derivative_step)
        x = np.asarray(logM, dtype=float)
        # keep the finite-difference stencil inside the artifact's hard lower
        # support edge (the tail extension covers the upper side)
        lower_support = float(np.asarray(self.artifact.coord, dtype=float)[0])
        x_lo = np.maximum(x - step, lower_support)
        x_hi = x_lo + 2.0 * step
        n_lo = self.n_greater_than(x_lo)
        n_hi = self.n_greater_than(x_hi)
        return (n_lo - n_hi) / (x_hi - x_lo)


def _r200c_comoving(logM: FloatArray, omega_m: float, z: float) -> FloatArray:
    """Comoving R200c in Mpc/h (the wedge-mask geometry scale)."""
    e_sq = omega_m * (1.0 + z) ** 3 + (1.0 - omega_m)
    mass = 10.0 ** np.asarray(logM, dtype=float)
    r_phys = (3.0 * mass / (4.0 * np.pi * 200.0 * _RHO_CRIT_0 * e_sq)) ** (1.0 / 3.0)
    return r_phys * (1.0 + z)


def _rebin_fine_n_bin(
    fine_n_bin: FloatArray, fine_edges: Sequence[float], edges: FloatArray,
    *, atol: float = 1e-9,
) -> FloatArray:
    """Sum Haloemu's fine-grid bin abundances onto the requested edges.

    ``vel_binned`` always returns ``n_bin`` on ``FINE_EDGES`` -- it is the
    internal aggregation weight, not a description of the requested
    binning -- so it must be re-binned before it can be handed to
    :class:`BinnedHaloInputs`, which requires one entry per requested bin.

    Every requested edge lies on the fine grid (``vel_binned`` raises
    otherwise), so each requested bin is a union of whole fine bins and
    this sum is exact: it telescopes to ``n(>edge_lo) - n(>edge_hi)``
    evaluated at the same abundances the aggregation weights were built
    from, which is what keeps the ``cumulative_n`` consistency check in
    :class:`BinnedHaloInputs` satisfied to machine precision.
    """
    fine = np.asarray(fine_edges, dtype=float)
    fine_n_bin = np.asarray(fine_n_bin, dtype=float)
    if fine_n_bin.size != fine.size - 1:
        raise ValueError(
            f"Haloemu n_bin has {fine_n_bin.size} entries for "
            f"{fine.size - 1} fine bins"
        )
    # snap each requested edge to its fine-grid index
    right = np.clip(np.searchsorted(fine, edges), 0, fine.size - 1)
    left = np.maximum(right - 1, 0)
    idx = np.where(
        np.abs(fine[left] - edges) <= np.abs(fine[right] - edges), left, right
    )
    off_grid = np.abs(fine[idx] - edges) > atol
    if np.any(off_grid):
        raise ValueError(
            "mass edges are not on Haloemu's fine grid: "
            f"{edges[off_grid].tolist()}"
        )
    if np.any(np.diff(idx) < 1):
        raise ValueError("each mass bin must span at least one whole fine bin")
    cumulative = np.concatenate([[0.0], np.cumsum(fine_n_bin)])
    return cumulative[idx[1:]] - cumulative[idx[:-1]]


def build_binned_inputs_from_haloemu(
    *,
    gravity: str,
    redshift: float,
    theta: Sequence[float],
    registry=None,
    mass_edges: Sequence[float] | None = None,
    trust_r_min: float = 3.0,
    on_degraded_c12: Literal["raise", "warn"] = "raise",
    wedge_policy: Literal["exclude", "missing"] = "exclude",
) -> BinnedHaloInputs:
    """Fetch one gravity/redshift/cosmology realization as typed binned inputs.

    Parameters
    ----------
    gravity : {"LCDM", "fRn1"}
        Haloemu gravity key.
    redshift : float
        Snapshot redshift (the binned suite is trained at z = 0.25).
    theta : sequence of float
        Raw cosmology vector in the artifacts' ``theta_keys`` order
        (LCDM: ``Omega_m, h, n_s, S_8``; fRn1 appends ``logf_R0``).
    registry : optional
        A ``haloemu`` registry; ``haloemu.get_registry()`` when omitted.
    mass_edges : optional
        Differential mass-bin edges; must lie on Haloemu ``FINE_EDGES``
        (default: all of them, 13 bins on [12.5, 14.2]).
    trust_r_min : float
        Radial trust floor in Mpc/h; slabs below are ``TRIMMED`` (Haloemu
        declares ``r < 3`` bin-average-unresolvable at the 5-box floor).
    on_degraded_c12 : {"raise", "warn"}
        Behaviour when the registry reports a non-native ``c12`` route.
    wedge_policy : {"exclude", "missing"}
        Whether NaN cells inside the halo-exclusion wedge scale are declared
        physically ``EXCLUDED`` (with ``xi_hh := -1``) or left ``MISSING``.

    Raises
    ------
    ValueError
        For degraded ``c12`` under ``"raise"``, unknown ``theta_keys``, or
        any contract violation detected by :class:`BinnedHaloInputs`.
    """
    import haloemu
    from haloemu.properties.vel_fine_measure import FINE_EDGES

    reg = registry if registry is not None else haloemu.get_registry()
    edges = np.asarray(
        FINE_EDGES if mass_edges is None else list(mass_edges), dtype=float
    )
    theta_list = [float(value) for value in theta]

    vb = reg.predict(
        "vel_binned", gravity, redshift, theta_list, mass_edges=edges.tolist()
    )
    r = np.asarray(vb["r"], dtype=float)
    r_edges = np.asarray(vb["r_edges"], dtype=float)
    n_bin = _rebin_fine_n_bin(vb["n_bin"], FINE_EDGES, edges)
    theta_keys = tuple(vb.get("theta_keys", ()))
    validity = dict(vb.get("validity", {}))
    moments = {name: np.asarray(vb["moments"][name], dtype=float)
               for name in vb["moments"]}
    B = edges.size - 1
    flags: list[str] = []

    c12_route = str(validity.get("c12_route", "unknown"))
    if c12_route != "native":
        message = (
            f"Haloemu reports a non-native c12 route ({c12_route!r}) for "
            f"{gravity} z={redshift}; the four-moment closure would rest on a "
            "degraded ingredient"
        )
        if on_degraded_c12 == "raise":
            raise ValueError(message + "; pass on_degraded_c12='warn' to accept")
        warnings.warn(message + "; accepting with a coverage flag", RuntimeWarning,
                      stacklevel=2)
        flags.append(f"c12-degraded:{c12_route}")

    missing_higher = [name for name in _HIGHER if name not in moments]
    if missing_higher:
        warnings.warn(
            "Haloemu returned an incomplete higher-moment set (missing "
            f"{missing_higher}); dropping ALL higher moments and falling back "
            "to the second-order-only contract",
            RuntimeWarning,
            stacklevel=2,
        )
        flags.append("higher-moments-dropped:" + ",".join(missing_higher))
        for name in _HIGHER:
            moments.pop(name, None)

    # xi_hh on the radial slabs its ingredients support.
    xi_support = np.asarray(reg.load("xi_mm", gravity, redshift).coord, dtype=float)
    supported = (r >= max(float(trust_r_min), float(xi_support[0]))) & (
        r <= float(xi_support[-1])
    )
    all_nan_slab = np.all(
        np.isnan(np.stack([moments[name] for name in moments])), axis=(0, 1, 2)
    )
    supported &= ~all_nan_slab
    if not bool(np.any(supported)):
        raise ValueError(
            "no radial bins survive the xi_mm support and trust_r_min "
            f"({trust_r_min} Mpc/h) preflight; nothing to predict on"
        )
    xh = reg.predict(
        "xi_hh", gravity, redshift, theta_list, edges=edges, r=r[supported]
    )
    xi = np.full((B, B, r.size), np.nan)
    xi[:, :, supported] = np.asarray(xh["xi_hh"], dtype=float)

    # Status classification (module docstring): TRIMMED slabs, then per-cell
    # NaNs inside supported slabs -> EXCLUDED inside the wedge scale, else
    # MISSING.  NaNs are classified, never zeroed.
    status = np.full((B, B, r.size), int(CellStatus.VALID), dtype=np.int64)
    status[:, :, ~supported] = int(CellStatus.TRIMMED)
    cell_nan = np.isnan(xi)
    for name in moments:
        cell_nan |= np.isnan(moments[name])
    cell_nan &= supported[None, None, :]
    if np.any(cell_nan):
        if wedge_policy == "exclude":
            if "Omega_m" not in theta_keys:
                raise ValueError(
                    "cannot compute the exclusion wedge scale: theta_keys "
                    f"{theta_keys!r} does not contain Omega_m"
                )
            omega_m = theta_list[list(theta_keys).index("Omega_m")]
            r200 = _r200c_comoving(edges[1:], omega_m, float(redshift))
            wedge = 1.5 * (r200[:, None] + r200[None, :])
            in_wedge = cell_nan & (r[None, None, :] <= wedge[:, :, None])
            status[in_wedge] = int(CellStatus.EXCLUDED)
            xi[in_wedge] = -1.0
            if np.any(in_wedge):
                flags.append(f"wedge-nan-cells-declared-excluded:{int(in_wedge.sum())}")
            leftover = cell_nan & ~in_wedge
        else:
            leftover = cell_nan
        status[leftover] = int(CellStatus.MISSING)
    if float(edges[-1]) > 14.0:
        flags.append("b-Tinker-extended-above-14.0")

    theta_in_box = _theta_in_design_box(theta_keys, theta_list, flags)

    hmf_artifact = reg.load("hmf", gravity, redshift)
    cumulative = HaloemuCumulativeMassFunction(
        artifact=hmf_artifact, theta=tuple(theta_list)
    )

    tables = BinnedHaloPairTables(
        r=r,
        xi_hh=xi,
        m10=moments["m10"],
        c20=moments["c20"],
        c02=moments["c02"],
        c30=moments.get("c30"),
        c12=moments.get("c12"),
        c40=moments.get("c40"),
        c22=moments.get("c22"),
        c04=moments.get("c04"),
        status=status,
        r_edges=r_edges,
        r_convention=(
            "arithmetic-midpoint (wideA edges); xi_hh point-interpolated with "
            "the sign-safe r^2 xi rule"
        ),
        weight_sum=np.asarray(vb.get("weight_sum"), dtype=float)
        if vb.get("weight_sum") is not None
        else None,
    )
    coverage = BinnedCoverage(
        logM_min=float(edges[0]),
        logM_max=float(edges[-1]),
        r_min=float(r[supported][0]),
        r_max=float(r[supported][-1]),
        gravity=str(gravity),
        redshift=float(redshift),
        flags=tuple(flags),
    )
    provenance: dict[str, object] = {
        "adapter": "annyun.haloemu_bundle (reference adapter; production "
        "boundary adapters are owned by Freyja)",
        "emulator": "haloemu",
        "gravity": str(gravity),
        "redshift": float(redshift),
        "theta": tuple(theta_list),
        "theta_keys": theta_keys,
        "c12_route": c12_route,
        "theta_in_design_box": theta_in_box,
        "validity": {key: str(value) for key, value in validity.items()},
        "entries": _manifest_entries(reg, gravity, redshift),
    }
    return BinnedHaloInputs(
        binning=MassBinning(edges=edges, mass_convention="MG-GLAM Mtot"),
        n_bin=n_bin,
        tables=tables,
        coverage=coverage,
        velocity_unit="km/s",
        cumulative_n=cumulative,
        provenance=provenance,
    )


def _theta_in_design_box(
    theta_keys: tuple[str, ...], theta: list[float], flags: list[str]
) -> bool | None:
    """Check theta against the training design box; None when unverifiable.

    The registry itself performs no bounds check (it extrapolates silently
    in cosmology), so this adapter warns; enforcement is Freyja's job.
    """
    try:
        from halocat.cosmology import load_design_table

        table = load_design_table()
        rows = list(table.values()) if isinstance(table, Mapping) else list(table)
        inside = True
        for key, value in zip(theta_keys, theta):
            samples = [float(row[key]) for row in rows if key in row]
            if not samples:
                continue
            if value < min(samples) - 1e-12 or value > max(samples) + 1e-12:
                inside = False
        if not inside:
            warnings.warn(
                "theta lies outside the emulator training design box; the GP "
                "extrapolates silently there",
                RuntimeWarning,
                stacklevel=3,
            )
            flags.append("theta-outside-design-box")
        return inside
    except Exception:
        flags.append("design-box-unverified")
        return None


def _manifest_entries(reg, gravity: str, redshift: float) -> dict[str, object]:
    entries: dict[str, object] = {}
    for prop in ("vel_binned", "xi_hh", "hmf"):
        try:
            entry = reg.entry(prop, gravity, redshift)
        except Exception:
            entry = None
        if entry:
            entries[prop] = {
                key: entry[key]
                for key in ("key", "kind", "code_version", "sha256", "path")
                if key in entry
            }
    return entries
