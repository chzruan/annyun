"""Array-level pairwise-velocity algebra.

The lowest layer of the velocity sector: shape/finiteness helpers, the two
small moment value types, the exact raw <-> central conversions, and the
isotropic-Gaussian residual dressing that every model path applies. Depends on
nothing else in the package, so both the point-grid and binned models can share
it without either importing the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]
_HIGHER_CENTRAL_NAMES = ("c30", "c12", "c40", "c22", "c04")
_HIGHER_RAW_NAMES = ("m30", "m12", "m40", "m22", "m04")


def _as_1d_grid(
    name: str,
    value: ArrayLike,
    *,
    minimum_size: int = 2,
) -> FloatArray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or array.size < minimum_size:
        raise ValueError(
            f"{name} must be a 1D array with at least {minimum_size} entries"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(np.diff(array) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return array


def _as_field(name: str, value: ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}; expected {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _require_same_grid(name: str, supplied: FloatArray, requested: ArrayLike) -> None:
    requested_array = np.asarray(requested, dtype=float)
    compatible = (
        supplied.shape == requested_array.shape
        and np.allclose(supplied, requested_array, rtol=1e-12, atol=0.0)
    )
    if not compatible:
        raise ValueError(
            f"tabulated {name} grid is incompatible with the HaloModel grid; "
            "interpolation and extrapolation are disabled"
        )
@dataclass(frozen=True)
class CentralVelocityMoments:
    """Central radial/transverse moments with zero transverse mean."""

    m10: FloatArray
    c20: FloatArray
    c02: FloatArray
    c30: FloatArray | None = None
    c12: FloatArray | None = None
    c40: FloatArray | None = None
    c22: FloatArray | None = None
    c04: FloatArray | None = None

    @property
    def has_higher_order(self) -> bool:
        present = [getattr(self, name) is not None for name in _HIGHER_CENTRAL_NAMES]
        if any(present) and not all(present):
            raise ValueError(
                "central moments must provide all of c30, c12, c40, c22, c04"
            )
        return all(present)


@dataclass(frozen=True)
class RawVelocityMoments:
    """Raw radial/transverse moments with zero transverse mean."""

    m10: FloatArray
    m20: FloatArray
    m02: FloatArray
    m30: FloatArray | None = None
    m12: FloatArray | None = None
    m40: FloatArray | None = None
    m22: FloatArray | None = None
    m04: FloatArray | None = None

    @property
    def has_higher_order(self) -> bool:
        present = [getattr(self, name) is not None for name in _HIGHER_RAW_NAMES]
        if any(present) and not all(present):
            raise ValueError(
                "raw moments must provide all of m30, m12, m40, m22, m04"
            )
        return all(present)


def _broadcast_moments(
    names: tuple[str, ...],
    values: tuple[ArrayLike, ...],
) -> dict[str, FloatArray]:
    try:
        arrays = np.broadcast_arrays(
            *(np.asarray(value, dtype=float) for value in values)
        )
    except ValueError as error:
        raise ValueError(
            f"moment fields {', '.join(names)} are not broadcast-compatible"
        ) from error
    return {name: np.asarray(array, dtype=float) for name, array in zip(names, arrays)}


def central_to_raw_moments(
    *,
    m10: ArrayLike,
    c20: ArrayLike,
    c02: ArrayLike,
    c30: ArrayLike | None = None,
    c12: ArrayLike | None = None,
    c40: ArrayLike | None = None,
    c22: ArrayLike | None = None,
    c04: ArrayLike | None = None,
) -> RawVelocityMoments:
    """Convert central to raw moments, broadcasting every supplied field."""
    optional = (c30, c12, c40, c22, c04)
    if any(value is not None for value in optional) and not all(
        value is not None for value in optional
    ):
        raise ValueError(
            "higher central moments must provide all of c30, c12, c40, c22, c04"
        )
    names = ("m10", "c20", "c02")
    values: tuple[ArrayLike, ...] = (m10, c20, c02)
    if all(value is not None for value in optional):
        names += _HIGHER_CENTRAL_NAMES
        values += optional
    fields = _broadcast_moments(names, values)
    mu = fields["m10"]
    output: dict[str, FloatArray | None] = {
        "m10": mu,
        "m20": fields["c20"] + mu**2,
        "m02": fields["c02"],
        **{name: None for name in _HIGHER_RAW_NAMES},
    }
    if len(names) > 3:
        output.update(
            m30=fields["c30"] + 3.0 * mu * fields["c20"] + mu**3,
            m12=fields["c12"] + mu * fields["c02"],
            m40=(
                fields["c40"]
                + 4.0 * mu * fields["c30"]
                + 6.0 * mu**2 * fields["c20"]
                + mu**4
            ),
            m22=(
                fields["c22"]
                + 2.0 * mu * fields["c12"]
                + mu**2 * fields["c02"]
            ),
            m04=fields["c04"],
        )
    return RawVelocityMoments(**output)


def raw_to_central_moments(
    *,
    m10: ArrayLike,
    m20: ArrayLike,
    m02: ArrayLike,
    m30: ArrayLike | None = None,
    m12: ArrayLike | None = None,
    m40: ArrayLike | None = None,
    m22: ArrayLike | None = None,
    m04: ArrayLike | None = None,
) -> CentralVelocityMoments:
    """Convert raw to central moments, broadcasting every supplied field."""
    optional = (m30, m12, m40, m22, m04)
    if any(value is not None for value in optional) and not all(
        value is not None for value in optional
    ):
        raise ValueError(
            "higher raw moments must provide all of m30, m12, m40, m22, m04"
        )
    names = ("m10", "m20", "m02")
    values: tuple[ArrayLike, ...] = (m10, m20, m02)
    if all(value is not None for value in optional):
        names += _HIGHER_RAW_NAMES
        values += optional
    fields = _broadcast_moments(names, values)
    mu = fields["m10"]
    output: dict[str, FloatArray | None] = {
        "m10": mu,
        "c20": fields["m20"] - mu**2,
        "c02": fields["m02"],
        **{name: None for name in _HIGHER_CENTRAL_NAMES},
    }
    if len(names) > 3:
        output.update(
            c30=fields["m30"] - 3.0 * mu * fields["m20"] + 2.0 * mu**3,
            c12=fields["m12"] - mu * fields["m02"],
            c40=(
                fields["m40"]
                - 4.0 * mu * fields["m30"]
                + 6.0 * mu**2 * fields["m20"]
                - 3.0 * mu**4
            ),
            c22=(
                fields["m22"]
                - 2.0 * mu * fields["m12"]
                + mu**2 * fields["m02"]
            ),
            c04=fields["m04"],
        )
    return CentralVelocityMoments(**output)
def _negative_limit(values: FloatArray, tolerance: float) -> float:
    scale = max(1.0, float(np.max(np.abs(values), initial=0.0)))
    return -tolerance * scale


def validate_variance(name: str, values: ArrayLike, tolerance: float) -> FloatArray:
    """Validate a variance array without clipping tolerated roundoff values."""
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    minimum = float(np.min(array, initial=0.0))
    if minimum < _negative_limit(array, tolerance):
        raise ValueError(f"{name} contains a materially negative variance ({minimum:.6g})")
    return array


def _validate_pair_factor_input(
    name: str,
    xi: ArrayLike,
    tolerance: float,
) -> FloatArray:
    """Validate every conditional ``1 + xi`` value without a cube copy."""
    array = np.asarray(xi, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    minimum = 1.0 + float(np.min(array, initial=0.0))
    maximum = 1.0 + float(np.max(array, initial=0.0))
    scale = max(1.0, abs(minimum), abs(maximum))
    if minimum < -tolerance * scale:
        raise ValueError(
            f"{name} contains materially negative 1 + xi_hh ({minimum:.6g})"
        )
    return array
#: ``residual_model`` of a result whose satellites have a variance that depends on their place in the halo: Gaussian
#: at a given place, a mixture of Gaussians over a halo's satellites (:mod:`annyun.radial_shape`)
PLACE_DEPENDENT_RESIDUAL_MODEL = "independent_isotropic_gaussian_at_fixed_place"


def dress_with_isotropic_residual(
    central: Mapping[str, ArrayLike],
    residual_variance: ArrayLike,
    fourth_excess: ArrayLike | None = None,
) -> RawVelocityMoments:
    """Add an independent isotropic Gaussian residual to halo-centre moments.

    ``central`` maps moment names to conditional halo-centre central moments;
    ``residual_variance`` is the per-component variance of the *pair* residual,
    ``sigma_X**2 + sigma_Y**2``, broadcastable against them. The return value is
    the corresponding raw galaxy moments.

    Cumulants add and a Gaussian has no cumulant above second order, so the
    second moments simply gain ``s``, the third moments are unchanged, and the
    fourth moments gain the Gaussian's own contribution:
    ``c40 -> c40 + 6 s c20 + 3 s**2`` and
    ``c22 -> c22 + s (c20 + c02) + s**2``.

    ``fourth_excess`` (optional, broadcastable) is for a residual that is
    isotropic but not Gaussian: ``e = E[x**4] / 3 - s**2 = E[x**2 y**2] -
    s**2`` of the pair residual, the sum of the two galaxies' own excesses.
    Its fourth-moment tensor is isotropic too, so ``c40`` and ``c04`` gain
    ``3 e`` and ``c22`` gains ``e``. A satellite whose variance depends on its
    place in the halo is such a residual (:mod:`annyun.radial_shape`).

    Every path that applies a residual -- host-centre, finite-profile, and the
    binned reduction -- goes through this function, so the algebra exists once.
    """
    residual = np.asarray(residual_variance, dtype=float)
    c20 = np.asarray(central["c20"], dtype=float)
    c02 = np.asarray(central["c02"], dtype=float)
    c20_g = c20 + residual
    c02_g = c02 + residual
    if "c30" not in central:
        return central_to_raw_moments(
            m10=central["m10"],
            c20=c20_g,
            c02=c02_g,
        )
    residual_sq = residual**2
    c40_g = central["c40"] + 6.0 * residual * c20 + 3.0 * residual_sq
    c22_g = central["c22"] + residual * (c20 + c02) + residual_sq
    c04_g = central["c04"] + 6.0 * residual * c02 + 3.0 * residual_sq
    if fourth_excess is not None:
        excess = np.asarray(fourth_excess, dtype=float)
        c40_g = c40_g + 3.0 * excess
        c22_g = c22_g + excess
        c04_g = c04_g + 3.0 * excess
    return central_to_raw_moments(
        m10=central["m10"],
        c20=c20_g,
        c02=c02_g,
        c30=central["c30"],
        c12=central["c12"],
        c40=c40_g,
        c22=c22_g,
        c04=c04_g,
    )


def isotropic_gaussian_pair_densities(
    D: FloatArray,
    J20: FloatArray,
    J22: FloatArray | None = None,
) -> dict[str, FloatArray]:
    """Raw moment densities for two independent isotropic Gaussian residuals.

    Inside one halo the host bulk velocity cancels, so the relative velocity is
    zero-mean Gaussian with per-component variance ``s = sigma_X**2 +
    sigma_Y**2``: the odd moments vanish, ``m20 = m02 = s``, and at fourth
    order ``E[x**4] = 3 s**2`` with ``E[x**2 y**2] = s**2``. ``J20`` and
    ``J22`` carry ``s`` and ``s**2`` already integrated against the pair
    kernel.
    """
    zeros = np.zeros_like(D)
    densities = {"J10": zeros, "J20": J20, "J02": J20.copy()}
    if J22 is not None:
        densities.update(
            J30=zeros.copy(),
            J12=zeros.copy(),
            J40=3.0 * J22,
            J22=J22,
            J04=3.0 * J22,
        )
    return densities
