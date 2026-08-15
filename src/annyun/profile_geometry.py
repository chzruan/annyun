"""Isotropic finite-profile offset kernels for two-halo pair geometry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ft import interp_along_last_logx, pk2xi_along_axis


FloatArray = NDArray[np.float64]

_SUPPORT_RTOL = 1e-12


def close_compact_support(
    y: FloatArray,
    values: FloatArray,
    maximum_y: float,
) -> tuple[FloatArray, FloatArray]:
    """Return ``(nodes, kernel)`` for a quadrature closed at ``maximum_y``.

    The tabulated ``y`` grid almost never lands on the support edge. Stopping
    the trapezoid at the last node below it leaves an O(h) error whose size
    depends on where the nodes happen to fall relative to that edge, so
    refining the grid does *not* reduce it monotonically -- a doubled grid can
    be worse. Appending ``maximum_y`` itself, carrying a linearly extrapolated
    and non-negative value of the volume integrand ``y**2 K(y)``, closes the
    final cell and restores the expected O(h**2) behaviour.

    The normalization gate and the pair quadrature both go through this
    function, so the kernel that is validated is the kernel that is
    integrated.
    """
    maximum_y = float(maximum_y)
    grid_maximum = float(y[-1])
    if maximum_y > grid_maximum * (1.0 + _SUPPORT_RTOL):
        raise ValueError(
            f"compact support reaches y={maximum_y:.6g}, beyond the offset "
            f"grid maximum {grid_maximum:.6g}; extend transform_r outward"
        )
    support = y <= maximum_y * (1.0 + _SUPPORT_RTOL)
    nodes = y[support]
    kernel = values[support]
    if nodes.size < 2:
        return nodes, kernel
    gap = maximum_y - float(nodes[-1])
    if gap <= maximum_y * _SUPPORT_RTOL:
        return nodes, kernel
    integrand = nodes[-2:] ** 2 * kernel[-2:]
    slope = (integrand[1] - integrand[0]) / (nodes[-1] - nodes[-2])
    edge_integrand = max(float(integrand[1] + slope * gap), 0.0)
    return (
        np.concatenate([nodes, [maximum_y]]),
        np.concatenate([kernel, [edge_integrand / maximum_y**2]]),
    )


def _as_finite_array(
    name: str,
    values: ArrayLike,
    shape: tuple[int, ...],
) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}; expected {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass
class _IsotropicSatelliteOffsetKernels:
    """Cached radial kernels for ``y = x2 - x1``.

    ``u_s_y`` and ``u_s_k`` are the existing normalized profile evaluations
    owned by ``HaloModel``. Cross-profile ``ss`` kernels are generated lazily
    from ``u_s_k(M1) * u_s_k(M2)`` with the same Hankel transform used for the
    real-space satellite self-convolution.

    Every kernel is divided by its own resolved volume integral before use, so
    a kernel that resolves to 0.996 does not carry that 0.4% straight into the
    pair density and every moment. The corrections applied are reported through
    :attr:`maximum_normalization_correction`; the tolerance remains a hard
    bound on how much correction is acceptable at all.
    """

    y: FloatArray
    k: FloatArray
    u_s_y: FloatArray
    u_s_k: FloatArray
    halo_radius: FloatArray
    normalization_tolerance: float = 5e-3
    negative_tolerance: float = 1e-7
    _cross_cache: dict[tuple[int, int], FloatArray] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _corrections: list[float] = field(
        default_factory=list,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.y = np.asarray(self.y, dtype=float)
        self.k = np.asarray(self.k, dtype=float)
        if self.y.ndim != 1 or self.y.size < 2 or np.any(self.y <= 0.0):
            raise ValueError("offset y grid must be a positive 1D array")
        if self.k.ndim != 1 or self.k.size != self.y.size or np.any(self.k <= 0.0):
            raise ValueError("offset k grid must be positive and match y")
        if np.any(np.diff(self.y) <= 0.0) or np.any(np.diff(self.k) <= 0.0):
            raise ValueError("offset y and k grids must be strictly increasing")
        halo_radius = np.asarray(self.halo_radius, dtype=float)
        if halo_radius.ndim != 1 or not np.all(np.isfinite(halo_radius)):
            raise ValueError("halo_radius must be a finite 1D array")
        if np.any(halo_radius < 0.0):
            raise ValueError("halo_radius must be non-negative")
        n_mass = halo_radius.size
        self.u_s_y = _as_finite_array(
            "u_s_y", self.u_s_y, (n_mass, self.y.size)
        )
        self.u_s_k = _as_finite_array(
            "u_s_k", self.u_s_k, (n_mass, self.k.size)
        )
        self.halo_radius = halo_radius
        self.normalization_tolerance = float(self.normalization_tolerance)
        self.negative_tolerance = float(self.negative_tolerance)
        if (
            not np.isfinite(self.normalization_tolerance)
            or self.normalization_tolerance < 0.0
        ):
            raise ValueError(
                "normalization_tolerance must be finite and non-negative"
            )
        if not np.isfinite(self.negative_tolerance) or self.negative_tolerance < 0.0:
            raise ValueError("negative_tolerance must be finite and non-negative")

        # One pass over the Fourier profiles instead of an np.allclose over
        # every k mode each time a mass pair asks. radial_kernel consults this
        # inside the innermost geometry loop.
        self._delta_mask = np.all(
            np.isclose(self.u_s_k, 1.0, rtol=1e-12, atol=1e-12), axis=1
        )

        self._normalized_u_s_y = np.array(self.u_s_y, dtype=float, copy=True)
        for mass in range(n_mass):
            if self.is_delta_mass(mass):
                continue
            profile_values = self.u_s_y[mass]
            scale = max(
                1.0,
                float(np.max(np.abs(profile_values), initial=0.0)),
            )
            minimum = float(np.min(profile_values, initial=0.0))
            if minimum < -self.negative_tolerance * scale:
                raise ValueError(
                    f"satellite profile at mass index {mass} is materially "
                    f"negative ({minimum:.6g})"
                )
            self._normalized_u_s_y[mass] = self._renormalize(
                f"satellite profile at mass index {mass}",
                profile_values,
                maximum_y=self.halo_radius[mass],
            )

    @property
    def n_mass(self) -> int:
        return self.halo_radius.size

    @property
    def maximum_normalization_correction(self) -> float:
        """Largest ``|resolved integral - 1|`` divided out of any kernel so far.

        Cross-profile kernels are built lazily, so this grows as mass pairs are
        visited. Read it after a calculation, not before.
        """
        return max(self._corrections, default=0.0)

    def is_delta_mass(self, mass: int) -> bool:
        """Whether the supplied Fourier profile is exactly a point profile."""
        return bool(self._delta_mask[mass])

    def all_delta(self) -> bool:
        """Whether every satellite mass bin is an exact delta profile."""
        return bool(np.all(self._delta_mask))

    def radial_kernel(
        self,
        channel: str,
        mass1: int,
        mass2: int,
    ) -> FloatArray | None:
        """Return ``K_XY(y|M1,M2)`` or ``None`` for a delta offset."""
        if channel == "cc":
            return None
        if channel == "cs":
            if self.is_delta_mass(mass2):
                return None
            return self._normalized_u_s_y[mass2]
        if channel == "sc":
            if self.is_delta_mass(mass1):
                return None
            return self._normalized_u_s_y[mass1]
        if channel != "ss":
            raise ValueError("pair channel must be one of cc, cs, sc, ss")
        if self.is_delta_mass(mass1) and self.is_delta_mass(mass2):
            return None
        if self.is_delta_mass(mass1):
            return self._normalized_u_s_y[mass2]
        if self.is_delta_mass(mass2):
            return self._normalized_u_s_y[mass1]
        return self._cross_profile(mass1, mass2)

    def reuse_key(self, channel: str, mass1: int, mass2: int) -> int | None:
        """Return the mass whose offset kernel this pair uses, when shared.

        A ``cs`` offset is the satellite's own profile, so every ``mass1``
        reuses one kernel and therefore one separation geometry; ``sc`` is the
        mirror. ``ss`` mixes both masses and is not shared, so it returns
        ``None`` and its geometry is rebuilt -- which keeps any cache keyed on
        this bounded by ``N_M`` entries instead of ``N_M**2``.
        """
        if channel == "cs":
            return int(mass2)
        if channel == "sc":
            return int(mass1)
        if channel in {"cc", "ss"}:
            return None
        raise ValueError("pair channel must be one of cc, cs, sc, ss")

    def maximum_offset(self, channel: str, mass1: int, mass2: int) -> float:
        """Return the compact-support radius for an offset kernel."""
        if channel == "cc":
            return 0.0
        if channel == "cs":
            return float(self.halo_radius[mass2])
        if channel == "sc":
            return float(self.halo_radius[mass1])
        if channel == "ss":
            return float(self.halo_radius[mass1] + self.halo_radius[mass2])
        raise ValueError("pair channel must be one of cc, cs, sc, ss")

    def _cross_profile(self, mass1: int, mass2: int) -> FloatArray:
        key = tuple(sorted((int(mass1), int(mass2))))
        cached = self._cross_cache.get(key)
        if cached is not None:
            return cached
        paired_y, kernel = pk2xi_along_axis(
            self.k,
            self.u_s_k[key[0]] * self.u_s_k[key[1]],
        )
        if np.array_equal(paired_y, self.y):
            values = np.asarray(kernel, dtype=float)
        else:
            values = interp_along_last_logx(paired_y, kernel, self.y)
        values = _as_finite_array(
            f"ss offset kernel {key}", values, (self.y.size,)
        )
        maximum_y = self.halo_radius[key[0]] + self.halo_radius[key[1]]
        values = np.where(self.y <= maximum_y, values, 0.0)
        scale = max(1.0, float(np.max(np.abs(values), initial=0.0)))
        minimum = float(np.min(values, initial=0.0))
        if minimum < -self.negative_tolerance * scale:
            raise ValueError(
                f"ss offset kernel {key} is materially negative ({minimum:.6g}); "
                "increase the profile transform range or resolution"
            )
        values = np.where(values < 0.0, 0.0, values)
        values = self._renormalize(
            f"ss offset kernel {key}",
            values,
            maximum_y=maximum_y,
        )
        self._cross_cache[key] = values
        return values

    def _renormalize(
        self,
        name: str,
        values: FloatArray,
        *,
        maximum_y: float,
    ) -> FloatArray:
        """Validate the resolved volume integral, then divide it out.

        Accepting a kernel that resolves to 0.996 and using it unchanged puts
        that 0.4% directly into the pair density and every moment built on it.
        The tolerance stays a hard bound on how far off the quadrature is
        allowed to be; within it the residual is corrected rather than carried.
        """
        nodes, kernel = close_compact_support(self.y, values, maximum_y)
        if nodes.size < 2:
            raise ValueError(
                f"{name} is unresolved on the offset grid; extend transform_r inward"
            )
        integral = float(
            np.trapezoid(4.0 * np.pi * nodes**2 * kernel, nodes)
        )
        if (
            not np.isfinite(integral)
            or integral <= 0.0
            or abs(integral - 1.0) > self.normalization_tolerance
        ):
            raise ValueError(
                f"{name} has resolved volume integral {integral:.8g}; expected 1 "
                f"within {self.normalization_tolerance:.3g}. Extend or refine "
                "transform_r instead of extrapolating."
            )
        self._corrections.append(abs(integral - 1.0))
        return values / integral
