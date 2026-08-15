"""Channel-aware streaming model for the redshift-space galaxy 2PCF.

The implementation consumes :class:`GalaxyVelocityMomentsResult` directly.
Consequently its real-space pair weights, HOD normalization, central/satellite
bookkeeping, halo exclusion, and one-/two-halo closure are exactly those of
the existing halo-model calculation.

For real-space LOS separation ``y`` and redshift-space coordinates
``(s_perp, s_parallel)``, the ordered-pair convention gives

``v_los = velocity_per_distance * (s_parallel - y)``

and

``D_s = velocity_per_distance * integral dy sum_A D_A(r) P_A(v_los|r,mu)``.

Here ``r = sqrt(s_perp**2 + y**2)`` and ``mu = y/r`` is signed. Dividing by
``n_g**2`` and subtracting unity gives ``xi_s``. ``velocity_per_distance``
must use the velocity moments' units per ``Mpc/h``; for velocities in km/s it
is conventionally ``a H(z) / h``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal, Mapping

import numpy as np
from numpy.polynomial import legendre
from numpy.typing import ArrayLike, NDArray

from .velocity import (
    GalaxyVelocityMomentsResult,
    PairwiseVelocityMoments,
)
from .velocity_pdf import gaussian_pdf, nig_parameters_from_moments, nig_pdf


FloatArray = NDArray[np.float64]
PDFModel = Literal["nig", "gaussian", "delta"]
Decomposition = Literal["total", "ordered_channels", "halo_channels"]


def _as_positive_grid(name: str, values: ArrayLike) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must contain only finite positive values")
    if np.any(np.diff(array) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return array


def _as_mu_grid(values: ArrayLike) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("mu must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError("mu must contain only finite values")
    if np.any(np.abs(array) > 1.0 + 1e-12):
        raise ValueError("mu must lie in [-1, 1]")
    return np.clip(array, -1.0, 1.0)


def _interpolate_log_radius(
    source_r: FloatArray,
    values: FloatArray,
    target_r: FloatArray,
    *,
    name: str,
) -> FloatArray:
    """Interpolate a one-dimensional field with strict logarithmic bounds."""
    if values.shape != source_r.shape:
        raise ValueError(
            f"{name} has shape {values.shape}; expected {source_r.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    target = np.asarray(target_r, dtype=float)
    if not np.all(np.isfinite(target)) or np.any(target <= 0.0):
        raise ValueError("streaming real-space radii must be finite and positive")
    logarithmic_span = np.log(source_r[-1]) - np.log(source_r[0])
    edge_tolerance = 1e-12 * max(1.0, logarithmic_span)
    log_target = np.log(target)
    below = log_target < np.log(source_r[0]) - edge_tolerance
    above = log_target > np.log(source_r[-1]) + edge_tolerance
    if np.any(below) or np.any(above):
        requested_minimum = float(np.min(target))
        requested_maximum = float(np.max(target))
        raise ValueError(
            "streaming quadrature requires real-space radii "
            f"[{requested_minimum:.6g}, {requested_maximum:.6g}] outside "
            f"the supplied moment grid [{source_r[0]:.6g}, "
            f"{source_r[-1]:.6g}]; extend the HaloModel r grid or change "
            "the streaming output/integration limits"
        )
    bounded = np.clip(target, source_r[0], source_r[-1])
    interpolated = np.interp(
        np.log(bounded).ravel(),
        np.log(source_r),
        values,
    )
    return interpolated.reshape(target.shape)


@dataclass(frozen=True)
class _ProjectedComponent:
    pair_density: FloatArray
    active: NDArray[np.bool_]
    mean: FloatArray
    c2: FloatArray
    c3: FloatArray | None
    c4: FloatArray | None


@dataclass(frozen=True)
class _MomentDensityInterpolator:
    """Bounded raw-density interpolation for one pair contribution."""

    component: PairwiseVelocityMoments
    numerical_tolerance: float
    source_r: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.component, PairwiseVelocityMoments):
            raise TypeError("component must be PairwiseVelocityMoments")
        if self.component.r is None:
            raise ValueError("streaming components must provide an r grid")
        source_r = _as_positive_grid("component r", self.component.r)
        shape = source_r.shape
        density_names = ("D", "J10", "J20", "J02")
        if self.component.has_higher_order:
            density_names += ("J30", "J12", "J40", "J22", "J04")
        for name in density_names:
            values = np.asarray(getattr(self.component, name), dtype=float)
            if values.shape != shape or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"component {name} must be finite with shape {shape}"
                )
        object.__setattr__(self, "source_r", source_r)

    def _field(self, name: str, radius: FloatArray) -> FloatArray:
        return _interpolate_log_radius(
            self.source_r,
            np.asarray(getattr(self.component, name), dtype=float),
            radius,
            name=f"component {name}",
        )

    def pair_density(self, radius: FloatArray) -> FloatArray:
        """Interpolate only ``D`` for deterministic streaming or closure checks."""
        return self._field("D", radius)

    def project(
        self,
        radius: FloatArray,
        mu_los: FloatArray,
        *,
        require_higher: bool,
    ) -> _ProjectedComponent:
        """Interpolate all raw densities, recenter, and project to the LOS."""
        radius, mu = np.broadcast_arrays(
            np.asarray(radius, dtype=float),
            np.asarray(mu_los, dtype=float),
        )
        D = self._field("D", radius)
        scale = max(1.0, float(np.max(np.abs(D), initial=0.0)))
        minimum = float(np.min(D, initial=0.0))
        tolerance = self.numerical_tolerance
        if minimum < -tolerance * scale:
            raise ValueError(
                f"streaming component {self.component.halo_term}/"
                f"{self.component.pair_channel} has materially negative "
                f"interpolated pair density ({minimum:.6g})"
            )
        if minimum < 0.0:
            warnings.warn(
                "streaming interpolation produced a roundoff-level negative "
                f"pair density ({minimum:.6g}); treating it as zero",
                RuntimeWarning,
                stacklevel=2,
            )
            D = np.where(D < 0.0, 0.0, D)
        active = D > 0.0
        normalized: dict[str, FloatArray] = {}
        density_names = ("J10", "J20", "J02")
        moment_names = ("m10", "m20", "m02")
        if require_higher:
            if not self.component.has_higher_order:
                raise ValueError(
                    "NIG streaming requires every selected component to provide "
                    "moments through fourth order"
                )
            density_names += ("J30", "J12", "J40", "J22", "J04")
            moment_names += ("m30", "m12", "m40", "m22", "m04")
        for density_name, moment_name in zip(density_names, moment_names):
            moment = np.full(D.shape, np.nan, dtype=float)
            density = self._field(density_name, radius)
            np.divide(density, D, out=moment, where=active)
            normalized[moment_name] = moment

        radial_mean = normalized["m10"]
        c20 = normalized["m20"] - radial_mean**2
        c02 = normalized["m02"]
        mu_sq = mu**2
        transverse_sq = 1.0 - mu_sq
        mean = mu * radial_mean
        c2 = mu_sq * c20 + transverse_sq * c02
        c3 = None
        c4 = None
        if require_higher:
            c30 = (
                normalized["m30"]
                - 3.0 * radial_mean * normalized["m20"]
                + 2.0 * radial_mean**3
            )
            c12 = normalized["m12"] - radial_mean * normalized["m02"]
            c40 = (
                normalized["m40"]
                - 4.0 * radial_mean * normalized["m30"]
                + 6.0 * radial_mean**2 * normalized["m20"]
                - 3.0 * radial_mean**4
            )
            c22 = (
                normalized["m22"]
                - 2.0 * radial_mean * normalized["m12"]
                + radial_mean**2 * normalized["m02"]
            )
            c04 = normalized["m04"]
            c3 = mu**3 * c30 + 3.0 * mu * transverse_sq * c12
            c4 = (
                mu**4 * c40
                + 6.0 * mu_sq * transverse_sq * c22
                + transverse_sq**2 * c04
            )
        return _ProjectedComponent(
            pair_density=D,
            active=active,
            mean=mean,
            c2=c2,
            c3=c3,
            c4=c4,
        )


@dataclass(frozen=True)
class StreamingTruncationSensitivity:
    """Shift in ``xi_s`` between the configured ``y_max`` and a wider one.

    A *sensitivity* diagnostic only: agreement between two ranges bounds
    neither the error of the wider one nor the untruncated limit, so
    ``convergence_claim`` is always ``False``.
    """

    y_max: float
    wider_y_max: float
    delta_xi: FloatArray
    maximum_absolute_delta: float
    maximum_relative_delta: float
    convergence_claim: bool = False


@dataclass(frozen=True)
class StreamingCorrelationResult:
    """Redshift-space pair density and correlation on an outer ``(s, mu)`` grid."""

    s: FloatArray
    mu: FloatArray
    pair_density: FloatArray
    xi: FloatArray
    pdf_model: str
    decomposition: str
    fallback_evaluations: int
    assumptions: Mapping[str, object] = field(default_factory=dict)

    @property
    def xi_s(self) -> FloatArray:
        """Alias for the redshift-space correlation array."""
        return self.xi


class GalaxyStreamingModel:
    """Map annyun galaxy pair densities and moments into redshift space.

    Parameters
    ----------
    velocity_moments : GalaxyVelocityMomentsResult
        Output of :meth:`annyun.HaloModel.galaxy_velocity_moments`.
    velocity_per_distance : float
        Velocity units per ``Mpc/h``. For moments in km/s, pass ``a H(z) / h``.
    pdf_model : {'nig', 'gaussian', 'delta'}, default 'nig'
        NIG is the recommended four-moment closure. Gaussian uses only the
        first two LOS moments. Delta is an exact zero-velocity diagnostic and
        requires every selected raw velocity density to vanish.
    decomposition : {'total', 'ordered_channels', 'halo_channels'}
        ``ordered_channels`` is the default: it preserves ``cc/cs/sc/ss`` PDF
        differences while combining one-/two-halo terms within each channel.
        ``halo_channels`` keeps both decompositions but rejects signed Hankel
        components rather than clipping them. ``total`` fits one PDF to the
        complete raw mixture.
    invalid_pdf : {'raise', 'gaussian'}, default 'raise'
        Policy for active LOS moments outside the finite NIG domain. Gaussian
        fallback is never silent and its evaluation count is returned.
    y_max, n_y : float, int
        Half-range and Gauss-Legendre order of the real-space line-of-sight
        quadrature.

        These set how wide an ``r`` grid the velocity moments must cover, which
        is decided much earlier when the ``HaloModel`` is built. The quadrature
        needs ``r = sqrt(s_perp**2 + y**2)`` for every node, so it reaches out
        to just past ``y_max`` and, at ``mu = 1``, down to the smallest
        ``|y|`` node -- about ``0.7 Mpc/h`` for the defaults. Moments that do
        not span that raise rather than extrapolate.

        Truncating at ``y_max`` also biases ``xi_s`` directly, since the
        ``1`` in ``1 + xi`` only cancels once the quadrature captures
        essentially all of the PDF -- and NIG tails are heavier than the
        Gaussian ones this default was sized for.
        :meth:`truncation_sensitivity` measures that.
    """

    def __init__(
        self,
        velocity_moments: GalaxyVelocityMomentsResult,
        *,
        velocity_per_distance: float,
        pdf_model: PDFModel = "nig",
        decomposition: Decomposition = "ordered_channels",
        invalid_pdf: Literal["raise", "gaussian"] = "raise",
        y_max: float = 120.0,
        n_y: int = 256,
        radius_chunk_size: int = 8,
        numerical_tolerance: float | None = None,
    ) -> None:
        if not isinstance(velocity_moments, GalaxyVelocityMomentsResult):
            raise TypeError("velocity_moments must be GalaxyVelocityMomentsResult")
        if velocity_moments.n_g <= 0.0:
            raise ValueError("streaming requires a non-empty galaxy sample")
        if pdf_model not in {"nig", "gaussian", "delta"}:
            raise ValueError("pdf_model must be 'nig', 'gaussian', or 'delta'")
        if decomposition not in {"total", "ordered_channels", "halo_channels"}:
            raise ValueError(
                "decomposition must be 'total', 'ordered_channels', or "
                "'halo_channels'"
            )
        if invalid_pdf not in {"raise", "gaussian"}:
            raise ValueError("invalid_pdf must be 'raise' or 'gaussian'")
        velocity_per_distance = float(velocity_per_distance)
        if not np.isfinite(velocity_per_distance) or velocity_per_distance <= 0.0:
            raise ValueError("velocity_per_distance must be finite and positive")
        y_max = float(y_max)
        if not np.isfinite(y_max) or y_max <= 0.0:
            raise ValueError("y_max must be finite and positive")
        n_y = int(n_y)
        radius_chunk_size = int(radius_chunk_size)
        if n_y < 8 or n_y % 2:
            raise ValueError("n_y must be an even integer of at least 8")
        if radius_chunk_size <= 0:
            raise ValueError("radius_chunk_size must be positive")
        tolerance = (
            velocity_moments.numerical_tolerance
            if numerical_tolerance is None
            else float(numerical_tolerance)
        )
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("numerical_tolerance must be finite and non-negative")

        selected = self._select_components(velocity_moments, decomposition)
        interpolators = tuple(
            _MomentDensityInterpolator(component, tolerance)
            for component in selected
            if np.any(np.asarray(component.D) != 0.0)
        )
        if not interpolators:
            raise ValueError("selected streaming decomposition has no galaxy pairs")
        if pdf_model == "nig" and any(
            not interpolator.component.has_higher_order
            for interpolator in interpolators
        ):
            raise ValueError(
                "pdf_model='nig' requires halo velocity moments through fourth order"
            )
        if pdf_model == "delta":
            for interpolator in interpolators:
                component = interpolator.component
                scale = max(1.0, float(np.max(np.abs(component.D), initial=0.0)))
                for name in ("J10", "J20", "J02"):
                    maximum = float(
                        np.max(np.abs(getattr(component, name)), initial=0.0)
                    )
                    if maximum > tolerance * scale:
                        raise ValueError(
                            "pdf_model='delta' requires zero velocity raw "
                            f"densities; {component.halo_term}/"
                            f"{component.pair_channel} {name} is nonzero"
                        )

        nodes, weights = legendre.leggauss(n_y)
        self.velocity_moments = velocity_moments
        self.velocity_per_distance = velocity_per_distance
        self.pdf_model = pdf_model
        self.decomposition = decomposition
        self.invalid_pdf = invalid_pdf
        self.y_max = y_max
        self.n_y = n_y
        self.radius_chunk_size = radius_chunk_size
        self.numerical_tolerance = tolerance
        self._components = interpolators
        self._y = y_max * nodes
        self._y_weights = y_max * weights

    @staticmethod
    def _select_components(
        result: GalaxyVelocityMomentsResult,
        decomposition: Decomposition,
    ) -> tuple[PairwiseVelocityMoments, ...]:
        if decomposition == "total":
            return (result.total,)
        if decomposition == "ordered_channels":
            return tuple(
                getattr(result.channels, name)
                for name in ("cc", "cs", "sc", "ss")
            )
        return tuple(
            getattr(container, name)
            for container in (result.one_halo, result.two_halo)
            for name in ("cc", "cs", "sc", "ss")
        )

    def real_space_pair_density(self, radius: ArrayLike) -> FloatArray:
        """Return the selected components' real-space pair-density sum."""
        radius_array = np.asarray(radius, dtype=float)
        if not np.all(np.isfinite(radius_array)) or np.any(radius_array <= 0.0):
            raise ValueError("radius must contain only finite positive values")
        total = np.zeros(radius_array.shape, dtype=float)
        for component in self._components:
            total += component.pair_density(radius_array)
        return total

    def correlation(
        self,
        s: ArrayLike,
        mu: ArrayLike,
    ) -> StreamingCorrelationResult:
        """Calculate ``xi_s`` on the explicit outer grid ``(s, mu)``."""
        s_array = _as_positive_grid("s", s)
        mu_array = _as_mu_grid(mu)
        if self.pdf_model == "delta":
            density_1d = self.real_space_pair_density(s_array)
            pair_density = np.broadcast_to(
                density_1d[:, None],
                (s_array.size, mu_array.size),
            ).copy()
            xi = pair_density / self.velocity_moments.n_g**2 - 1.0
            return self._result(
                s_array,
                mu_array,
                pair_density,
                xi,
                fallback_evaluations=0,
            )

        pair_density = np.empty((s_array.size, mu_array.size), dtype=float)
        fallback_evaluations = 0
        y = self._y[None, None, :]
        y_weights = self._y_weights[None, None, :]
        for start in range(0, s_array.size, self.radius_chunk_size):
            radius_slice = slice(
                start,
                min(start + self.radius_chunk_size, s_array.size),
            )
            s_chunk = s_array[radius_slice]
            separation = s_chunk[:, None, None]
            output_mu = mu_array[None, :, None]
            s_parallel = separation * output_mu
            s_perpendicular = separation * np.sqrt(1.0 - output_mu**2)
            real_radius = np.sqrt(s_perpendicular**2 + y**2)
            real_mu = np.divide(
                y,
                real_radius,
                out=np.zeros_like(real_radius),
                where=real_radius > 0.0,
            )
            velocity = self.velocity_per_distance * (s_parallel - y)
            integrand = np.zeros(real_radius.shape, dtype=float)
            for component in self._components:
                projected = component.project(
                    real_radius,
                    real_mu,
                    require_higher=self.pdf_model == "nig",
                )
                active = projected.active
                if not np.any(active):
                    continue
                density = np.zeros(real_radius.shape, dtype=float)
                if self.pdf_model == "gaussian":
                    if np.any(projected.c2[active] <= 0.0):
                        raise ValueError(
                            "Gaussian streaming encountered non-positive LOS "
                            "variance for an active pair; use pdf_model='delta' "
                            "only for a truly deterministic zero-velocity model"
                        )
                    density[active] = gaussian_pdf(
                        velocity[active],
                        mean=projected.mean[active],
                        variance=projected.c2[active],
                    )
                else:
                    parameters = nig_parameters_from_moments(
                        mean=projected.mean[active],
                        c2=projected.c2[active],
                        c3=projected.c3[active],
                        c4=projected.c4[active],
                        invalid=self.invalid_pdf,
                        numerical_tolerance=self.numerical_tolerance,
                    )
                    fallback_evaluations += int(np.count_nonzero(parameters.fallback))
                    density[active] = nig_pdf(velocity[active], parameters)
                integrand += projected.pair_density * density
            pair_density[radius_slice] = self.velocity_per_distance * np.sum(
                y_weights * integrand,
                axis=-1,
            )

        if not np.all(np.isfinite(pair_density)):
            raise ValueError("streaming integration produced non-finite pair density")
        scale = max(1.0, float(np.max(np.abs(pair_density), initial=0.0)))
        minimum = float(np.min(pair_density, initial=0.0))
        if minimum < -self.numerical_tolerance * scale:
            raise ValueError(
                "streaming integration produced materially negative pair density "
                f"({minimum:.6g})"
            )
        xi = pair_density / self.velocity_moments.n_g**2 - 1.0
        return self._result(
            s_array,
            mu_array,
            pair_density,
            xi,
            fallback_evaluations=fallback_evaluations,
        )

    def _result(
        self,
        s: FloatArray,
        mu: FloatArray,
        pair_density: FloatArray,
        xi: FloatArray,
        *,
        fallback_evaluations: int,
    ) -> StreamingCorrelationResult:
        return StreamingCorrelationResult(
            s=s,
            mu=mu,
            pair_density=pair_density,
            xi=xi,
            pdf_model=self.pdf_model,
            decomposition=self.decomposition,
            fallback_evaluations=fallback_evaluations,
            assumptions={
                "streaming_geometry": "plane_parallel",
                "velocity_per_distance": self.velocity_per_distance,
                "real_parallel_limit": self.y_max,
                "real_parallel_quadrature": f"gauss_legendre_{self.n_y}",
                "pdf_model": self.pdf_model,
                "invalid_pdf_policy": self.invalid_pdf,
                "decomposition": self.decomposition,
                "interpolation": "bounded_linear_in_log_r_of_raw_densities",
            },
        )

    def truncation_sensitivity(
        self,
        s: ArrayLike,
        mu: ArrayLike,
        *,
        factor: float = 2.0,
    ) -> StreamingTruncationSensitivity:
        """Re-evaluate with a wider ``y`` range and report the shift in ``xi_s``.

        The ``1`` in ``1 + xi`` only cancels once the ``y`` quadrature captures
        essentially all of the line-of-sight PDF, so truncating at ``y_max``
        biases ``xi_s`` directly -- and NIG tails are heavier than the Gaussian
        ones the default was sized for. Nothing else measures that.

        A wider range is used rather than a normalization check because the
        moments vary with ``r`` along the integration path, so the integrand is
        a family of PDFs rather than one: its integral is not unity even
        untruncated, and comparing it to one would measure the wrong thing.

        Like the package's other coarsening diagnostics this makes no
        convergence claim. It needs the moment ``r`` grid to reach past the
        widened range, and raises with the usual message if it does not.
        """
        factor = float(factor)
        if not np.isfinite(factor) or factor <= 1.0:
            raise ValueError("factor must be finite and greater than 1")
        # Scale the quadrature order with the range. The integrand is sharply
        # peaked near y = s_parallel, so widening at fixed n_y thins the nodes
        # under that peak and the comparison would measure resolution rather
        # than truncation -- and would look worse the further out it reached.
        wider_n_y = 2 * int(np.ceil(self.n_y * factor / 2.0))
        wider = GalaxyStreamingModel(
            self.velocity_moments,
            velocity_per_distance=self.velocity_per_distance,
            pdf_model=self.pdf_model,
            decomposition=self.decomposition,
            invalid_pdf=self.invalid_pdf,
            y_max=self.y_max * factor,
            n_y=wider_n_y,
            radius_chunk_size=self.radius_chunk_size,
            numerical_tolerance=self.numerical_tolerance,
        )
        here = self.correlation(s, mu).xi
        there = wider.correlation(s, mu).xi
        delta = here - there
        scale = np.maximum(np.abs(there), np.abs(here))
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(scale > 0.0, np.abs(delta) / scale, 0.0)
        return StreamingTruncationSensitivity(
            y_max=self.y_max,
            wider_y_max=wider.y_max,
            delta_xi=delta,
            maximum_absolute_delta=float(np.max(np.abs(delta), initial=0.0)),
            maximum_relative_delta=float(np.max(relative, initial=0.0)),
        )

    def xi_s_smu(self, s: ArrayLike, mu: ArrayLike) -> FloatArray:
        """Convenience method returning only the outer-grid correlation."""
        return self.correlation(s, mu).xi

    def multipoles(
        self,
        s: ArrayLike,
        *,
        ell_max: int = 4,
        n_mu: int = 48,
    ) -> dict[int, FloatArray]:
        """Return even multipoles using Gauss-Legendre orientation quadrature."""
        ell_max = int(ell_max)
        n_mu = int(n_mu)
        if ell_max < 0 or ell_max % 2:
            raise ValueError("ell_max must be a non-negative even integer")
        if n_mu < 2:
            raise ValueError("n_mu must be at least 2")
        nodes, weights = legendre.leggauss(n_mu)
        # xi_s is even in mu for this plane-parallel autocorrelation: under
        # (mu -> -mu, y -> -y) the velocity and the LOS mean both flip and the
        # integral is invariant. Gauss-Legendre nodes are symmetric about zero,
        # so evaluating one hemisphere and mirroring halves the PDF
        # evaluations exactly -- and there are a lot of them, one per
        # (s, mu, y, component).
        nonnegative = nodes >= 0.0
        evaluated = self.correlation(s, nodes[nonnegative]).xi
        xi = np.empty((evaluated.shape[0], n_mu), dtype=float)
        xi[:, nonnegative] = evaluated
        negative = nodes < 0.0
        if np.any(negative):
            positive_of_evaluated = nodes[nonnegative] > 0.0
            xi[:, negative] = evaluated[:, positive_of_evaluated][:, ::-1]
        output: dict[int, FloatArray] = {}
        for ell in range(0, ell_max + 1, 2):
            polynomial = legendre.Legendre.basis(ell)(nodes)
            output[ell] = (2 * ell + 1) * 0.5 * np.sum(
                weights[None, :] * xi * polynomial[None, :],
                axis=1,
            )
        return output

    def multipoles_binned(
        self,
        s_edges: ArrayLike,
        *,
        ell_max: int = 4,
        n_mu: int = 48,
        n_s: int = 7,
    ) -> dict[int, FloatArray]:
        """Return estimator-consistent ``s^2``-weighted bin-averaged multipoles."""
        edges = _as_positive_grid("s_edges", s_edges)
        n_s = int(n_s)
        if edges.size < 2:
            raise ValueError("s_edges must contain at least two entries")
        if n_s < 2:
            raise ValueError("n_s must be at least 2")
        nodes, weights = legendre.leggauss(n_s)
        lower = edges[:-1]
        upper = edges[1:]
        samples = (
            0.5 * (upper + lower)[:, None]
            + 0.5 * (upper - lower)[:, None] * nodes[None, :]
        )
        radial_weights = (
            0.5
            * (upper - lower)[:, None]
            * weights[None, :]
            * samples**2
        )
        point_multipoles = self.multipoles(
            samples.ravel(),
            ell_max=ell_max,
            n_mu=n_mu,
        )
        return {
            ell: np.sum(
                radial_weights * values.reshape(samples.shape),
                axis=1,
            )
            / np.sum(radial_weights, axis=1)
            for ell, values in point_multipoles.items()
        }
