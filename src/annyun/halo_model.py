"""HaloModel orchestrator: ingest user arrays, precompute derived quantities."""

from collections.abc import Callable
from functools import cached_property
import warnings
import numpy as np
from numpy.typing import ArrayLike

from .ft import (
    interp_along_last_logx,
    xi2pk_along_axis,
    pk2xi_along_axis,
    paired_k_from_r,
)
from .cosmology import validate_flat_lcdm
from .grids import validate_grids
from .hod import HOD
from .profiles import Profile
from .pair_kernels import _GalaxyPairKernels, _build_galaxy_pair_kernels
from .profile_geometry import _IsotropicSatelliteOffsetKernels
from .radial_shape import (
    OneHaloShapeMoments,
    nfw_concentration_ratio,
    one_halo_shape_moments,
    radial_shape_of,
)
from .result import ClusteringResult, MassResolutionSensitivity
from .velocity import (
    DirectGalaxyVelocityDispersions,
    GalaxyVelocityDispersionProvider,
    GalaxyVelocityMomentsResult,
    HaloPairMomentProvider,
    combine_one_two_halo_channels,
    convolved_two_halo_velocity_moments,
    one_halo_velocity_moments,
    PLACE_DEPENDENT_RESIDUAL_MODEL,
    require_provider_signature,
    two_halo_velocity_moments,
    validate_evaluated_dispersions,
    validate_evaluated_halo_moments,
    _validate_pair_factor_input,
)


def _combine_components(*terms):
    """Sum weighted components, skipping any whose weight is exactly zero.

    A component normalized by a vanishing tracer density is NaN rather than
    zero, because ``0/0`` is undefined (see ``kernels._safe_inv``). Its
    contribution to the total is nonetheless exactly zero — there are no such
    pairs — so the weight decides whether the value is read at all. Writing the
    sum directly would let an undefined component poison a total that is
    perfectly well defined.
    """
    total = None
    for weight, component in terms:
        if weight == 0.0:
            continue
        contribution = weight * component
        total = contribution if total is None else total + contribution
    if total is None:
        return np.zeros_like(terms[0][1])
    return total


class HaloModel:
    """One redshift, one cosmology, one logM grid — all derived quantities eager-cached.

    Parameters
    ----------
    cosmo : astropy FlatLambdaCDM (or compatible)
    z : float
    logM : (N_M,)
        ``log10(M / (M_sun/h))`` integration coordinate.
    dn_dlogM : (N_M,)
        ``dn/dlog10M`` on the mass grid, in ``(h/Mpc)^3`` per dex.
    r : (N_r,)
        Log-spaced comoving separation in ``Mpc/h``.
    xi_hh : (N_M, N_M, N_r)  symmetric in axes 0,1
    profile : Profile instance
    k : (N_k,) optional; defaults to mcfit-paired grid from r.
    transform_r : (N_t,) optional
        Internal log-spaced r grid for Hankel transforms of two-halo satellite
        terms. Defaults to ``r``.
    transform_xi_hh : (N_M, N_M, N_t) optional
        xi_hh evaluated on ``transform_r``. Required if ``transform_r`` extends
        beyond the supplied ``r`` grid.
    two_halo_profile : {'point', 'fourier'}
        How to treat satellite profiles in two-halo terms. ``point`` uses the
        large-scale point-tracer limit for satellites and avoids unstable
        finite-window Hankel ringing. ``fourier`` applies the profile in k-space.
    """

    def __init__(
        self, *, cosmo, z, logM, dn_dlogM, r, xi_hh, profile, k=None,
        transform_r=None, transform_xi_hh=None, two_halo_profile="point",
    ):
        validate_flat_lcdm(cosmo)
        validate_grids(logM=logM, r=r, k=k)
        logM = np.asarray(logM, dtype=float)
        dn_dlogM = np.asarray(dn_dlogM, dtype=float)
        r = np.asarray(r, dtype=float)
        xi_hh = np.asarray(xi_hh, dtype=float)

        N_M = logM.size
        N_r = r.size
        if dn_dlogM.shape != (N_M,):
            raise ValueError(f"dn_dlogM has shape {dn_dlogM.shape}; expected ({N_M},)")
        if xi_hh.shape != (N_M, N_M, N_r):
            raise ValueError(
                f"xi_hh has shape {xi_hh.shape}; expected ({N_M}, {N_M}, {N_r})"
            )
        if not np.all(np.isfinite(xi_hh)):
            raise ValueError("xi_hh must contain only finite values")
        if not isinstance(profile, Profile):
            raise TypeError("profile must be an annyun.Profile instance")
        if two_halo_profile not in {"point", "fourier"}:
            raise ValueError("two_halo_profile must be 'point' or 'fourier'")
        if np.any(dn_dlogM < 0):
            warnings.warn("dn_dlogM has negative entries", UserWarning, stacklevel=2)
        if np.any(np.isnan(dn_dlogM)):
            warnings.warn("dn_dlogM has NaN entries", UserWarning, stacklevel=2)

        # symmetrize xi_hh
        sym = 0.5 * (xi_hh + xi_hh.transpose(1, 0, 2))
        asym = np.max(np.abs(xi_hh - sym))
        scale = np.max(np.abs(xi_hh)) + 1e-300
        if asym / scale > 1e-3:
            raise ValueError(
                f"xi_hh asymmetric beyond tolerance: max|delta|/max|xi| = {asym/scale:.2e}"
            )
        xi_hh = sym

        if k is None:
            k = paired_k_from_r(r)
        else:
            k = np.asarray(k, dtype=float)

        transform_r, transform_xi_hh = self._prepare_transform_xi_hh(
            logM, r, xi_hh, transform_r, transform_xi_hh,
        )
        transform_k = paired_k_from_r(transform_r)

        # eager precompute
        c_arr, R_h_arr = profile.c_and_R(logM, z, cosmo)
        u_s_r = profile.u_r(r, logM, z, cosmo)
        u_s_k = profile.u_k(k, logM, z, cosmo)
        transform_u_s_k = profile.u_k(transform_k, logM, z, cosmo)
        transform_u_s_r = profile.u_r(transform_r, logM, z, cosmo)

        # store
        self.cosmo = cosmo
        self.z = z
        self.logM = logM
        self.dn_dlogM = dn_dlogM
        self.r = r
        self.k = k
        self.transform_r = transform_r
        self.transform_k = transform_k
        self.xi_hh = xi_hh
        self.transform_xi_hh = transform_xi_hh
        self.profile = profile
        self.two_halo_profile = two_halo_profile
        self.c_arr = c_arr
        self.R_h_arr = R_h_arr
        # the satellites' concentration over the halo's, kept with the
        # profile arrays above: all of them describe the profile as it was
        # when the model was built
        self._concentration_bias = float(getattr(profile, "concentration_bias", 1.0))
        self.u_s_r = u_s_r
        self.u_s_k = u_s_k
        self.transform_u_s_k = transform_u_s_k
        self.transform_u_s_r = transform_u_s_r
        self._offset_geometry_cache = {}
        # moments of a radial shape of the satellites' dispersion over the
        # one-halo pairs: they depend on the profile and the grids only
        self._shape_moments_cache: dict[tuple[str, int], OneHaloShapeMoments] = {}
        # The profiled halo-excess transforms depend only on P_hh and the
        # satellite profiles, both fixed here, so they are cached across HOD
        # evaluations rather than rebuilt per call.
        self._profiled_excess_cache: dict = {}

    # The Hankel transforms below are N_M**2 of them and dominate construction
    # -- 146 ms at N_M = 64, scaling as N_M**2 -- while `number_densities` and
    # the HOD-only paths never read them. They are computed on first use and
    # kept, so nothing recomputes and nothing pays for what it does not touch.
    # Grid and input validation stays in __init__: bad input should still fail
    # at construction, not at first observable.

    @cached_property
    def P_hh_transform_k(self):
        """``P_hh`` on the internal transform grid, from ``transform_xi_hh``."""
        k_paired, power = xi2pk_along_axis(
            self.transform_r, self.transform_xi_hh, axis=-1,
        )
        if not np.allclose(k_paired, self.transform_k):
            raise ValueError("internal transform k grid is inconsistent")
        return power

    @cached_property
    def P_hh_k(self):
        """``P_hh`` regridded onto the user's ``k``."""
        return interp_along_last_logx(
            self.transform_k,
            self.P_hh_transform_k,
            self.k,
            bounds_error=False,
            name="P_hh(k)",
        )

    @cached_property
    def lambda_ss_transform_r(self):
        """Satellite-profile self-convolution on the internal transform grid."""
        r_paired, values = pk2xi_along_axis(
            self.transform_k, self.transform_u_s_k ** 2, axis=-1,
        )
        if not np.allclose(r_paired, self.transform_r):
            raise ValueError("internal transform r grid is inconsistent")
        return values

    @cached_property
    def lambda_ss_r(self):
        """Satellite-profile self-convolution on the user's ``r``."""
        return interp_along_last_logx(
            self.transform_r, self.lambda_ss_transform_r, self.r,
        )

    @staticmethod
    def _prepare_transform_xi_hh(logM, r, xi_hh, transform_r, transform_xi_hh):
        N_M = logM.size
        if transform_r is None:
            transform_r = r
            if transform_xi_hh is None:
                transform_xi_hh = xi_hh
        else:
            transform_r = np.asarray(transform_r, dtype=float)
            if transform_xi_hh is None:
                if transform_r[0] < r[0] or transform_r[-1] > r[-1]:
                    raise ValueError(
                        "transform_xi_hh is required when transform_r extends "
                        "outside the supplied r grid"
                    )
                transform_xi_hh = interp_along_last_logx(r, xi_hh, transform_r)
            else:
                transform_xi_hh = np.asarray(transform_xi_hh, dtype=float)
        validate_grids(logM=logM, r=transform_r)
        if transform_xi_hh.shape != (N_M, N_M, transform_r.size):
            raise ValueError(
                "transform_xi_hh has shape "
                f"{transform_xi_hh.shape}; expected ({N_M}, {N_M}, {transform_r.size})"
            )
        if not np.all(np.isfinite(transform_xi_hh)):
            raise ValueError("transform_xi_hh must contain only finite values")
        sym = 0.5 * (transform_xi_hh + transform_xi_hh.transpose(1, 0, 2))
        asym = np.max(np.abs(transform_xi_hh - sym))
        scale = np.max(np.abs(transform_xi_hh)) + 1e-300
        if asym / scale > 1e-3:
            raise ValueError(
                "transform_xi_hh asymmetric beyond tolerance: "
                f"max|delta|/max|xi| = {asym/scale:.2e}"
            )
        return transform_r, sym

    def _evaluate_hod(self, hod, *, include_moments=True):
        arrays = {
            "N_c": hod.N_c(self.logM),
            "N_s": hod.N_s(self.logM),
        }
        if include_moments:
            arrays["NcNs"] = hod.NcNs(self.logM)
            arrays["NsNs_minus_1"] = hod.NsNs_minus_1(self.logM)
        out = {}
        for name, value in arrays.items():
            arr = np.asarray(value, dtype=float)
            if arr.shape != self.logM.shape:
                raise ValueError(
                    f"hod.{name} returned shape {arr.shape}; expected {self.logM.shape}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"hod.{name} must contain only finite values")
            out[name] = arr
        if np.any((out["N_c"] < 0.0) | (out["N_c"] > 1.0)):
            raise ValueError("hod.N_c must be in [0, 1]")
        for name in ("N_s", "NcNs", "NsNs_minus_1"):
            if name not in out:
                continue
            if np.any(out[name] < 0.0):
                raise ValueError(f"hod.{name} must be non-negative")
        # The factorial moments are only used when include_moments is set, and
        # the constraint they carry applies only to the base-class defaults, so
        # an HOD supplying its own moments (a satellite-only diagnostic, say)
        # is deliberately left alone.
        if (
            include_moments
            and isinstance(hod, HOD)
            and hod.uses_default_pair_moments()
        ):
            hod.check_realizable(self.logM, N_c=out["N_c"], N_s=out["N_s"])
        return out

    def number_densities(self, hod):
        """Return (n_c, n_s, n_g) for this HOD."""
        hod_arrays = self._evaluate_hod(hod, include_moments=False)
        N_c = hod_arrays["N_c"]
        N_s = hod_arrays["N_s"]
        return self._number_densities_from_arrays(N_c, N_s)

    def _number_densities_from_arrays(self, N_c, N_s):
        n_c = float(np.trapezoid(self.dn_dlogM * N_c, self.logM))
        n_s = float(np.trapezoid(self.dn_dlogM * N_s, self.logM))
        return n_c, n_s, n_c + n_s

    def _pair_kernels_from_hod_arrays(
        self,
        hod_arrays,
        *,
        pair_density_tolerance=1e-12,
        default_chunk_size=8,
    ) -> _GalaxyPairKernels:
        """Build mass-resolved ordered pair kernels from evaluated HOD arrays."""
        return _build_galaxy_pair_kernels(
            logM=self.logM,
            r=self.r,
            dn_dlogM=self.dn_dlogM,
            N_c=hod_arrays["N_c"],
            N_s=hod_arrays["N_s"],
            NcNs=hod_arrays["NcNs"],
            NsNs_minus_1=hod_arrays["NsNs_minus_1"],
            u_s_r=self.u_s_r,
            lambda_ss_r=self.lambda_ss_r,
            xi_hh=self.xi_hh,
            two_halo_profile=self.two_halo_profile,
            transform_r=self.transform_r,
            transform_k=self.transform_k,
            P_hh_transform_k=self.P_hh_transform_k,
            transform_u_s_k=self.transform_u_s_k,
            pair_density_tolerance=pair_density_tolerance,
            default_chunk_size=default_chunk_size,
            profiled_excess_cache=self._profiled_excess_cache,
        )

    def _galaxy_pair_kernels(
        self,
        hod,
        *,
        pair_density_tolerance=1e-12,
        default_chunk_size=8,
    ) -> _GalaxyPairKernels:
        """Return private reusable pair kernels for an HOD.

        This is intentionally private while the mass-resolved interface is
        exercised by internal observables.  Actual two-halo pair weights are
        yielded lazily in M1 chunks and contain ``1 + xi_hh``; legacy 2PCF
        excess integrals are available through explicitly named methods on the
        returned channel kernels.
        """
        hod_arrays = self._evaluate_hod(hod)
        return self._pair_kernels_from_hod_arrays(
            hod_arrays,
            pair_density_tolerance=pair_density_tolerance,
            default_chunk_size=default_chunk_size,
        )

    def _satellite_offset_kernels(
        self,
        *,
        normalization_tolerance,
        negative_tolerance,
    ) -> _IsotropicSatelliteOffsetKernels:
        """Return a cached finite-profile offset-kernel provider."""
        key = (float(normalization_tolerance), float(negative_tolerance))
        cached = self._offset_geometry_cache.get(key)
        if cached is None:
            cached = _IsotropicSatelliteOffsetKernels(
                y=self.transform_r,
                k=self.transform_k,
                u_s_y=self.transform_u_s_r,
                u_s_k=self.transform_u_s_k,
                halo_radius=self.R_h_arr,
                normalization_tolerance=key[0],
                negative_tolerance=key[1],
            )
            self._offset_geometry_cache[key] = cached
        return cached

    def _satellite_shape_moments(
        self, radial_shape: str, quadrature_points: int
    ) -> OneHaloShapeMoments:
        """Moments of a radial shape over the one-halo pairs on ``(logM, r)``, kept per shape.

        For the halo radii and satellite concentrations the model was built
        with, the ones of its pair kernels: a profile changed in place
        afterwards does not reach one and not the other.
        """
        nfw_concentration_ratio(radial_shape, self.profile)   # refuses other profiles
        key = (radial_shape, int(quadrature_points))
        cached = self._shape_moments_cache.get(key)
        if cached is None:
            cached = one_halo_shape_moments(
                self.r,
                radius=self.R_h_arr,
                concentration=self.c_arr,
                eta=self._concentration_bias,
                radial_shape=radial_shape,
                quadrature_points=key[1],
            )
            self._shape_moments_cache[key] = cached
        return cached

    def galaxy_clustering(self, hod):
        """Totals and per-component decomposition (in both r and k)."""
        hod_arrays = self._evaluate_hod(hod)
        N_c = hod_arrays["N_c"]
        N_s = hod_arrays["N_s"]

        n_c, n_s, n_g = self._number_densities_from_arrays(N_c, N_s)
        f_c = n_c / n_g if n_g > 0 else 0.0
        f_s = n_s / n_g if n_g > 0 else 0.0
        pair_kernels = self._pair_kernels_from_hod_arrays(hod_arrays)

        # 1h terms in r-space
        xi_1cs = pair_kernels.one_halo.cs.normalized_excess(n_c, n_s)
        xi_1ss = pair_kernels.one_halo.ss.normalized_excess(n_s, n_s)

        # 2h_cc in r-space
        xi_2cc = pair_kernels.two_halo.cc.normalized_auto_excess_correlation(n_c)

        if self.two_halo_profile == "point":
            xi_2cs = pair_kernels.two_halo.cs.normalized_excess_correlation(
                n_c, n_s
            )
            xi_2ss = pair_kernels.two_halo.ss.normalized_excess_correlation(
                n_s, n_s
            )
            P_2cs_transform = P_2ss_transform = None
            P_2cs = P_2ss = None
        else:
            P_2cs_transform = pair_kernels.two_halo.cs.normalized_excess_power(
                n_c, n_s
            )
            P_2ss_transform = pair_kernels.two_halo.ss.normalized_auto_excess_power(
                n_s
            )
            P_2cs = interp_along_last_logx(
                self.transform_k, P_2cs_transform, self.k,
                bounds_error=False, name="two-halo cs power",
            )
            P_2ss = interp_along_last_logx(
                self.transform_k, P_2ss_transform, self.k,
                bounds_error=False, name="two-halo ss power",
            )

        # FT each component to fill out the other domain
        _, P_1cs = xi2pk_along_axis(self.r, xi_1cs)
        _, P_1ss = xi2pk_along_axis(self.r, xi_1ss)
        _, P_2cc = xi2pk_along_axis(self.r, xi_2cc)
        if self.two_halo_profile == "point":
            _, P_2cs = xi2pk_along_axis(self.r, xi_2cs)
            _, P_2ss = xi2pk_along_axis(self.r, xi_2ss)
            P_2cs = self._regrid_k(P_2cs)
            P_2ss = self._regrid_k(P_2ss)
        else:
            _, xi_2cs_transform = pk2xi_along_axis(self.transform_k, P_2cs_transform)
            _, xi_2ss_transform = pk2xi_along_axis(self.transform_k, P_2ss_transform)
            xi_2cs = interp_along_last_logx(
                self.transform_r, xi_2cs_transform, self.r,
            )
            xi_2ss = interp_along_last_logx(
                self.transform_r, xi_2ss_transform, self.r,
            )

        # regrid onto user's k/r if mcfit's paired grids differ
        P_1cs = self._regrid_k(P_1cs)
        P_1ss = self._regrid_k(P_1ss)
        P_2cc = self._regrid_k(P_2cc)

        xi_gg = _combine_components(
            (f_c ** 2, xi_2cc),
            (2.0 * f_c * f_s, xi_1cs + xi_2cs),
            (f_s ** 2, xi_1ss + xi_2ss),
        )
        P_gg = _combine_components(
            (f_c ** 2, P_2cc),
            (2.0 * f_c * f_s, P_1cs + P_2cs),
            (f_s ** 2, P_1ss + P_2ss),
        )

        return ClusteringResult(
            r=self.r, k=self.k,
            n_c=n_c, n_s=n_s, n_g=n_g, f_c=f_c, f_s=f_s,
            xi_gg=xi_gg,
            xi_1h_cs=xi_1cs, xi_1h_ss=xi_1ss,
            xi_2h_cc=xi_2cc, xi_2h_cs=xi_2cs, xi_2h_ss=xi_2ss,
            P_gg=P_gg,
            P_1h_cs=P_1cs, P_1h_ss=P_1ss,
            P_2h_cc=P_2cc, P_2h_cs=P_2cs, P_2h_ss=P_2ss,
        )

    def galaxy_velocity_moments(
        self,
        hod,
        halo_moments: HaloPairMomentProvider,
        velocity_dispersions: GalaxyVelocityDispersionProvider | None = None,
        *,
        sigma_c_sq: ArrayLike | Callable[[np.ndarray], ArrayLike] | None = None,
        sigma_s_sq: ArrayLike | Callable[[np.ndarray], ArrayLike] | None = None,
        profile_geometry: str = "host_center",
        mass_chunk_size: int = 8,
        geometry_mu_order: int = 16,
        geometry_radius_chunk_size: int = 4,
        geometry_normalization_tolerance: float = 5e-3,
        geometry_negative_kernel_tolerance: float = 1e-7,
        numerical_tolerance: float = 1e-12,
        symmetry_tolerance: float = 1e-8,
        shape_quadrature_points: int = 48,
    ) -> GalaxyVelocityMomentsResult:
        """Calculate pairwise galaxy velocity moments through fourth order.

        A second-order-only halo provider remains valid. The optional complete
        ``c30_h``, ``c12_h``, ``c40_h``, ``c22_h``, ``c04_h`` set enables
        higher moments in host-centre mode and in the Gaussian one-halo terms.

        Parameters
        ----------
        hod : HOD-like
            Occupation provider.  The same ``N_c``, ``N_s``, ``NcNs``, and
            ``NsNs_minus_1`` methods and validation as
            :meth:`galaxy_clustering` are used.
        halo_moments : HaloPairMomentProvider
            Conditional halo-centre ``m10_h``, ``c20_h``, and ``c02_h`` on
            ``(M1, M2, r)``. The complete higher-order set ``c30_h``,
            ``c12_h``, ``c40_h``, ``c22_h``, and ``c04_h`` is optional. Use
            :class:`TabulatedHaloPairMoments` or
            :class:`CallableHaloPairMoments`.
        velocity_dispersions : GalaxyVelocityDispersionProvider, optional
            Provider of the one-dimensional residual variances
            ``sigma_c_sq(M)`` and ``sigma_s_sq(M)``.  No virial relation is
            assumed.  Alternatively provide both direct keyword arguments.
            A provider with ``radial_shape="jeans"``
            (:class:`annyun.velocity.HaloDispersionVelocityBias`) makes a
            satellite's variance depend on its place in the halo, with
            ``sigma_s_sq(M)`` its mean over a halo's satellites; see the
            notes. It needs an :class:`annyun.NFWProfile`.
        sigma_c_sq, sigma_s_sq : array_like or callable, optional
            Direct residual-variance inputs on ``self.logM``.  A callable is
            evaluated as ``field(self.logM)``.  These cannot be combined with
            ``velocity_dispersions``.
        profile_geometry : {'host_center', 'convolved_second_order',
                            'convolved_fourth_order'}
            Fast two-halo approximation in which halo moments are evaluated at
            ``R = r`` and ``R_hat = r_hat``. Satellite profiles affect pair
            weights when ``two_halo_profile='fourier'``; point mode retains
            the legacy host-centre pair weights. ``convolved_second_order``
            instead integrates finite satellite offsets and radial/transverse
            rotations through second velocity order. It requires
            ``two_halo_profile='fourier'``, halo
            moments on ``transform_r``, and enough ``transform_r`` margin to
            cover every required halo-centre separation without extrapolation.
            Higher-order inputs raise ``NotImplementedError`` in this mode;
            use ``convolved_fourth_order`` with the complete higher-moment set
            to apply the analytic rank-three and rank-four rotations on the
            same finite-profile quadrature.
        mass_chunk_size : int, default 8
            Number of first-axis mass bins evaluated per two-halo weight chunk.
            This bounds host-centre and delta-profile tensors. The finite
            geometry path already streams individual mass pairs and uses
            ``geometry_radius_chunk_size`` for its dominant angular arrays.
        geometry_mu_order : int, default 16
            Gauss-Legendre order for the exact mode's offset polar angle.
        geometry_radius_chunk_size : int, default 4
            Number of output separations processed per exact-geometry chunk.
        geometry_normalization_tolerance : float, default 5e-3
            Allowed numerical error in resolved profile-kernel volume integrals.
        geometry_negative_kernel_tolerance : float, default 1e-7
            Relative tolerance for negative Hankel ringing in cached cross-profile
            offset kernels. Larger negative values raise an error.
        numerical_tolerance : float, default 1e-12
            Relative tolerance for roundoff-level negative pair densities or
            variances. Material negative values raise ``ValueError``. A
            tolerated negative pair density is reported and set to zero;
            tolerated negative variances remain visible and are never clipped.
        symmetry_tolerance : float, default 1e-8
            Relative tolerance for halo-moment symmetry under ``M1 <-> M2``.
        shape_quadrature_points : int, default 48
            Gauss-Legendre points per panel for the one-halo satellite pairs
            of a radial shape (:func:`annyun.radial_shape.one_halo_shape_moments`).
            Not used without one.

        Returns
        -------
        GalaxyVelocityMomentsResult
            Ordered ``cc``, ``cs``, ``sc``, and ``ss`` channels for separate
            one- and two-halo contributions, their channel-wise sums, and the
            public all-galaxy total. Every component exposes ``D`` and its
            raw-moment densities. With higher inputs these include ``J30``,
            ``J12``, ``J40``, ``J22``, and ``J04``, plus the corresponding raw
            and central moments. Second-order providers leave those optional
            fields as ``None``. Undefined
            normalized moments are NaN where ``D == 0``. The all-galaxy
            ``pair_density``, ``m10``, ``c20``, ``c02``, optional higher
            central moments, and LOS projection are also forwarded directly
            by the result. Convenience methods
            expose ordered-channel selection, ``cs + sc``, total one-halo,
            total two-halo, and all-pair moments.

        Notes
        -----
        The ordered pair is defined by ``r_vec = x_2 - x_1`` and
        ``delta_v = v_2 - v_1``, with
        ``v_r = dot(delta_v, r_hat)``.  Coherent infall therefore normally
        has negative ``m10``.  ``v_t`` is one signed transverse component;
        its odd moments vanish after orientation averaging.

        Raw moments are integrated before normalization.  In particular,
        mixing masses or channels with different ``m10_h`` contributes to
        ``c20`` through the between-component variance.  The total adds
        ``cs`` and ``sc`` once each, exactly reproducing the existing
        auto-correlation's ordered-pair factor of two without inserting a
        separate numerical factor.

        One-halo ``cs/sc`` and ``ss`` raw densities are evaluated directly
        through the same mass-resolved HOD-factorial-moment and profile kernels
        used by :meth:`galaxy_clustering`.

        The pair-density closure ``D = n_g**2 (1 + xi_gg)`` is exact in
        ``host_center`` for either ``two_halo_profile``, because the density
        and the 2PCF come from one kernel. The convolved modes rebuild the
        density by real-space quadrature while :meth:`galaxy_clustering` keeps
        the Fourier route, so there the two agree only to the accuracy of both
        quadratures -- roughly a percent -- rather than identically.

        With a radial shape of the satellites' dispersion
        (``velocity_dispersions.radial_shape="jeans"``, the scheme of
        :class:`annyun.velocity.HaloDispersionVelocityBias` and of
        :func:`annyun.populate.populate_hod`) every pair density is unchanged
        and the velocity moments are:

        - one-halo pairs, second and fourth order, radial and transverse: the
          pair's variance and its square are averaged over the pairs at each
          separation and mass (:mod:`annyun.radial_shape`): a
          central-satellite pair reads the shape at its separation, a
          satellite pair the profile's convolutions weighted with the shape.
          Their odd moments vanish as before.
        - two-halo pairs, every ``profile_geometry``: each satellite keeps the
          variance averaged over its halo, so the first, second and third
          moments are those without the shape; the fourth moments gain the
          factor ``<S^4>`` on the satellite's own fourth moment. This takes
          the place of a satellite in its halo as independent of the galaxy
          of the other halo. That is exact for haloes placed at random and an
          approximation for clustered ones, in every ``profile_geometry``:
          pairs near the exclusion scale select satellites on the near side
          of their halo (``docs/galaxy_velocity_moments.md``, "Not covered",
          has an estimate of the size).

        The shape needs an :class:`annyun.NFWProfile` with the NFW density
        (:func:`annyun.radial_shape.nfw_concentration_ratio`) and uses the
        halo radii and concentrations the model was built with.

        A scatter of the halo dispersion at fixed mass is not part of this:
        the fourth moments lack ``fourth_moment_ratio`` with or without a
        shape.

        ``profile_geometry='host_center'`` with ``two_halo_profile='fourier'``
        convolves the pair weight but still reads halo moments at ``R = r``.
        That is a small correction well outside a halo radius and not a small
        one inside it, so a warning is issued when the ``r`` grid reaches
        below the largest halo radius.
        """
        tolerance = float(numerical_tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("numerical_tolerance must be finite and non-negative")
        if profile_geometry not in {
            "host_center",
            "convolved_second_order",
            "convolved_fourth_order",
        }:
            raise ValueError(
                "profile_geometry must be 'host_center', "
                "'convolved_second_order', or 'convolved_fourth_order'"
            )
        if (
            profile_geometry in {"convolved_second_order", "convolved_fourth_order"}
            and self.two_halo_profile != "fourier"
        ):
            raise ValueError(
                f"profile_geometry={profile_geometry!r} requires "
                "two_halo_profile='fourier' so pair densities use the same "
                "finite-profile convention as galaxy_clustering"
            )
        mixed_profile_convention = (
            profile_geometry == "host_center"
            and self.two_halo_profile == "fourier"
        )
        if mixed_profile_convention and float(self.r[0]) < float(
            np.max(self.R_h_arr)
        ):
            # The pair weight is profile-convolved while the halo moments are
            # read at R = r, unconvolved. Below a halo radius that is not a
            # small correction: exclusion makes 1 + xi_hh vanish there, but the
            # smeared weight does not, so the moments get read from inside the
            # exclusion zone where they have no defined value.
            warnings.warn(
                "profile_geometry='host_center' with two_halo_profile="
                "'fourier' convolves the pair weight but evaluates the halo "
                f"moments at R = r; the r grid reaches {float(self.r[0]):.3g} "
                f"Mpc/h, below the largest halo radius "
                f"{float(np.max(self.R_h_arr)):.3g} Mpc/h, where that mixes "
                "two conventions. Use profile_geometry='convolved_second_order'"
                " or 'convolved_fourth_order' there, or two_halo_profile="
                "'point'.",
                UserWarning,
                stacklevel=2,
            )
        mass_chunk_size = int(mass_chunk_size)
        if mass_chunk_size <= 0:
            raise ValueError("mass_chunk_size must be positive")
        if not isinstance(halo_moments, HaloPairMomentProvider):
            raise TypeError("halo_moments must implement HaloPairMomentProvider")
        require_provider_signature(halo_moments, "halo_moments", ("r", "logM"))

        direct_supplied = sigma_c_sq is not None or sigma_s_sq is not None
        if velocity_dispersions is not None and direct_supplied:
            raise ValueError(
                "provide velocity_dispersions or direct sigma_c_sq/sigma_s_sq, not both"
            )
        if velocity_dispersions is None:
            if sigma_c_sq is None or sigma_s_sq is None:
                raise ValueError(
                    "both sigma_c_sq and sigma_s_sq are required when "
                    "velocity_dispersions is not provided"
                )
            velocity_dispersions = DirectGalaxyVelocityDispersions(
                sigma_c_sq=sigma_c_sq,
                sigma_s_sq=sigma_s_sq,
            )
        if not isinstance(
            velocity_dispersions, GalaxyVelocityDispersionProvider
        ):
            raise TypeError(
                "velocity_dispersions must implement "
                "GalaxyVelocityDispersionProvider"
            )
        require_provider_signature(
            velocity_dispersions, "velocity_dispersions", ("logM",)
        )
        # raises for a shape the model does not know: none is ignored silently
        radial_shape = radial_shape_of(velocity_dispersions)

        hod_arrays = self._evaluate_hod(hod)
        N_c = hod_arrays["N_c"]
        N_s = hod_arrays["N_s"]
        n_c, n_s, n_g = self._number_densities_from_arrays(N_c, N_s)
        halo_moment_r = (
            self.r
            if profile_geometry == "host_center"
            else self.transform_r
        )
        shape = (self.logM.size, self.logM.size, halo_moment_r.size)
        evaluated_halo_moments = validate_evaluated_halo_moments(
            halo_moments.evaluate(r=halo_moment_r, logM=self.logM),
            shape=shape,
            tolerance=tolerance,
            symmetry_tolerance=symmetry_tolerance,
        )
        _validate_pair_factor_input(
            "conditional halo correlation",
            (
                self.xi_hh
                if profile_geometry == "host_center"
                else self.transform_xi_hh
            ),
            tolerance,
        )
        if (
            profile_geometry == "convolved_second_order"
            and evaluated_halo_moments.has_higher_order
        ):
            raise NotImplementedError(
                "profile_geometry='convolved_second_order' accepts moments only "
                "through second order; use "
                "profile_geometry='convolved_fourth_order' for the complete "
                "higher-moment set"
            )
        if (
            profile_geometry == "convolved_fourth_order"
            and not evaluated_halo_moments.has_higher_order
        ):
            raise ValueError(
                "profile_geometry='convolved_fourth_order' requires all of "
                "c30_h, c12_h, c40_h, c22_h, and c04_h"
            )
        evaluated_dispersions = validate_evaluated_dispersions(
            velocity_dispersions.evaluate(logM=self.logM),
            shape=(self.logM.size,),
            tolerance=tolerance,
        )
        satellite_shape = None
        satellite_fourth_excess = None
        if radial_shape is not None:
            satellite_shape = self._satellite_shape_moments(
                radial_shape, shape_quadrature_points
            )
            if evaluated_halo_moments.has_higher_order:
                satellite_fourth_excess = satellite_shape.satellite_fourth_excess(
                    evaluated_dispersions.sigma_s_sq
                )

        pair_kernels = self._pair_kernels_from_hod_arrays(
            hod_arrays,
            pair_density_tolerance=tolerance,
            default_chunk_size=mass_chunk_size,
        )
        one_halo = one_halo_velocity_moments(
            pair_kernels=pair_kernels.one_halo,
            dispersions=evaluated_dispersions,
            tolerance=tolerance,
            include_higher_order=evaluated_halo_moments.has_higher_order,
            satellite_shape=satellite_shape,
        )
        if profile_geometry == "host_center":
            two_halo = two_halo_velocity_moments(
                pair_kernels=pair_kernels.two_halo,
                halo_moments=evaluated_halo_moments,
                dispersions=evaluated_dispersions,
                tolerance=tolerance,
                profile_geometry=profile_geometry,
                chunk_size=mass_chunk_size,
                satellite_fourth_excess=satellite_fourth_excess,
            )
        else:
            offset_kernels = self._satellite_offset_kernels(
                normalization_tolerance=geometry_normalization_tolerance,
                negative_tolerance=geometry_negative_kernel_tolerance,
            )
            two_halo = convolved_two_halo_velocity_moments(
                pair_kernels=pair_kernels.two_halo,
                source_r=self.transform_r,
                xi_hh=self.transform_xi_hh,
                halo_moments=evaluated_halo_moments,
                dispersions=evaluated_dispersions,
                offset_kernels=offset_kernels,
                tolerance=tolerance,
                mu_order=geometry_mu_order,
                radius_chunk_size=geometry_radius_chunk_size,
                mass_chunk_size=mass_chunk_size,
                maximum_moment_order=(
                    4 if profile_geometry == "convolved_fourth_order" else 2
                ),
                satellite_fourth_excess=satellite_fourth_excess,
            )
        channels, total = combine_one_two_halo_channels(
            one_halo,
            two_halo,
            tolerance=tolerance,
        )
        geometry_assumptions: dict[str, object] = {}
        if profile_geometry != "host_center":
            # Read after the calculation: cross-profile kernels are built
            # lazily, so this is only complete once every mass pair is visited.
            geometry_assumptions["offset_kernel_normalization_correction"] = (
                offset_kernels.maximum_normalization_correction
            )
        if radial_shape is not None:
            geometry_assumptions["satellite_radial_shape"] = radial_shape
            geometry_assumptions["two_halo_satellite_variance"] = (
                "halo_mean_with_fourth_moment_factor"
                if satellite_fourth_excess is not None
                else "halo_mean"
            )
        return GalaxyVelocityMomentsResult(
            r=self.r,
            n_c=n_c,
            n_s=n_s,
            n_g=n_g,
            one_halo=one_halo,
            two_halo=two_halo,
            channels=channels,
            total=total,
            profile_geometry=profile_geometry,
            assumptions={
                "profile_geometry": profile_geometry,
                "two_halo_profile": self.two_halo_profile,
                "satellite_profiles": (
                    "pair_weight_only"
                    if profile_geometry == "host_center"
                    else "finite_offset_convolution"
                ),
                "residual_model": (
                    "independent_isotropic_gaussian"
                    if radial_shape is None
                    else PLACE_DEPENDENT_RESIDUAL_MODEL
                ),
                "maximum_moment_order": (
                    4 if evaluated_halo_moments.has_higher_order else 2
                ),
                "halo_moment_symmetry_tolerance": float(symmetry_tolerance),
                "mixed_profile_convention": mixed_profile_convention,
                **geometry_assumptions,
            },
            numerical_tolerance=tolerance,
        )

    def mass_resolution_sensitivity(self, hod) -> MassResolutionSensitivity:
        """Re-evaluate clustering on every other mass node and report the shift.

        Every mass integral here is trapezoidal in ``log10 M`` over a steeply
        falling HMF times a steeply rising HOD, and nothing else on the
        point-grid path says how well that is resolved -- the binned model has
        :meth:`BinnedHaloModel.coarsening_sensitivity`, this is its analogue.

        Coarsening uses a subset of the supplied nodes, keeping both endpoints,
        so no input is re-interpolated and the difference is a pure resolution
        effect. Like its binned counterpart it makes no convergence claim.
        """
        size = self.logM.size
        if size < 5:
            raise ValueError(
                "mass-resolution sensitivity needs at least 5 mass nodes; "
                f"got {size}"
            )
        indices = np.unique(np.concatenate([np.arange(0, size, 2), [size - 1]]))
        pair = np.ix_(indices, indices)
        coarse = HaloModel(
            cosmo=self.cosmo,
            z=self.z,
            logM=self.logM[indices],
            dn_dlogM=self.dn_dlogM[indices],
            r=self.r,
            xi_hh=self.xi_hh[pair],
            profile=self.profile,
            k=self.k,
            transform_r=self.transform_r,
            transform_xi_hh=self.transform_xi_hh[pair],
            two_halo_profile=self.two_halo_profile,
        )
        fine_result = self.galaxy_clustering(hod)
        coarse_result = coarse.galaxy_clustering(hod)
        return MassResolutionSensitivity(
            coarse_logM=self.logM[indices],
            delta_n_c=fine_result.n_c - coarse_result.n_c,
            delta_n_s=fine_result.n_s - coarse_result.n_s,
            delta_n_g=fine_result.n_g - coarse_result.n_g,
            delta_xi_gg=fine_result.xi_gg - coarse_result.xi_gg,
        )

    def _regrid_k(self, arr):
        """If FT returned a paired k-grid different from self.k, log-log interpolate."""
        paired = paired_k_from_r(self.r)
        if paired.size == self.k.size and np.allclose(paired, self.k):
            return arr
        # np.interp clamps rather than extrapolating, which turns a k grid
        # wider than mcfit's paired one into a flat tail that looks like a
        # result. Say so.
        if self.k[0] < paired[0] or self.k[-1] > paired[-1]:
            warnings.warn(
                f"requested k range [{self.k[0]:.6g}, {self.k[-1]:.6g}] extends "
                f"outside mcfit's paired grid [{paired[0]:.6g}, "
                f"{paired[-1]:.6g}]; the component power is clamped to its edge "
                "values there, not extrapolated.",
                UserWarning,
                stacklevel=2,
            )
        return np.interp(np.log(self.k), np.log(paired), arr)

    def _regrid_r(self, arr):
        from .ft import paired_r_from_k
        paired = paired_r_from_k(self.k)
        if paired.size == self.r.size and np.allclose(paired, self.r):
            return arr
        return np.interp(np.log(self.r), np.log(paired), arr)
