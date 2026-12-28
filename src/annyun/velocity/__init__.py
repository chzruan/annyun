"""Pairwise galaxy velocity moments.

The canonical halo-pair array layout is ``(M1, M2, r)``, matching
``HaloModel.xi_hh``.  The baseline galaxy model writes a galaxy velocity as
the host-halo bulk velocity plus a zero-mean, independent, isotropic Gaussian
residual.  Gaussianity is not needed below second order, but the independence
and isotropy assumptions are part of this package's public contract.

Pairs are ordered from object 1 to object 2, so ``r_vec = x_2 - x_1`` and
``delta_v = v_2 - v_1``; coherent infall normally gives ``m10 < 0``. ``v_t``
is one signed transverse component. Distances and masses follow ``HaloModel``
(``Mpc/h`` and ``log10(M / (M_sun/h))``); velocity units are user-selected and
must be consistent across halo moments and residual variances.

Tabulated adapters require the exact ``HaloModel`` grids.  They deliberately
do not interpolate or extrapolate.  Callable halo-moment fields receive
broadcast-ready arguments with shapes ``(1, 1, N_r)``, ``(N_M, 1, 1)``, and
``(1, N_M, 1)`` for ``r``, ``logM1``, and ``logM2``, respectively, and must
return the explicit canonical shape ``(N_M, N_M, N_r)``.

The default two-halo implementation uses ``profile_geometry="host_center"``:
satellite profiles affect the shared pair weights, while halo moments are
evaluated at the observed separation with ``R = r`` and ``R_hat = r_hat``.
The optional ``"convolved_second_order"`` reference mode integrates finite
isotropic satellite offsets and radial/transverse rotations through second
order. ``"convolved_fourth_order"`` uses the same pair quadrature and adds the
analytic azimuth-averaged rank-three and rank-four tensor rotations.

Layout
------
``_algebra``    array-level moment algebra, depending on nothing else here
``contracts``   halo-moment and dispersion providers, and their validators
``results``     result containers and the raw-density normalization
``integration`` one-halo and host-centre two-halo integration
``geometry``    the finite-profile convolution quadrature

The dependency order is exactly that list, so there is no cycle to work
around. Names are re-exported here, and :mod:`annyun.velocity_moments` remains
as a compatibility surface for existing imports.
"""

from ._algebra import (
    CentralVelocityMoments,
    RawVelocityMoments,
    _as_1d_grid,
    _as_field,
    _negative_limit,
    _require_same_grid,
    _validate_pair_factor_input,
    PLACE_DEPENDENT_RESIDUAL_MODEL,
    central_to_raw_moments,
    dress_with_isotropic_residual,
    isotropic_gaussian_pair_densities,
    raw_to_central_moments,
    validate_variance,
)
from .contracts import (
    CallableGalaxyVelocityDispersions,
    CallableHaloPairMoments,
    DirectGalaxyVelocityDispersions,
    GalaxyVelocityDispersionProvider,
    GalaxyVelocityDispersions,
    GaussianVelocityBias,
    HaloDispersionVelocityBias,
    HaloPairMomentProvider,
    HaloPairMoments,
    SampledHaloVelocityDispersions,
    TabulatedGalaxyVelocityDispersions,
    TabulatedHaloPairMoments,
    _ValidatedHaloPairMoments,
    refuse_radial_shape,
    require_provider_signature,
    validate_evaluated_dispersions,
    validate_evaluated_halo_moments,
)
from ._binned_offset_operator import (
    clear_offset_quadrature_operator_cache,
    offset_quadrature_operator_cache_info,
)
from .geometry import (
    convolved_binned_two_halo_channel,
    _build_offset_pair_geometry,
    _delta_offset_pair_fields,
    _halo_moment_fields,
    _integrate_finite_offset_pair,
    _integrate_offset_field,
    _interpolate_conditional_fields,
    _interpolate_conditional_pair_fields,
    _interpolate_halo_moments,
    _OffsetPairGeometry,
    _rotate_axisymmetric_raw_moments,
    _separation_geometry,
    convolved_two_halo_velocity_moments,
)
from .integration import (
    _HostCenterRawMomentField,
    _HostCenterRawMoments,
    _host_center_two_halo_channel,
    one_halo_velocity_moments,
    two_halo_velocity_moments,
)
from .results import (
    GalaxyVelocityMomentsResult,
    LOSVelocityMoments,
    OrderedPairVelocityMoments,
    PairwiseVelocityMoments,
    _zero_moments,
    combine_moment_densities,
    combine_one_two_halo_channels,
    moments_from_densities,
    project_los_moments,
)

__all__ = [
    "CallableGalaxyVelocityDispersions",
    "CallableHaloPairMoments",
    "CentralVelocityMoments",
    "DirectGalaxyVelocityDispersions",
    "GalaxyVelocityDispersionProvider",
    "GalaxyVelocityDispersions",
    "GalaxyVelocityMomentsResult",
    "GaussianVelocityBias",
    "HaloDispersionVelocityBias",
    "SampledHaloVelocityDispersions",
    "HaloPairMomentProvider",
    "HaloPairMoments",
    "LOSVelocityMoments",
    "OrderedPairVelocityMoments",
    "PairwiseVelocityMoments",
    "RawVelocityMoments",
    "TabulatedGalaxyVelocityDispersions",
    "TabulatedHaloPairMoments",
    "central_to_raw_moments",
    "combine_moment_densities",
    "combine_one_two_halo_channels",
    "convolved_two_halo_velocity_moments",
    "PLACE_DEPENDENT_RESIDUAL_MODEL",
    "dress_with_isotropic_residual",
    "isotropic_gaussian_pair_densities",
    "moments_from_densities",
    "one_halo_velocity_moments",
    "project_los_moments",
    "raw_to_central_moments",
    "two_halo_velocity_moments",
    "validate_evaluated_dispersions",
    "validate_evaluated_halo_moments",
    "validate_variance",
]
