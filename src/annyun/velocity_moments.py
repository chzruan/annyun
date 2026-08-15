"""Compatibility surface for :mod:`annyun.velocity`.

The velocity sector now lives in the :mod:`annyun.velocity` package, split into
``_algebra`` / ``contracts`` / ``results`` / ``integration`` / ``geometry`` in
that dependency order. This module keeps the historical import path working;
new code should import from :mod:`annyun.velocity` (or from the top-level
:mod:`annyun` namespace) directly.
"""

from .velocity import *  # noqa: F401,F403
from .velocity import (  # noqa: F401
    __all__,
    _as_1d_grid,
    _as_field,
    _build_offset_pair_geometry,
    _delta_offset_pair_fields,
    _halo_moment_fields,
    _HostCenterRawMomentField,
    _HostCenterRawMoments,
    _host_center_two_halo_channel,
    _integrate_finite_offset_pair,
    _integrate_offset_field,
    _interpolate_conditional_fields,
    _interpolate_conditional_pair_fields,
    _interpolate_halo_moments,
    _negative_limit,
    _OffsetPairGeometry,
    _require_same_grid,
    _rotate_axisymmetric_raw_moments,
    _separation_geometry,
    _ValidatedHaloPairMoments,
    _validate_pair_factor_input,
    _zero_moments,
)
