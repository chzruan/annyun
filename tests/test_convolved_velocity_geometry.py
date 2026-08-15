import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from annyun import CallableHaloPairMoments, HaloModel
from annyun.hod import HOD
from annyun.profiles import Profile
from annyun.velocity_moments import (
    RawVelocityMoments,
    _interpolate_conditional_pair_fields,
    _rotate_axisymmetric_raw_moments,
    _separation_geometry,
)


class _ArrayHOD(HOD):
    def __init__(self, N_c, N_s, NcNs=None, NsNs=None):
        self._N_c = np.asarray(N_c, dtype=float)
        self._N_s = np.asarray(N_s, dtype=float)
        self._NcNs = (
            np.zeros_like(self._N_c) if NcNs is None else np.asarray(NcNs)
        )
        self._NsNs = (
            np.zeros_like(self._N_c) if NsNs is None else np.asarray(NsNs)
        )

    def N_c(self, logM):
        return self._N_c.copy()

    def N_s(self, logM):
        return self._N_s.copy()

    def NcNs(self, logM):
        return self._NcNs.copy()

    def NsNs_minus_1(self, logM):
        return self._NsNs.copy()


class _DeltaProfile(Profile):
    def c_and_R(self, logM, z, cosmo):
        size = np.asarray(logM).size
        return np.ones(size), np.zeros(size)

    def u_r(self, r, logM, z, cosmo):
        return np.zeros((np.asarray(logM).size, np.asarray(r).size))

    def u_k(self, k, logM, z, cosmo):
        return np.ones((np.asarray(logM).size, np.asarray(k).size))


class _GaussianProfile(Profile):
    def __init__(self, width):
        self.width = float(width)

    def c_and_R(self, logM, z, cosmo):
        size = np.asarray(logM).size
        return np.ones(size), np.full(size, 6.0 * self.width)

    def u_r(self, r, logM, z, cosmo):
        radius = np.asarray(r, dtype=float)[None, :]
        normalization = (2.0 * np.pi * self.width**2) ** -1.5
        values = normalization * np.exp(-0.5 * (radius / self.width) ** 2)
        return np.broadcast_to(values, (np.asarray(logM).size, radius.size)).copy()

    def u_k(self, k, logM, z, cosmo):
        wave = np.asarray(k, dtype=float)[None, :]
        values = np.exp(-0.5 * (wave * self.width) ** 2)
        return np.broadcast_to(values, (np.asarray(logM).size, wave.size)).copy()


def _make_model(profile, *, r=None, xi_function=None):
    logM = np.array([11.0, 12.0, 13.0])
    if r is None:
        r = np.geomspace(1.0, 10.0, 6)
    transform_r = np.geomspace(1e-3, 100.0, 384)
    mass_factor = np.array([0.9, 1.0, 1.1])
    if xi_function is None:
        xi_function = lambda radius: np.zeros_like(radius)

    def xi_on(grid):
        radial = np.asarray(xi_function(grid), dtype=float)
        return (
            mass_factor[:, None, None]
            * mass_factor[None, :, None]
            * radial[None, None, :]
        )

    return HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=np.ones(logM.size),
        r=np.asarray(r, dtype=float),
        xi_hh=xi_on(r),
        transform_r=transform_r,
        transform_xi_hh=xi_on(transform_r),
        profile=profile,
        two_halo_profile="fourier",
    )


def _constant_moments(m10=-20.0, c20=100.0, c02=80.0):
    def full(value):
        return lambda radius, mass1, mass2: (
            value + np.zeros_like(radius + mass1 + mass2)
        )

    return CallableHaloPairMoments(
        m10=full(m10),
        c20=full(c20),
        c02=full(c02),
    )


def _higher_constant_moments():
    def full(value):
        return lambda radius, mass1, mass2: (
            value + np.zeros_like(radius + mass1 + mass2)
        )

    return CallableHaloPairMoments(
        m10=full(-20.0),
        c20=full(100.0),
        c02=full(80.0),
        c30=full(-30.0),
        c12=full(-10.0),
        c40=full(40_000.0),
        c22=full(8_000.0),
        c04=full(20_000.0),
    )


def _varying_moments():
    return CallableHaloPairMoments(
        m10=lambda radius, mass1, mass2: (
            -10.0 - 2.0 * radius + np.zeros_like(mass1 + mass2)
        ),
        c20=lambda radius, mass1, mass2: (
            25.0 + 0.5 * radius + np.zeros_like(mass1 + mass2)
        ),
        c02=lambda radius, mass1, mass2: (
            9.0 + 0.2 * radius + np.zeros_like(mass1 + mass2)
        ),
    )


def _higher_gaussian_varying_moments():
    def c20(radius, mass1, mass2):
        return 25.0 + 0.5 * radius + np.zeros_like(mass1 + mass2)

    def c02(radius, mass1, mass2):
        return 9.0 + 0.2 * radius + np.zeros_like(mass1 + mass2)

    return CallableHaloPairMoments(
        m10=lambda radius, mass1, mass2: (
            -10.0 - 2.0 * radius + np.zeros_like(mass1 + mass2)
        ),
        c20=c20,
        c02=c02,
        c30=lambda radius, mass1, mass2: np.zeros_like(
            radius + mass1 + mass2
        ),
        c12=lambda radius, mass1, mass2: np.zeros_like(
            radius + mass1 + mass2
        ),
        c40=lambda radius, mass1, mass2: 3.0
        * c20(radius, mass1, mass2) ** 2,
        c22=lambda radius, mass1, mass2: c20(radius, mass1, mass2)
        * c02(radius, mass1, mass2),
        c04=lambda radius, mass1, mass2: 3.0
        * c02(radius, mass1, mass2) ** 2,
    )


def _calculate(model, hod, moments, geometry, *, radius_chunk_size=2):
    return model.galaxy_velocity_moments(
        hod,
        moments,
        sigma_c_sq=np.full(model.logM.size, 4.0),
        sigma_s_sq=np.full(model.logM.size, 9.0),
        profile_geometry=geometry,
        geometry_mu_order=24,
        geometry_radius_chunk_size=radius_chunk_size,
    )


def test_R_zero_geometry_is_explicit_and_safe():
    R, gamma = _separation_geometry(
        np.array([1.0]),
        np.array([1.0]),
        np.array([1.0]),
        tolerance=1e-12,
    )

    assert R[0, 0, 0] == 0.0
    assert gamma[0, 0, 0] == 0.0


def test_fourth_order_raw_rotation_has_correct_host_axis_limits():
    raw = RawVelocityMoments(
        m10=np.array([-2.0]),
        m20=np.array([11.0]),
        m02=np.array([5.0]),
        m30=np.array([-31.0]),
        m12=np.array([-7.0]),
        m40=np.array([181.0]),
        m22=np.array([29.0]),
        m04=np.array([53.0]),
    )

    parallel = _rotate_axisymmetric_raw_moments(raw, np.array([1.0]))
    reversed_pair = _rotate_axisymmetric_raw_moments(raw, np.array([-1.0]))

    for name in ("m20", "m02", "m40", "m22", "m04"):
        np.testing.assert_allclose(
            getattr(parallel, name), getattr(raw, name), rtol=2e-15
        )
        np.testing.assert_allclose(
            getattr(reversed_pair, name),
            getattr(raw, name),
            rtol=2e-15,
        )
    for name in ("m10", "m30", "m12"):
        np.testing.assert_allclose(
            getattr(parallel, name), getattr(raw, name), rtol=2e-15
        )
        np.testing.assert_allclose(
            getattr(reversed_pair, name),
            -getattr(raw, name),
            rtol=2e-15,
        )


def test_fourth_order_raw_rotation_matches_direct_angular_monte_carlo():
    rng = np.random.default_rng(314159)
    n_draw = 600_000
    gamma = 0.37
    transverse = np.sqrt(1.0 - gamma**2)

    radial_state = rng.uniform(-1.0, 1.0, size=n_draw)
    radial_velocity = -0.8 + 1.3 * radial_state
    transverse_radius = (
        (1.0 + 0.25 * radial_state)
        * rng.rayleigh(scale=0.9, size=n_draw)
    )
    transverse_angle = rng.uniform(0.0, 2.0 * np.pi, size=n_draw)
    transverse_x = transverse_radius * np.cos(transverse_angle)
    transverse_y = transverse_radius * np.sin(transverse_angle)
    raw = RawVelocityMoments(
        m10=np.array([np.mean(radial_velocity)]),
        m20=np.array([np.mean(radial_velocity**2)]),
        m02=np.array([np.mean(transverse_x**2)]),
        m30=np.array([np.mean(radial_velocity**3)]),
        m12=np.array([np.mean(radial_velocity * transverse_x**2)]),
        m40=np.array([np.mean(radial_velocity**4)]),
        m22=np.array([np.mean(radial_velocity**2 * transverse_x**2)]),
        m04=np.array([np.mean(transverse_x**4)]),
    )
    prediction = _rotate_axisymmetric_raw_moments(raw, np.array([gamma]))

    observed_radial = gamma * radial_velocity + transverse * transverse_x
    in_plane_transverse = (
        -transverse * radial_velocity + gamma * transverse_x
    )
    offset_azimuth = rng.uniform(0.0, 2.0 * np.pi, size=n_draw)
    observed_transverse = (
        np.cos(offset_azimuth) * in_plane_transverse
        + np.sin(offset_azimuth) * transverse_y
    )
    measured = {
        "m30": np.mean(observed_radial**3),
        "m12": np.mean(observed_radial * observed_transverse**2),
        "m40": np.mean(observed_radial**4),
        "m22": np.mean(observed_radial**2 * observed_transverse**2),
        "m04": np.mean(observed_transverse**4),
    }
    for name, value in measured.items():
        assert value == pytest.approx(getattr(prediction, name)[0], rel=1.5e-2)


def test_geometry_interpolation_never_silently_extrapolates():
    source_r = np.array([0.1, 1.0, 10.0])
    fields = dict(
        source_r=source_r,
        m10=np.zeros(3),
        c20=np.ones(3),
        c02=np.ones(3),
        tolerance=1e-12,
        context="test pair",
    )

    with pytest.raises(ValueError, match="beyond the supplied halo grid"):
        _interpolate_conditional_pair_fields(
            R=np.array([11.0]),
            xi=np.zeros(3),
            **fields,
        )
    with pytest.raises(ValueError, match="boundary is not excluded"):
        _interpolate_conditional_pair_fields(
            R=np.array([0.01]),
            xi=np.zeros(3),
            **fields,
        )

    pair_factor, mu_h, cr, ct = _interpolate_conditional_pair_fields(
        R=np.array([0.0]),
        xi=-np.ones(3),
        **fields,
    )
    np.testing.assert_array_equal(pair_factor, [0.0])
    np.testing.assert_array_equal(mu_h, [0.0])
    np.testing.assert_array_equal(cr, [0.0])
    np.testing.assert_array_equal(ct, [0.0])

    with pytest.warns(
        RuntimeWarning,
        match=r"negative interpolated 1 \+ xi_hh was set to zero",
    ):
        pair_factor, _, _, _ = _interpolate_conditional_pair_fields(
            R=np.array([1.0]),
            xi=np.full(3, -1.0 - 5.0e-13),
            **fields,
        )
    np.testing.assert_array_equal(pair_factor, [0.0])

    with pytest.raises(ValueError, match=r"materially negative 1 \+ xi_hh"):
        _interpolate_conditional_pair_fields(
            R=np.array([1.0]),
            xi=np.array([-1.0, -1.01, -1.0]),
            **fields,
        )


def test_delta_profiles_recover_host_center_for_every_channel():
    model = _make_model(_DeltaProfile())
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.6))
    moments = _constant_moments()

    host = _calculate(model, hod, moments, "host_center")
    exact = _calculate(model, hod, moments, "convolved_second_order")

    for channel in ("cc", "cs", "sc", "ss"):
        left = getattr(host.two_halo, channel)
        right = getattr(exact.two_halo, channel)
        for name in ("D", "J10", "J20", "J02", "m10", "c20", "c02"):
            np.testing.assert_allclose(getattr(right, name), getattr(left, name))


def test_cc_exact_mode_is_identical_to_host_center_for_finite_profiles():
    model = _make_model(_GaussianProfile(0.15))
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.5))
    moments = _constant_moments()

    host = _calculate(model, hod, moments, "host_center")
    exact = _calculate(model, hod, moments, "convolved_second_order")

    for name in ("D", "J10", "J20", "J02", "m10", "c20", "c02"):
        np.testing.assert_array_equal(
            getattr(exact.two_halo.cc, name),
            getattr(host.two_halo.cc, name),
        )


def test_exact_geometry_rejects_higher_order_without_claiming_tensor_rotation():
    model = _make_model(_GaussianProfile(0.15))
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.5))

    with pytest.raises(
        NotImplementedError,
        match="use profile_geometry='convolved_fourth_order'",
    ):
        _calculate(
            model,
            hod,
            _higher_constant_moments(),
            "convolved_second_order",
        )


def test_fourth_order_geometry_requires_complete_higher_moments():
    model = _make_model(_GaussianProfile(0.15))
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.5))

    with pytest.raises(ValueError, match="requires all of c30_h"):
        _calculate(
            model,
            hod,
            _constant_moments(),
            "convolved_fourth_order",
        )


def test_delta_profiles_recover_host_center_through_fourth_order():
    model = _make_model(_DeltaProfile())
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.6))
    moments = _higher_constant_moments()

    host = _calculate(model, hod, moments, "host_center")
    exact = _calculate(model, hod, moments, "convolved_fourth_order")

    fields = (
        "D",
        "J10",
        "J20",
        "J02",
        "J30",
        "J12",
        "J40",
        "J22",
        "J04",
        "m10",
        "c20",
        "c02",
        "c30",
        "c12",
        "c40",
        "c22",
        "c04",
    )
    for channel in ("cc", "cs", "sc", "ss"):
        left = getattr(host.two_halo, channel)
        right = getattr(exact.two_halo, channel)
        for name in fields:
            np.testing.assert_allclose(getattr(right, name), getattr(left, name))


def test_fourth_order_geometry_preserves_all_lower_order_pair_densities():
    model = _make_model(_GaussianProfile(0.15))
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.6))

    second = _calculate(
        model,
        hod,
        _constant_moments(),
        "convolved_second_order",
    )
    fourth = _calculate(
        model,
        hod,
        _higher_constant_moments(),
        "convolved_fourth_order",
    )

    for channel in ("cc", "cs", "sc", "ss"):
        left = getattr(second.two_halo, channel)
        right = getattr(fourth.two_halo, channel)
        for name in ("D", "J10", "J20", "J02", "m10", "c20", "c02"):
            np.testing.assert_allclose(
                getattr(right, name),
                getattr(left, name),
                rtol=3e-13,
                atol=3e-13,
            )


def test_fourth_order_geometry_is_invariant_to_radius_chunk_size():
    model = _make_model(_GaussianProfile(0.15))
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.5))
    moments = _higher_gaussian_varying_moments()

    one_radius = _calculate(
        model,
        hod,
        moments,
        "convolved_fourth_order",
        radius_chunk_size=1,
    )
    all_radii = _calculate(
        model,
        hod,
        moments,
        "convolved_fourth_order",
        radius_chunk_size=model.r.size,
    )

    fields = ("D", "J10", "J20", "J02", "J30", "J12", "J40", "J22", "J04")
    for channel in ("cc", "cs", "sc", "ss"):
        left = getattr(one_radius.two_halo, channel)
        right = getattr(all_radii.two_halo, channel)
        for name in fields:
            np.testing.assert_allclose(
                getattr(left, name),
                getattr(right, name),
                rtol=3e-13,
                atol=3e-13,
            )


def test_exact_geometry_is_invariant_to_radius_chunk_size():
    model = _make_model(_GaussianProfile(0.15))
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.5))
    moments = _varying_moments()

    one_radius = _calculate(
        model,
        hod,
        moments,
        "convolved_second_order",
        radius_chunk_size=1,
    )
    all_radii = _calculate(
        model,
        hod,
        moments,
        "convolved_second_order",
        radius_chunk_size=model.r.size,
    )

    for channel in ("cc", "cs", "sc", "ss"):
        left = getattr(one_radius.two_halo, channel)
        right = getattr(all_radii.two_halo, channel)
        for name in ("D", "J10", "J20", "J02", "m10", "c20", "c02"):
            np.testing.assert_allclose(
                getattr(left, name),
                getattr(right, name),
                rtol=2e-13,
                atol=2e-13,
            )


def test_cross_profile_offset_kernel_is_cached_symmetrically():
    model = _make_model(_GaussianProfile(0.15))
    offsets = model._satellite_offset_kernels(
        normalization_tolerance=5e-3,
        negative_tolerance=1e-7,
    )

    forward = offsets.radial_kernel("ss", 0, 1)
    reverse = offsets.radial_kernel("ss", 1, 0)

    assert forward is reverse
    assert len(offsets._cross_cache) == 1


def test_narrow_profile_approaches_host_center_result():
    model = _make_model(_GaussianProfile(0.02), r=np.geomspace(2.0, 20.0, 6))
    hod = _ArrayHOD(np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    moments = _varying_moments()

    host = _calculate(model, hod, moments, "host_center")
    exact = _calculate(model, hod, moments, "convolved_second_order")

    for channel in ("cs", "sc", "ss"):
        for name in ("m10", "c20", "c02"):
            np.testing.assert_allclose(
                getattr(getattr(exact.two_halo, channel), name),
                getattr(getattr(host.two_halo, channel), name),
                rtol=3e-3,
                atol=3e-3,
            )


def test_exact_and_host_center_converge_far_beyond_halo_radius():
    model = _make_model(_GaussianProfile(0.2), r=np.geomspace(10.0, 40.0, 5))
    hod = _ArrayHOD(np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    moments = _varying_moments()

    host = _calculate(model, hod, moments, "host_center")
    exact = _calculate(model, hod, moments, "convolved_second_order")

    for channel in ("cs", "sc", "ss"):
        np.testing.assert_allclose(
            getattr(exact.two_halo, channel).m10,
            getattr(host.two_halo, channel).m10,
            rtol=1e-2,
        )


def test_isotropic_zero_mean_halo_dispersion_remains_isotropic():
    model = _make_model(_GaussianProfile(0.2))
    hod = _ArrayHOD(np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    moments = _constant_moments(m10=0.0, c20=30.0, c02=30.0)

    exact = _calculate(model, hod, moments, "convolved_second_order")

    for channel in ("cc", "cs", "sc", "ss"):
        result = getattr(exact.two_halo, channel)
        np.testing.assert_allclose(result.c20, result.c02, rtol=2e-5, atol=2e-5)


def test_isotropic_gaussian_remains_isotropic_through_fourth_order():
    model = _make_model(_GaussianProfile(0.2))
    hod = _ArrayHOD(np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]))

    def full(value):
        return lambda radius, mass1, mass2: (
            value + np.zeros_like(radius + mass1 + mass2)
        )

    variance = 30.0
    moments = CallableHaloPairMoments(
        m10=full(0.0),
        c20=full(variance),
        c02=full(variance),
        c30=full(0.0),
        c12=full(0.0),
        c40=full(3.0 * variance**2),
        c22=full(variance**2),
        c04=full(3.0 * variance**2),
    )
    exact = _calculate(model, hod, moments, "convolved_fourth_order")
    residuals = {"cc": 8.0, "cs": 13.0, "sc": 13.0, "ss": 18.0}

    for channel, residual in residuals.items():
        result = getattr(exact.two_halo, channel)
        total_variance = variance + residual
        np.testing.assert_allclose(result.c20, total_variance, rtol=2e-5)
        np.testing.assert_allclose(result.c02, total_variance, rtol=2e-5)
        np.testing.assert_allclose(result.c30, 0.0, atol=2e-11)
        np.testing.assert_allclose(result.c12, 0.0, atol=2e-11)
        np.testing.assert_allclose(
            result.c40,
            3.0 * total_variance**2,
            rtol=4e-5,
        )
        np.testing.assert_allclose(
            result.c22,
            total_variance**2,
            rtol=4e-5,
        )
        np.testing.assert_allclose(
            result.c04,
            3.0 * total_variance**2,
            rtol=4e-5,
        )


def test_convolved_fourth_order_runs_through_nig_streaming_without_fallback():
    model = _make_model(_GaussianProfile(0.15))
    occupied = np.array([0.0, 1.0, 0.0])
    hod = _ArrayHOD(occupied, occupied)

    def full(value):
        return lambda radius, mass1, mass2: (
            value + np.zeros_like(radius + mass1 + mass2)
        )

    variance = 30.0
    fourth = 4.0 * variance**2
    moments = CallableHaloPairMoments(
        m10=full(0.0),
        c20=full(variance),
        c02=full(variance),
        c30=full(0.0),
        c12=full(0.0),
        c40=full(fourth),
        c22=full(fourth / 3.0),
        c04=full(fourth),
    )
    exact = _calculate(model, hod, moments, "convolved_fourth_order")

    for name in ("D", "J30", "J12", "J40", "J22", "J04"):
        np.testing.assert_allclose(
            getattr(exact.two_halo.cs, name),
            getattr(exact.two_halo.sc, name),
            rtol=3e-13,
            atol=3e-13,
        )

    streaming = exact.streaming_model(
        velocity_per_distance=1.0,
        pdf_model="nig",
        decomposition="halo_channels",
        y_max=5.0,
        n_y=128,
    )
    prediction = streaming.correlation(np.array([2.0]), np.array([0.0, 0.6]))
    assert np.all(np.isfinite(prediction.pair_density))
    assert np.all(np.isfinite(prediction.xi))
    assert prediction.fallback_evaluations == 0


def test_signed_transverse_half_factor_matches_direct_angular_monte_carlo():
    rng = np.random.default_rng(90210)
    n_draw = 350_000
    gamma = 0.35
    mu_h = -4.0
    cr = 16.0
    ct = 4.0
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_draw)
    transverse = np.sqrt(1.0 - gamma**2)
    R_hat = np.column_stack(
        [transverse * np.cos(phi), transverse * np.sin(phi), np.full(n_draw, gamma)]
    )
    isotropic = rng.normal(size=(n_draw, 3)) * np.sqrt(ct)
    radial_extra = rng.normal(size=n_draw)[:, None] * np.sqrt(cr - ct) * R_hat
    velocity = mu_h * R_hat + isotropic + radial_extra

    expected_m02 = ct + 0.5 * (1.0 - gamma**2) * (
        cr - ct + mu_h**2
    )
    assert np.mean(velocity[:, 0] ** 2) == pytest.approx(expected_m02, rel=8e-3)


def test_direct_offset_and_velocity_monte_carlo_matches_exact_cs_through_fourth_order():
    rng = np.random.default_rng(12345)
    width = 0.2
    model = _make_model(_GaussianProfile(width), r=np.geomspace(2.0, 3.0, 3))
    occupied = np.array([0.0, 1.0, 0.0])
    hod = _ArrayHOD(occupied, occupied)
    exact = _calculate(
        model,
        hod,
        _higher_gaussian_varying_moments(),
        "convolved_fourth_order",
    )
    prediction = exact.two_halo.cs

    n_draw = 400_000
    r = model.r[0]
    offsets = rng.normal(scale=width, size=(n_draw, 3))
    R_vec = np.array([0.0, 0.0, r])[None, :] - offsets
    R = np.linalg.norm(R_vec, axis=1)
    R_hat = R_vec / R[:, None]
    mu_h = -10.0 - 2.0 * R
    cr = 25.0 + 0.5 * R
    ct = 9.0 + 0.2 * R
    halo_velocity = (
        mu_h[:, None] * R_hat
        + rng.normal(size=(n_draw, 3)) * np.sqrt(ct)[:, None]
        + rng.normal(size=n_draw)[:, None]
        * np.sqrt(cr - ct)[:, None]
        * R_hat
    )
    residual_velocity = rng.normal(
        scale=np.sqrt(4.0 + 9.0), size=(n_draw, 3)
    )
    galaxy_velocity = halo_velocity + residual_velocity
    vr = galaxy_velocity[:, 2]
    vt = galaxy_velocity[:, 0]

    assert prediction.D[0] == pytest.approx(1.0, rel=3e-3)
    assert np.mean(vr) == pytest.approx(prediction.m10[0], abs=0.08)
    assert np.var(vr) == pytest.approx(prediction.c20[0], rel=1.2e-2)
    assert np.mean(vt**2) == pytest.approx(prediction.c02[0], rel=1.2e-2)
    radial_centered = vr - np.mean(vr)
    assert np.mean(radial_centered**3) == pytest.approx(
        prediction.c30[0],
        abs=3.0,
    )
    assert np.mean(radial_centered * vt**2) == pytest.approx(
        prediction.c12[0],
        abs=2.0,
    )
    assert np.mean(radial_centered**4) == pytest.approx(
        prediction.c40[0],
        rel=3.0e-2,
    )
    assert np.mean(radial_centered**2 * vt**2) == pytest.approx(
        prediction.c22[0],
        rel=3.0e-2,
    )
    assert np.mean(vt**4) == pytest.approx(
        prediction.c04[0],
        rel=3.0e-2,
    )


def test_exact_pair_density_matches_profile_convolved_clustering_each_channel():
    model = _make_model(
        _GaussianProfile(0.15),
        xi_function=lambda radius: 0.08 * np.exp(-(radius / 4.0) ** 2),
    )
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.6))
    clustering = model.galaxy_clustering(hod)
    calculations = (
        _calculate(
            model,
            hod,
            _constant_moments(),
            "convolved_second_order",
        ),
        _calculate(
            model,
            hod,
            _higher_constant_moments(),
            "convolved_fourth_order",
        ),
    )

    for exact in calculations:
        comparisons = {
            "cc": (exact.n_c**2, clustering.xi_2h_cc),
            "cs": (exact.n_c * exact.n_s, clustering.xi_2h_cs),
            "sc": (exact.n_s * exact.n_c, clustering.xi_2h_cs),
            "ss": (exact.n_s**2, clustering.xi_2h_ss),
        }
        for channel, (normalization, xi_channel) in comparisons.items():
            np.testing.assert_allclose(
                getattr(exact.two_halo, channel).D,
                normalization * (1.0 + xi_channel),
                rtol=8e-3,
                atol=2e-5,
            )


# --------------------------------------------------------------------- #
# compact-support closure: the normalization gate must be convergent
# --------------------------------------------------------------------- #

def test_compact_support_normalization_converges_with_resolution():
    """The resolved volume integral must improve under refinement.

    Truncating the trapezoid at the last node below the support edge leaves an
    O(h) error whose size depends on where the nodes happen to fall, so
    refining the grid did not reliably reduce it. A uniform sphere is the
    hardest case: its volume integrand jumps from 3/R to zero at y = R.
    """
    from annyun.profile_geometry import close_compact_support

    radius = 0.37

    def resolved(n):
        y = np.geomspace(1.0e-3, 4.0, n)
        u = np.where(y <= radius, 3.0 / (4.0 * np.pi * radius**3), 0.0)
        nodes, kernel = close_compact_support(y, u, radius)
        return float(np.trapezoid(4.0 * np.pi * nodes**2 * kernel, nodes))

    errors = [abs(resolved(n) - 1.0) for n in (128, 256, 512, 1024)]
    assert errors[0] < 1.0e-3, errors
    assert all(b <= a for a, b in zip(errors, errors[1:])), errors
    # Second-order behaviour: edge truncation alone would gain a factor ~1.3.
    assert errors[0] / errors[-1] > 20.0, errors


def test_compact_support_rejects_a_support_beyond_the_grid():
    from annyun.profile_geometry import close_compact_support

    y = np.geomspace(0.01, 1.0, 32)
    with pytest.raises(ValueError, match="beyond the offset grid maximum"):
        close_compact_support(y, np.ones_like(y), 2.0)


def test_nfw_offset_kernels_resolve_at_moderate_resolution():
    """The real configuration that used to fail the normalization gate."""
    from annyun.ft import paired_k_from_r
    from annyun.profile_geometry import _IsotropicSatelliteOffsetKernels
    from annyun.profiles import NFWProfile

    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
    logM = np.linspace(12.5, 14.5, 6)
    y = np.geomspace(1.0e-3, 60.0, 256)
    k = paired_k_from_r(y)
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    _, halo_radius = profile.c_and_R(logM, 0.25, cosmo)

    kernels = _IsotropicSatelliteOffsetKernels(
        y=y,
        k=k,
        u_s_y=profile.u_r(y, logM, 0.25, cosmo),
        u_s_k=profile.u_k(k, logM, 0.25, cosmo),
        halo_radius=halo_radius,
    )
    for mass1 in range(logM.size):
        for mass2 in range(mass1, logM.size):
            assert kernels.radial_kernel("ss", mass1, mass2) is not None


def _nfw_offset_kernels(n_y=512):
    from annyun.ft import paired_k_from_r
    from annyun.profile_geometry import _IsotropicSatelliteOffsetKernels
    from annyun.profiles import NFWProfile

    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
    logM = np.linspace(12.5, 14.0, 4)
    y = np.geomspace(1.0e-3, 60.0, n_y)
    k = paired_k_from_r(y)
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    _, halo_radius = profile.c_and_R(logM, 0.25, cosmo)
    kernels = _IsotropicSatelliteOffsetKernels(
        y=y,
        k=k,
        u_s_y=profile.u_r(y, logM, 0.25, cosmo),
        u_s_k=profile.u_k(k, logM, 0.25, cosmo),
        halo_radius=halo_radius,
    )
    return kernels, y, halo_radius


def test_offset_kernels_are_renormalized_not_only_validated():
    """A kernel resolving to 0.996 must not carry that 0.4% into every moment."""
    from annyun.profile_geometry import close_compact_support

    kernels, y, halo_radius = _nfw_offset_kernels()

    def resolved(values, maximum_y):
        nodes, kernel = close_compact_support(y, values, maximum_y)
        return float(np.trapezoid(4.0 * np.pi * nodes**2 * kernel, nodes))

    for mass in range(halo_radius.size):
        used = kernels.radial_kernel("cs", 0, mass)
        assert resolved(used, halo_radius[mass]) == pytest.approx(1.0, abs=1e-13)

    cross = kernels.radial_kernel("ss", 0, 3)
    assert resolved(cross, halo_radius[0] + halo_radius[3]) == pytest.approx(
        1.0, abs=1e-13
    )
    # The correction actually did something, and is reported.
    assert kernels.maximum_normalization_correction > 0.0


def test_offset_kernel_normalization_correction_is_reported_on_the_result():
    model = _make_model(
        _GaussianProfile(0.15),
        xi_function=lambda radius: 0.05 * np.exp(-(radius / 4.0) ** 2),
    )
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.6))
    result = _calculate(model, hod, _constant_moments(), "convolved_second_order")
    assert "offset_kernel_normalization_correction" in result.assumptions
    assert result.assumptions["offset_kernel_normalization_correction"] >= 0.0

    host = _calculate(model, hod, _constant_moments(), "host_center")
    assert "offset_kernel_normalization_correction" not in host.assumptions


def test_host_centre_with_fourier_profiles_warns_below_a_halo_radius():
    """That combination smears the pair weight but not the halo moments.

    Below a halo radius the difference is not a small correction: exclusion
    makes 1 + xi_hh vanish while the smeared weight does not, so the moments
    are read from inside the exclusion zone.
    """
    model = _make_model(
        _GaussianProfile(0.15),
        r=np.geomspace(0.5, 10.0, 6),
        xi_function=lambda radius: 0.05 * np.exp(-(radius / 4.0) ** 2),
    )
    hod = _ArrayHOD(np.ones(3), np.full(3, 0.6))
    assert model.two_halo_profile == "fourier"
    assert float(model.r[0]) < float(np.max(model.R_h_arr))

    with pytest.warns(UserWarning, match="mixes two conventions|two conventions"):
        result = _calculate(model, hod, _constant_moments(), "host_center")
    assert result.assumptions["mixed_profile_convention"] is True

    # The convolved modes handle the offsets properly and must stay quiet.
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", UserWarning)
        convolved = _calculate(
            model, hod, _constant_moments(), "convolved_second_order"
        )
    assert convolved.assumptions["mixed_profile_convention"] is False
