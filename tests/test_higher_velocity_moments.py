import numpy as np
import pytest

from annyun import (
    CallableHaloPairMoments,
    central_to_raw_moments,
    project_los_moments,
    raw_to_central_moments,
)
from annyun.pair_kernels import (
    _ArrayExcessCorrelation,
    _OneHaloPairChannels,
    _OneHaloPairKernel,
    _TwoHaloPairChannels,
    _TwoHaloPairKernel,
)
from annyun.velocity_moments import (
    GalaxyVelocityDispersions,
    HaloPairMoments,
    moments_from_densities,
    one_halo_velocity_moments,
    two_halo_velocity_moments,
)


def _point_pair_kernels(logM, r, N_c, N_s):
    zero = np.zeros((logM.size, logM.size, r.size))

    def channel(name, first, second):
        return _TwoHaloPairKernel(
            name,
            logM,
            r,
            weight_1=first,
            weight_2=second,
            excess=_ArrayExcessCorrelation(r, zero),
        )

    return _TwoHaloPairChannels(
        cc=channel("cc", N_c, N_c),
        cs=channel("cs", N_c, N_s),
        sc=channel("sc", N_s, N_c),
        ss=channel("ss", N_s, N_s),
    )


def _one_halo_kernels(logM, r, cs_weight, ss_weight):
    return _OneHaloPairChannels(
        cs=_OneHaloPairKernel("cs", logM, r, cs_weight),
        sc=_OneHaloPairKernel("sc", logM, r, cs_weight),
        ss=_OneHaloPairKernel("ss", logM, r, ss_weight),
    )


def _higher_halo_moments(shape, *, m10=-2.0, c20=4.0, c02=2.0):
    return HaloPairMoments(
        m10=np.full(shape, m10),
        c20=np.full(shape, c20),
        c02=np.full(shape, c02),
        c30=np.full(shape, 5.0),
        c12=np.full(shape, -1.5),
        c40=np.full(shape, 80.0),
        c22=np.full(shape, 12.0),
        c04=np.full(shape, 20.0),
    )


def test_central_raw_conversions_round_trip_random_moments():
    rng = np.random.default_rng(271828)
    central = dict(
        m10=rng.normal(size=(4, 3)),
        c20=rng.uniform(0.5, 3.0, size=(4, 3)),
        c02=rng.uniform(0.5, 3.0, size=(4, 3)),
        c30=rng.normal(size=(4, 3)),
        c12=rng.normal(size=(4, 3)),
        c40=rng.uniform(2.0, 20.0, size=(4, 3)),
        c22=rng.uniform(1.0, 10.0, size=(4, 3)),
        c04=rng.uniform(2.0, 20.0, size=(4, 3)),
    )

    raw = central_to_raw_moments(**central)
    recovered = raw_to_central_moments(
        **{name: getattr(raw, name) for name in (
            "m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04"
        )}
    )

    for name, expected in central.items():
        np.testing.assert_allclose(getattr(recovered, name), expected, rtol=1e-13)


def test_hand_computed_fixed_mass_gaussian_residual_transform_all_channels():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0])
    occupied = np.array([0.0, 1.0, 0.0])
    shape = (3, 3, 1)
    halo = _higher_halo_moments(shape)
    dispersions = GalaxyVelocityDispersions(
        sigma_c_sq=np.array([0.0, 3.0, 0.0]),
        sigma_s_sq=np.array([0.0, 7.0, 0.0]),
    )

    result = two_halo_velocity_moments(
        pair_kernels=_point_pair_kernels(logM, r, occupied, occupied),
        halo_moments=halo,
        dispersions=dispersions,
        tolerance=1e-12,
    )

    residuals = {"cc": 6.0, "cs": 10.0, "sc": 10.0, "ss": 14.0}
    for channel, S2 in residuals.items():
        moments = getattr(result, channel)
        assert moments.has_higher_order
        np.testing.assert_allclose(moments.c30, 5.0)
        np.testing.assert_allclose(moments.c12, -1.5)
        np.testing.assert_allclose(moments.c40, 80.0 + 6.0 * S2 * 4.0 + 3.0 * S2**2)
        np.testing.assert_allclose(
            moments.c22,
            12.0 + S2 * (4.0 + 2.0) + S2**2,
        )
        np.testing.assert_allclose(moments.c04, 20.0 + 6.0 * S2 * 2.0 + 3.0 * S2**2)


def test_non_gaussian_halo_convolved_with_gaussian_residual_monte_carlo():
    rng = np.random.default_rng(314159)
    n_draw = 600_000
    mu = -3.0
    radial_centered = 2.0 * (rng.exponential(size=n_draw) - 1.0)
    transverse = rng.normal(scale=1.5, size=n_draw)
    residual_r = rng.normal(scale=np.sqrt(5.0), size=n_draw)
    residual_t = rng.normal(scale=np.sqrt(5.0), size=n_draw)
    radial_galaxy = mu + radial_centered + residual_r
    transverse_galaxy = transverse + residual_t
    radial_delta = radial_galaxy - np.mean(radial_galaxy)

    expected = {
        "c20": 4.0 + 5.0,
        "c02": 2.25 + 5.0,
        "c30": 16.0,
        "c12": 0.0,
        "c40": 144.0 + 6.0 * 5.0 * 4.0 + 3.0 * 5.0**2,
        "c22": 9.0 + 5.0 * (4.0 + 2.25) + 5.0**2,
        "c04": 3.0 * 2.25**2 + 6.0 * 5.0 * 2.25 + 3.0 * 5.0**2,
    }
    measured = {
        "c20": np.mean(radial_delta**2),
        "c02": np.mean(transverse_galaxy**2),
        "c30": np.mean(radial_delta**3),
        "c12": np.mean(radial_delta * transverse_galaxy**2),
        "c40": np.mean(radial_delta**4),
        "c22": np.mean(radial_delta**2 * transverse_galaxy**2),
        "c04": np.mean(transverse_galaxy**4),
    }

    assert measured["c20"] == pytest.approx(expected["c20"], rel=8e-3)
    assert measured["c02"] == pytest.approx(expected["c02"], rel=8e-3)
    assert measured["c30"] == pytest.approx(expected["c30"], rel=3e-2)
    assert measured["c12"] == pytest.approx(0.0, abs=0.15)
    assert measured["c40"] == pytest.approx(expected["c40"], rel=2e-2)
    assert measured["c22"] == pytest.approx(expected["c22"], rel=2e-2)
    assert measured["c04"] == pytest.approx(expected["c04"], rel=1.5e-2)


def test_two_mass_gaussian_mixture_recenters_fourth_raw_moments():
    logM = np.array([0.0, 1.0])
    r = np.array([1.0])
    means = np.array([[-1.0, -3.0], [-3.0, -5.0]])[:, :, None]
    c20 = np.array([[1.0, 2.0], [2.0, 4.0]])[:, :, None]
    c02 = np.array([[2.0, 3.0], [3.0, 5.0]])[:, :, None]
    halo = HaloPairMoments(
        m10=means,
        c20=c20,
        c02=c02,
        c30=np.zeros_like(means),
        c12=np.zeros_like(means),
        c40=3.0 * c20**2,
        c22=c20 * c02,
        c04=3.0 * c02**2,
    )
    result = two_halo_velocity_moments(
        pair_kernels=_point_pair_kernels(logM, r, np.ones(2), np.ones(2)),
        halo_moments=halo,
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.zeros(2), sigma_s_sq=np.zeros(2)
        ),
        tolerance=1e-12,
    ).cc
    conditional_raw = central_to_raw_moments(
        m10=means[..., 0],
        c20=c20[..., 0],
        c02=c02[..., 0],
        c30=np.zeros((2, 2)),
        c12=np.zeros((2, 2)),
        c40=3.0 * c20[..., 0] ** 2,
        c22=c20[..., 0] * c02[..., 0],
        c04=3.0 * c02[..., 0] ** 2,
    )
    expected = raw_to_central_moments(
        **{
            name: np.mean(getattr(conditional_raw, name))
            for name in ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
        }
    )

    for name in ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04"):
        assert getattr(result, name)[0] == pytest.approx(getattr(expected, name))


def test_one_halo_mass_mixture_integrates_variance_squared():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0, 2.0])
    ss_weight = np.array([[4.0, 1.0], [2.0, 3.0], [1.0, 8.0]])
    sigma_s_sq = np.array([1.0, 3.0, 8.0])
    result = one_halo_velocity_moments(
        pair_kernels=_one_halo_kernels(
            logM,
            r,
            np.zeros_like(ss_weight),
            ss_weight,
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.zeros(3),
            sigma_s_sq=sigma_s_sq,
        ),
        tolerance=1e-12,
    ).ss
    S2 = 2.0 * sigma_s_sq
    D = np.trapezoid(ss_weight, logM, axis=0)
    expected_S2 = np.trapezoid(ss_weight * S2[:, None], logM, axis=0) / D
    expected_S2_sq = np.trapezoid(ss_weight * S2[:, None] ** 2, logM, axis=0) / D

    np.testing.assert_allclose(result.c20, expected_S2)
    np.testing.assert_allclose(result.c22, expected_S2_sq)
    np.testing.assert_allclose(result.c40, 3.0 * expected_S2_sq)
    np.testing.assert_allclose(result.c04, 3.0 * expected_S2_sq)
    assert np.any(np.abs(result.c22 - result.c20**2) > 1e-3)


def _empirical_pair_result(radial, transverse):
    mu = np.mean(radial)
    dr = radial - mu
    central = dict(
        m10=mu,
        c20=np.mean(dr**2),
        c02=np.mean(transverse**2),
        c30=np.mean(dr**3),
        c12=np.mean(dr * transverse**2),
        c40=np.mean(dr**4),
        c22=np.mean(dr**2 * transverse**2),
        c04=np.mean(transverse**4),
    )
    raw = central_to_raw_moments(**central)
    return moments_from_densities(
        np.ones(1),
        np.array([raw.m10]),
        np.array([raw.m20]),
        np.array([raw.m02]),
        J30=np.array([raw.m30]),
        J12=np.array([raw.m12]),
        J40=np.array([raw.m40]),
        J22=np.array([raw.m22]),
        J04=np.array([raw.m04]),
        tolerance=1e-10,
    )


def test_los_projection_matches_direct_monte_carlo_and_limiting_cases():
    rng = np.random.default_rng(161803)
    n_draw = 500_000
    centered_r = rng.exponential(size=n_draw) - 1.0
    conditional_variance = 1.0 + 0.5 * centered_r
    transverse = rng.normal(size=n_draw) * np.sqrt(conditional_variance)
    radial = -2.0 + centered_r
    result = _empirical_pair_result(radial, transverse)
    mu_values = np.array([0.0, 0.35, 1.0])

    projected = project_los_moments(result, mu_values, standardized=True)

    assert projected.mean.shape == (3, 1)
    for index, mu_los in enumerate(mu_values):
        los = mu_los * radial + np.sqrt(1.0 - mu_los**2) * transverse
        centered = los - np.mean(los)
        assert projected.mean[index, 0] == pytest.approx(np.mean(los), abs=2e-3)
        assert projected.c2[index, 0] == pytest.approx(np.mean(centered**2), rel=4e-3)
        assert projected.c3[index, 0] == pytest.approx(
            np.mean(centered**3), rel=8e-3, abs=4e-3
        )
        assert projected.c4[index, 0] == pytest.approx(np.mean(centered**4), rel=8e-3)

    assert projected.mean[0, 0] == 0.0
    assert projected.c2[0, 0] == pytest.approx(result.c02[0])
    assert projected.c4[0, 0] == pytest.approx(result.c04[0])
    assert projected.mean[-1, 0] == pytest.approx(result.m10[0])
    assert projected.c2[-1, 0] == pytest.approx(result.c20[0])
    assert projected.c3[-1, 0] == pytest.approx(result.c30[0])
    assert projected.c4[-1, 0] == pytest.approx(result.c40[0])


def test_los_standardization_handles_zero_variance_without_infinity():
    zeros = np.zeros(1)
    result = moments_from_densities(
        np.ones(1),
        zeros,
        zeros,
        zeros,
        J30=zeros,
        J12=zeros,
        J40=zeros,
        J22=zeros,
        J04=zeros,
        tolerance=1e-12,
    )

    projected = result.project_los(np.array([0.0, 1.0]), standardized=True)

    assert np.all(np.isnan(projected.skewness))
    assert np.all(np.isnan(projected.excess_kurtosis))
    assert not np.any(np.isinf(projected.skewness))
    assert not np.any(np.isinf(projected.excess_kurtosis))


def test_second_order_only_and_partial_higher_providers_have_clear_behavior():
    shape = (2, 2, 2)
    second_order = HaloPairMoments(
        m10=np.zeros(shape),
        c20=np.ones(shape),
        c02=np.ones(shape),
    )
    assert not second_order.has_higher_order

    second_order_result = moments_from_densities(
        np.ones(2),
        np.zeros(2),
        np.ones(2),
        np.ones(2),
        tolerance=1e-12,
    )
    assert not second_order_result.has_higher_order
    projected = second_order_result.project_los(np.array([0.0, 0.5, 1.0]))
    assert projected.c3 is None
    assert projected.c4 is None
    assert projected.skewness is None
    assert projected.excess_kurtosis is None
    np.testing.assert_allclose(projected.c2[:, 0], 1.0)

    partial = HaloPairMoments(
        m10=np.zeros(shape),
        c20=np.ones(shape),
        c02=np.ones(shape),
        c30=np.zeros(shape),
    )
    with pytest.raises(ValueError, match="must provide all"):
        _ = partial.has_higher_order

    provider = CallableHaloPairMoments(
        m10=lambda r, m1, m2: np.zeros(shape),
        c20=lambda r, m1, m2: np.ones(shape),
        c02=lambda r, m1, m2: np.ones(shape),
        c30=lambda r, m1, m2: np.zeros(shape),
    )
    with pytest.raises(ValueError, match="must provide all"):
        provider.evaluate(r=np.array([1.0, 2.0]), logM=np.array([0.0, 1.0]))
