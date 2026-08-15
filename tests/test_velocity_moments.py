import numpy as np
import pytest

from annyun.velocity_moments import (
    CallableGalaxyVelocityDispersions,
    CallableHaloPairMoments,
    GaussianVelocityBias,
    OrderedPairVelocityMoments,
    TabulatedGalaxyVelocityDispersions,
    TabulatedHaloPairMoments,
    _validate_pair_factor_input,
    combine_moment_densities,
    moments_from_densities,
)


@pytest.fixture
def moment_grids():
    return np.array([12.0, 13.0, 14.0]), np.array([1.0, 2.0, 4.0, 8.0])


def test_tabulated_halo_moments_preserve_canonical_layout(moment_grids):
    logM, r = moment_grids
    shape = (logM.size, logM.size, r.size)
    m10 = np.arange(np.prod(shape), dtype=float).reshape(shape)
    provider = TabulatedHaloPairMoments(
        r=r,
        logM=logM,
        m10=m10,
        c20=np.full(shape, 20.0),
        c02=np.full(shape, 2.0),
    )

    out = provider.evaluate(r=r, logM=logM)

    np.testing.assert_array_equal(out.m10, m10)
    assert out.m10.shape == (3, 3, 4)


def test_equal_radius_and_mass_dimensions_do_not_enable_axis_guessing():
    # Every axis has the same length, so shape checks alone cannot reveal a
    # transposition. Distinct axis coefficients prove the documented
    # (M1, M2, r) ordering is preserved exactly and never inferred.
    logM = np.array([12.0, 13.0, 14.0])
    r = np.array([1.0, 2.0, 4.0])
    m1 = np.arange(3)[:, None, None]
    m2 = np.arange(3)[None, :, None]
    ir = np.arange(3)[None, None, :]
    m10 = 100.0 * m1 + 10.0 * m2 + ir
    provider = TabulatedHaloPairMoments(
        r=r,
        logM=logM,
        m10=m10,
        c20=np.ones((3, 3, 3)),
        c02=np.ones((3, 3, 3)),
    )

    out = provider.evaluate(r=r, logM=logM)

    np.testing.assert_array_equal(out.m10, m10)
    assert out.m10[2, 1, 0] == 210.0


def test_tabulated_halo_moments_reject_incompatible_grid(moment_grids):
    logM, r = moment_grids
    shape = (logM.size, logM.size, r.size)
    provider = TabulatedHaloPairMoments(
        r=r,
        logM=logM,
        m10=np.zeros(shape),
        c20=np.ones(shape),
        c02=np.ones(shape),
    )

    with pytest.raises(ValueError, match="interpolation and extrapolation are disabled"):
        provider.evaluate(r=r * 1.01, logM=logM)


def test_callable_halo_moments_receive_broadcast_axes(moment_grids):
    logM, r = moment_grids
    provider = CallableHaloPairMoments(
        m10=lambda rr, m1, m2: -rr + 2.0 * m1 + 3.0 * m2
        + np.zeros((logM.size, logM.size, r.size)),
        c20=lambda rr, m1, m2: rr**2 + 0.0 * m1 + 0.0 * m2
        + np.zeros((logM.size, logM.size, r.size)),
        c02=lambda rr, m1, m2: np.ones(
            (logM.size, logM.size, r.size)
        ),
    )

    out = provider.evaluate(r=r, logM=logM)

    assert out.m10.shape == (3, 3, 4)
    assert out.m10[1, 2, 3] == pytest.approx(-r[3] + 2 * logM[1] + 3 * logM[2])
    np.testing.assert_allclose(out.c20[0, 0], r**2)


def test_callable_halo_moments_reject_implicit_broadcast_result(moment_grids):
    logM, r = moment_grids
    provider = CallableHaloPairMoments(
        m10=lambda rr, m1, m2: rr,
        c20=lambda rr, m1, m2: rr,
        c02=lambda rr, m1, m2: rr,
    )

    with pytest.raises(ValueError, match=r"expected \(3, 3, 4\)"):
        provider.evaluate(r=r, logM=logM)


def test_velocity_dispersion_adapters(moment_grids):
    logM, _ = moment_grids
    tabulated = TabulatedGalaxyVelocityDispersions(
        logM=logM,
        sigma_c_sq=np.array([0.0, 1.0, 2.0]),
        sigma_s_sq=np.array([3.0, 4.0, 5.0]),
    )
    callable_provider = CallableGalaxyVelocityDispersions(
        sigma_c_sq=lambda lm: lm - 12.0,
        sigma_s_sq=lambda lm: 2.0 * lm,
    )

    tabulated_out = tabulated.evaluate(logM=logM)
    callable_out = callable_provider.evaluate(logM=logM)

    np.testing.assert_array_equal(tabulated_out.sigma_c_sq, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(callable_out.sigma_s_sq, 2.0 * logM)


def test_gaussian_velocity_bias_uses_user_supplied_virial_dispersion(moment_grids):
    logM, _ = moment_grids
    sigma_vir = np.array([100.0, 200.0, 300.0])
    bias = GaussianVelocityBias(
        sigma_vir=sigma_vir,
        alpha_c=0.2,
        alpha_s=1.1,
    )

    out = bias.evaluate(logM=logM)

    np.testing.assert_allclose(out.sigma_c_sq, (0.2 * sigma_vir) ** 2)
    np.testing.assert_allclose(out.sigma_s_sq, (1.1 * sigma_vir) ** 2)


def test_gaussian_velocity_bias_callable_and_validation(moment_grids):
    logM, _ = moment_grids
    bias = GaussianVelocityBias(
        sigma_vir=lambda mass: 10.0 * (mass - 11.0),
        alpha_c=0.0,
        alpha_s=1.0,
    )

    out = bias.evaluate(logM=logM)

    np.testing.assert_array_equal(out.sigma_c_sq, np.zeros(logM.size))
    np.testing.assert_allclose(out.sigma_s_sq, (10.0 * (logM - 11.0)) ** 2)
    with pytest.raises(ValueError, match="alpha_c"):
        GaussianVelocityBias(sigma_vir=np.ones(logM.size), alpha_c=-0.1)


def test_raw_densities_are_normalized_only_after_mixing():
    # Equal pair densities with means -2 and +2 have zero total mean and a
    # between-component radial variance of 4.
    left = moments_from_densities(
        D=np.array([1.0]),
        J10=np.array([-2.0]),
        J20=np.array([5.0]),
        J02=np.array([3.0]),
        tolerance=1e-12,
    )
    right = moments_from_densities(
        D=np.array([1.0]),
        J10=np.array([2.0]),
        J20=np.array([5.0]),
        J02=np.array([3.0]),
        tolerance=1e-12,
    )

    mixed = combine_moment_densities(left, right, tolerance=1e-12)

    assert mixed.D[0] == 2.0
    assert mixed.J20[0] == 10.0
    assert mixed.m10[0] == 0.0
    assert mixed.c20[0] == 5.0
    assert mixed.c02[0] == 3.0


def test_one_two_halo_combination_contains_between_channel_variance():
    one_halo = moments_from_densities(
        D=np.array([1.0]),
        J10=np.array([0.0]),
        J20=np.array([4.0]),
        J02=np.array([2.0]),
        tolerance=1e-12,
        r=np.array([1.0]),
        pair_channel="cs",
        halo_term="1h",
    )
    two_halo = moments_from_densities(
        D=np.array([3.0]),
        J10=np.array([-30.0]),
        J20=np.array([327.0]),
        J02=np.array([15.0]),
        tolerance=1e-12,
        r=np.array([1.0]),
        pair_channel="cs",
        halo_term="2h",
    )

    mixed = combine_moment_densities(one_halo, two_halo, tolerance=1e-12)

    within_channel_variance = (1.0 * 4.0 + 3.0 * 9.0) / 4.0
    between_channel_variance = 0.25 * (0.0 + 7.5) ** 2 + 0.75 * (-10.0 + 7.5) ** 2
    assert mixed.D[0] == 4.0
    assert mixed.m10[0] == pytest.approx(-7.5)
    assert mixed.c20[0] == pytest.approx(
        within_channel_variance + between_channel_variance
    )
    assert mixed.c20[0] == pytest.approx(26.5)
    assert mixed.c02[0] == pytest.approx((1.0 * 2.0 + 3.0 * 5.0) / 4.0)


def test_combination_utilities_validate_grids_and_repeated_channels():
    component = moments_from_densities(
        D=np.ones(1),
        J10=np.zeros(1),
        J20=np.ones(1),
        J02=np.ones(1),
        tolerance=1e-12,
        r=np.array([1.0]),
        pair_channel="cs",
        halo_term="2h",
    )
    other_grid = moments_from_densities(
        D=np.ones(1),
        J10=np.zeros(1),
        J20=np.ones(1),
        J02=np.ones(1),
        tolerance=1e-12,
        r=np.array([2.0]),
        pair_channel="sc",
        halo_term="2h",
    )
    ordered = OrderedPairVelocityMoments(
        cc=component,
        cs=component,
        sc=other_grid,
        ss=other_grid,
    )

    with pytest.raises(ValueError, match="incompatible r grids"):
        combine_moment_densities(component, other_grid, tolerance=1e-12)
    with pytest.raises(ValueError, match="must not be repeated"):
        ordered.combine("cs", "cs", tolerance=1e-12)
    with pytest.raises(ValueError, match="pair channel"):
        ordered.channel("invalid")


def test_zero_pair_density_returns_nan_and_mask():
    result = moments_from_densities(
        D=np.zeros(2),
        J10=np.zeros(2),
        J20=np.zeros(2),
        J02=np.zeros(2),
        tolerance=1e-12,
    )

    np.testing.assert_array_equal(result.valid, [False, False])
    assert np.all(np.isnan(result.m10))
    assert np.all(np.isnan(result.c20))
    assert np.all(np.isnan(result.c02))


def test_materially_negative_variance_is_not_clipped():
    with pytest.raises(ValueError, match="materially negative"):
        moments_from_densities(
            D=np.ones(1),
            J10=np.zeros(1),
            J20=np.array([-1.0]),
            J02=np.ones(1),
            tolerance=1e-12,
        )


def test_tolerated_negative_variance_is_preserved_and_density_fix_is_reported():
    variance = moments_from_densities(
        D=np.ones(1),
        J10=np.zeros(1),
        J20=np.array([-5.0e-13]),
        J02=np.ones(1),
        tolerance=1e-12,
    )
    assert variance.c20[0] == -5.0e-13

    with pytest.warns(RuntimeWarning, match="negative pair density was set to zero"):
        density = moments_from_densities(
            D=np.array([-5.0e-13, 1.0]),
            J10=np.zeros(2),
            J20=np.zeros(2),
            J02=np.zeros(2),
            tolerance=1e-12,
        )
    np.testing.assert_array_equal(density.D, [0.0, 1.0])
    np.testing.assert_array_equal(density.valid, [False, True])
    assert np.isnan(density.m10[0])


def test_entire_conditional_pair_factor_table_is_validated_without_clipping():
    valid = np.array([[[-1.0, -1.0 - 5.0e-13], [0.0, 2.0]]])
    returned = _validate_pair_factor_input("xi_hh", valid, 1e-12)
    assert returned is valid

    invalid = valid.copy()
    invalid[0, 0, 1] = -1.01
    with pytest.raises(ValueError, match=r"materially negative 1 \+ xi_hh"):
        _validate_pair_factor_input("xi_hh", invalid, 1e-12)
