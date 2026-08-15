import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from annyun import HaloModel, HOD, NFWProfile, TabulatedHaloPairMoments
from annyun.streaming import GalaxyStreamingModel
from annyun.velocity_moments import (
    GalaxyVelocityMomentsResult,
    OrderedPairVelocityMoments,
    central_to_raw_moments,
    combine_moment_densities,
    moments_from_densities,
)


class _CentralOnlyHOD(HOD):
    def N_c(self, logM):
        return np.ones_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))


def _component(
    r,
    D,
    *,
    variance=4.0,
    gamma1=0.0,
    gamma2=0.0,
    radial_mean=0.0,
    higher=True,
    channel="cc",
    halo_term="2h",
):
    D = np.broadcast_to(np.asarray(D, dtype=float), np.asarray(r).shape).copy()
    zeros = np.zeros_like(D)
    mean = np.full_like(D, radial_mean)
    if variance == 0.0:
        return moments_from_densities(
            D,
            zeros,
            zeros.copy(),
            zeros.copy(),
            tolerance=1e-12,
            r=r,
            pair_channel=channel,
            halo_term=halo_term,
        )
    c20 = np.full_like(D, variance)
    c02 = np.full_like(D, variance)
    kwargs = {}
    if higher:
        c30 = np.full_like(D, gamma1 * variance**1.5)
        c12 = c30 / 3.0
        c40 = np.full_like(D, (gamma2 + 3.0) * variance**2)
        c22 = c40 / 3.0
        c04 = c40.copy()
        raw = central_to_raw_moments(
            m10=mean,
            c20=c20,
            c02=c02,
            c30=c30,
            c12=c12,
            c40=c40,
            c22=c22,
            c04=c04,
        )
        kwargs = {
            name: D * getattr(raw, name.lower().replace("j", "m"))
            for name in ("J30", "J12", "J40", "J22", "J04")
        }
    return moments_from_densities(
        D,
        D * mean,
        D * (c20 + mean**2),
        D * c02,
        **kwargs,
        tolerance=1e-12,
        r=r,
        pair_channel=channel,
        halo_term=halo_term,
    )


def _zero_component(r, channel, *, higher):
    zeros = np.zeros_like(r)
    kwargs = {}
    if higher:
        kwargs = {
            name: zeros.copy()
            for name in ("J30", "J12", "J40", "J22", "J04")
        }
    return moments_from_densities(
        zeros,
        zeros.copy(),
        zeros.copy(),
        zeros.copy(),
        **kwargs,
        tolerance=1e-12,
        r=r,
        pair_channel=channel,
        halo_term="1h",
    )


def _result(
    *,
    xi_function=lambda r: 0.2 * np.exp(-r / 5.0),
    variance=4.0,
    gamma1=0.0,
    gamma2=0.0,
    radial_mean=0.0,
    higher=True,
    r_max=80.0,
):
    r = np.geomspace(1.0e-3, r_max, 320)
    total_D = 1.0 + xi_function(r)
    fractions = dict(cc=0.2, cs=0.3, sc=0.3, ss=0.2)
    two = OrderedPairVelocityMoments(
        **{
            name: _component(
                r,
                fraction * total_D,
                variance=variance,
                gamma1=gamma1,
                gamma2=gamma2,
                radial_mean=radial_mean,
                higher=higher,
                channel=name,
            )
            for name, fraction in fractions.items()
        }
    )
    one = OrderedPairVelocityMoments(
        **{
            name: _zero_component(r, name, higher=higher)
            for name in fractions
        }
    )
    total = combine_moment_densities(
        two.cc,
        two.cs,
        two.sc,
        two.ss,
        tolerance=1e-12,
    )
    return GalaxyVelocityMomentsResult(
        r=r,
        n_c=0.5,
        n_s=0.5,
        n_g=1.0,
        one_halo=one,
        two_halo=two,
        channels=two,
        total=total,
    )


def test_streaming_reuses_raw_real_space_pair_density_for_every_decomposition():
    result = _result()
    radius = np.geomspace(0.01, 30.0, 25)

    for decomposition in ("total", "ordered_channels", "halo_channels"):
        model = GalaxyStreamingModel(
            result,
            velocity_per_distance=1.0,
            pdf_model="gaussian",
            decomposition=decomposition,
            y_max=20.0,
            n_y=32,
        )
        np.testing.assert_allclose(
            model.real_space_pair_density(radius),
            1.0 + 0.2 * np.exp(-radius / 5.0),
            rtol=3e-4,
        )


def test_zero_velocity_delta_mode_recovers_real_space_clustering_and_multipoles():
    result = _result(variance=0.0, higher=False)
    model = result.streaming_model(
        velocity_per_distance=70.0,
        pdf_model="delta",
    )
    s = np.geomspace(0.1, 20.0, 8)
    mu = np.array([-0.8, 0.0, 0.7])

    correlation = model.correlation(s, mu)
    analytic = 0.2 * np.exp(-s / 5.0)
    expected = model.real_space_pair_density(s) - 1.0
    np.testing.assert_allclose(
        correlation.xi,
        np.broadcast_to(expected[:, None], correlation.xi.shape),
        rtol=2e-14,
        atol=2e-14,
    )
    np.testing.assert_allclose(expected, analytic, atol=1e-5)
    multipoles = model.multipoles(s, n_mu=16)
    np.testing.assert_allclose(multipoles[0], expected, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(multipoles[2], 0.0, atol=2e-15)
    np.testing.assert_allclose(multipoles[4], 0.0, atol=3e-15)


def test_uniform_pairs_remain_unclustered_under_gaussian_streaming():
    result = _result(xi_function=lambda r: np.zeros_like(r), higher=False)
    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="gaussian",
        y_max=20.0,
        n_y=192,
    )

    correlation = model.correlation(
        np.array([1.0, 2.0]),
        np.array([-0.6, 0.0, 0.6]),
    )

    np.testing.assert_allclose(correlation.pair_density, 1.0, atol=2e-9)
    np.testing.assert_allclose(correlation.xi, 0.0, atol=2e-9)


def test_gaussian_streaming_matches_analytic_gaussian_convolution():
    amplitude = 0.6
    correlation_scale = 3.0
    velocity_sigma = 1.2
    velocity_per_distance = 2.0
    result = _result(
        xi_function=lambda radius: amplitude
        * np.exp(-0.5 * (radius / correlation_scale) ** 2),
        variance=velocity_sigma**2,
        higher=False,
    )
    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=velocity_per_distance,
        pdf_model="gaussian",
        y_max=25.0,
        n_y=256,
    )
    s = np.array([0.8, 2.0, 4.0])
    mu = np.array([-0.7, 0.0, 0.8])

    prediction = model.correlation(s, mu)

    s_parallel = s[:, None] * mu[None, :]
    s_perpendicular = s[:, None] * np.sqrt(1.0 - mu[None, :] ** 2)
    displacement_sigma = velocity_sigma / velocity_per_distance
    parallel_variance = correlation_scale**2 + displacement_sigma**2
    expected = (
        amplitude
        * correlation_scale
        / np.sqrt(parallel_variance)
        * np.exp(-0.5 * s_perpendicular**2 / correlation_scale**2)
        * np.exp(-0.5 * s_parallel**2 / parallel_variance)
    )
    # The remaining ~1e-4 discrepancy is the bounded log-r interpolation of
    # the deliberately modest 320-point synthetic source grid.
    np.testing.assert_allclose(prediction.xi, expected, rtol=1.2e-4, atol=2e-6)


def test_ordered_and_total_streaming_agree_when_channel_pdfs_are_identical():
    result = _result(higher=False)
    common = dict(
        velocity_per_distance=1.0,
        pdf_model="gaussian",
        y_max=30.0,
        n_y=192,
    )
    ordered = GalaxyStreamingModel(
        result,
        decomposition="ordered_channels",
        **common,
    )
    total = GalaxyStreamingModel(result, decomposition="total", **common)
    s = np.array([1.0, 3.0])
    mu = np.array([-0.7, 0.2, 0.8])

    np.testing.assert_allclose(
        ordered.correlation(s, mu).pair_density,
        total.correlation(s, mu).pair_density,
        rtol=3e-14,
        atol=3e-14,
    )


def test_signed_los_projection_preserves_auto_correlation_mu_symmetry():
    result = _result(higher=False, radial_mean=-1.5)
    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="gaussian",
        y_max=30.0,
        n_y=192,
    )

    correlation = model.correlation(
        np.array([1.0, 3.0]),
        np.array([-0.75, -0.2, 0.2, 0.75]),
    )

    np.testing.assert_allclose(
        correlation.pair_density[:, :2],
        correlation.pair_density[:, :1:-1],
        rtol=2e-13,
        atol=2e-13,
    )


def test_nig_streaming_is_normalized_and_symmetric_for_isotropic_moments():
    result = _result(
        xi_function=lambda r: np.zeros_like(r),
        variance=1.0,
        gamma1=0.0,
        gamma2=1.0,
    )
    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="nig",
        y_max=40.0,
        n_y=256,
    )

    correlation = model.correlation(np.array([2.0]), np.array([-0.6, 0.6]))

    np.testing.assert_allclose(correlation.pair_density, 1.0, atol=3e-8)
    np.testing.assert_allclose(
        correlation.pair_density[:, 0],
        correlation.pair_density[:, 1],
        rtol=2e-13,
    )
    assert correlation.fallback_evaluations == 0


def test_nig_streaming_reports_infeasible_shape_and_explicit_fallback():
    result = _result(variance=4.0, gamma1=1.0, gamma2=1.0)
    strict = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="nig",
        y_max=20.0,
        n_y=16,
    )
    with pytest.raises(ValueError, match="outside the finite NIG domain"):
        strict.correlation(np.array([2.0]), np.array([1.0]))

    fallback = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="nig",
        invalid_pdf="gaussian",
        y_max=20.0,
        n_y=16,
    ).correlation(np.array([2.0]), np.array([1.0]))
    assert fallback.fallback_evaluations > 0
    assert np.all(np.isfinite(fallback.xi))


def test_streaming_never_extrapolates_real_space_inputs():
    result = _result(higher=False, r_max=10.0)
    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="gaussian",
        y_max=20.0,
        n_y=32,
    )

    with pytest.raises(ValueError, match="outside the supplied moment grid"):
        model.correlation(np.array([2.0]), np.array([0.5]))


def test_binned_multipoles_apply_s_squared_estimator_weighting():
    result = _result(variance=0.0, higher=False)
    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="delta",
    )
    edges = np.array([1.0, 2.0, 4.0])

    multipoles = model.multipoles_binned(edges, n_mu=12, n_s=12)

    nodes, weights = np.polynomial.legendre.leggauss(80)
    expected = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        radius = 0.5 * (upper + lower) + 0.5 * (upper - lower) * nodes
        radial_weights = 0.5 * (upper - lower) * weights * radius**2
        xi = 0.2 * np.exp(-radius / 5.0)
        expected.append(np.sum(radial_weights * xi) / np.sum(radial_weights))
    np.testing.assert_allclose(multipoles[0], expected, rtol=4e-4)
    np.testing.assert_allclose(multipoles[2], 0.0, atol=2e-15)


def test_halo_model_velocity_result_runs_end_to_end_through_nig_streaming():
    logM = np.array([12.0, 13.0, 14.0])
    r = np.geomspace(1.0e-3, 30.0, 256)
    xi_hh = np.zeros((logM.size, logM.size, r.size))
    halo_model = HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=np.ones(logM.size),
        r=r,
        xi_hh=xi_hh,
        profile=NFWProfile(),
    )
    shape = xi_hh.shape
    variance = 4.0
    fourth = 4.0 * variance**2
    halo_velocity = TabulatedHaloPairMoments(
        r=r,
        logM=logM,
        m10=np.zeros(shape),
        c20=np.full(shape, variance),
        c02=np.full(shape, variance),
        c30=np.zeros(shape),
        c12=np.zeros(shape),
        c40=np.full(shape, fourth),
        c22=np.full(shape, fourth / 3.0),
        c04=np.full(shape, fourth),
    )
    velocity = halo_model.galaxy_velocity_moments(
        _CentralOnlyHOD(),
        halo_velocity,
        sigma_c_sq=np.zeros(logM.size),
        sigma_s_sq=np.zeros(logM.size),
    )
    streaming = velocity.streaming_model(
        velocity_per_distance=1.0,
        pdf_model="nig",
        y_max=15.0,
        n_y=192,
    )

    prediction = streaming.correlation(
        np.array([1.0, 2.0]),
        np.array([-0.5, 0.5]),
    )

    # The finite y interval misses a negligible NIG tail and the fixed-order
    # quadrature leaves a few-ppm normalization residual.
    np.testing.assert_allclose(prediction.pair_density, velocity.n_g**2, atol=1e-5)
    np.testing.assert_allclose(prediction.xi, 0.0, atol=3e-6)
    assert prediction.fallback_evaluations == 0


def test_streaming_is_invariant_under_a_consistent_velocity_unit_change():
    base = _result(
        variance=1.0,
        gamma1=-0.3,
        gamma2=1.0,
        radial_mean=-0.4,
    )
    scaled = _result(
        variance=9.0,
        gamma1=-0.3,
        gamma2=1.0,
        radial_mean=-1.2,
    )
    common = dict(pdf_model="nig", y_max=35.0, n_y=224)
    base_model = GalaxyStreamingModel(
        base,
        velocity_per_distance=1.0,
        **common,
    )
    scaled_model = GalaxyStreamingModel(
        scaled,
        velocity_per_distance=3.0,
        **common,
    )
    s = np.array([1.0, 2.5, 6.0])
    mu = np.array([-0.7, 0.1, 0.8])

    np.testing.assert_allclose(
        scaled_model.correlation(s, mu).pair_density,
        base_model.correlation(s, mu).pair_density,
        rtol=3e-14,
        atol=3e-14,
    )


def test_nig_streaming_quadrature_converges_with_order():
    result = _result(
        variance=1.0,
        gamma1=-0.25,
        gamma2=1.0,
        radial_mean=-0.5,
    )
    common = dict(
        velocity_per_distance=1.0,
        pdf_model="nig",
        y_max=35.0,
    )
    lower = GalaxyStreamingModel(result, n_y=192, **common)
    higher = GalaxyStreamingModel(result, n_y=256, **common)
    s = np.array([1.0, 3.0, 8.0])
    mu = np.array([-0.8, 0.0, 0.6])

    np.testing.assert_allclose(
        lower.correlation(s, mu).pair_density,
        higher.correlation(s, mu).pair_density,
        rtol=2e-5,
        atol=2e-6,
    )


def test_multipoles_mirror_the_mu_hemisphere_exactly():
    """xi_s is even in mu, so half the PDF evaluations are redundant.

    Under (mu -> -mu, y -> -y) the velocity and the LOS mean both flip and the
    integral is invariant, so mirroring must reproduce the full evaluation --
    including for skewed moments with non-zero mean infall, where the symmetry
    is least obvious.
    """
    from numpy.polynomial import legendre

    result = _result(gamma1=0.6, gamma2=1.4, radial_mean=-3.0)
    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="nig",
        decomposition="ordered_channels",
        y_max=30.0,
        n_y=64,
    )
    s = np.geomspace(2.0, 25.0, 6)
    n_mu = 24
    mirrored = model.multipoles(s, ell_max=4, n_mu=n_mu)

    nodes, weights = legendre.leggauss(n_mu)
    xi_full = model.correlation(s, nodes).xi
    for ell in (0, 2, 4):
        reference = (2 * ell + 1) * 0.5 * np.sum(
            weights[None, :] * xi_full * legendre.Legendre.basis(ell)(nodes)[None, :],
            axis=1,
        )
        np.testing.assert_allclose(mirrored[ell], reference, rtol=1e-12, atol=1e-14)


def test_multipoles_mirror_handles_an_odd_mu_order():
    """An odd Gauss-Legendre order puts a node exactly at mu = 0."""
    from numpy.polynomial import legendre

    result = _result()
    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="gaussian",
        decomposition="total",
        y_max=20.0,
        n_y=32,
    )
    s = np.geomspace(2.0, 10.0, 4)
    nodes, weights = legendre.leggauss(15)
    assert np.any(nodes == 0.0)
    mirrored = model.multipoles(s, ell_max=2, n_mu=15)
    xi_full = model.correlation(s, nodes).xi
    for ell in (0, 2):
        reference = (2 * ell + 1) * 0.5 * np.sum(
            weights[None, :] * xi_full * legendre.Legendre.basis(ell)(nodes)[None, :],
            axis=1,
        )
        np.testing.assert_allclose(mirrored[ell], reference, rtol=1e-12, atol=1e-14)


def test_truncation_sensitivity_detects_a_too_narrow_y_range():
    """The 1 in 1 + xi only cancels once the y range captures the PDF."""
    result = _result(gamma1=0.6, gamma2=1.4, radial_mean=-3.0, r_max=600.0)
    s = np.geomspace(2.0, 25.0, 5)
    mu = np.array([0.1, 0.5, 0.9])

    def sensitivity(y_max):
        model = GalaxyStreamingModel(
            result,
            velocity_per_distance=1.0,
            pdf_model="nig",
            decomposition="total",
            y_max=y_max,
            n_y=128,
        )
        return model.truncation_sensitivity(s, mu)

    narrow = sensitivity(10.0)
    wide = sensitivity(40.0)
    assert narrow.convergence_claim is False
    assert narrow.wider_y_max == 20.0
    assert narrow.delta_xi.shape == (s.size, mu.size)
    # A badly truncated range is an order-one error; a sufficient one is not.
    assert narrow.maximum_absolute_delta > 0.1
    assert wide.maximum_absolute_delta < 1.0e-3

    model = GalaxyStreamingModel(
        result,
        velocity_per_distance=1.0,
        pdf_model="gaussian",
        decomposition="total",
        y_max=40.0,
        n_y=64,
    )
    with pytest.raises(ValueError, match="factor must be finite"):
        model.truncation_sensitivity(s, mu, factor=1.0)
