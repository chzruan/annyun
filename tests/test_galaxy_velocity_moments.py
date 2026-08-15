import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from annyun import (
    CallableGalaxyVelocityDispersions,
    CallableHaloPairMoments,
    HaloModel,
    NFWProfile,
    TabulatedGalaxyVelocityDispersions,
    TabulatedHaloPairMoments,
    ZhengHOD,
)
from annyun.hod import HOD
from annyun.velocity_moments import (
    GalaxyVelocityDispersions,
    HaloPairMoments,
    one_halo_velocity_moments,
    two_halo_velocity_moments,
)
from annyun.pair_kernels import (
    _ArrayExcessCorrelation,
    _OneHaloPairChannels,
    _OneHaloPairKernel,
    _TwoHaloPairChannels,
    _TwoHaloPairKernel,
)


def _trapz_node_weights(x):
    x = np.asarray(x, dtype=float)
    weights = np.empty_like(x)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


def _point_pair_kernels(logM, r, dn, N_c, N_s, correlations):
    common = dict(logM=logM, r=r, pair_density_tolerance=1e-12)

    def channel(name, N_1, N_2):
        return _TwoHaloPairKernel(
            name,
            weight_1=dn * N_1,
            weight_2=dn * N_2,
            excess=_ArrayExcessCorrelation(r, correlations[name]),
            **common,
        )

    return _TwoHaloPairChannels(
        cc=channel("cc", N_c, N_c),
        cs=channel("cs", N_c, N_s),
        sc=channel("sc", N_s, N_c),
        ss=channel("ss", N_s, N_s),
    )


def _one_halo_pair_kernels(logM, r, dn, NcNs, NsNs, u, lam):
    cs_weight = (dn * NcNs)[:, None] * u
    ss_weight = (dn * NsNs)[:, None] * lam
    return _OneHaloPairChannels(
        cs=_OneHaloPairKernel("cs", logM, r, cs_weight),
        sc=_OneHaloPairKernel("sc", logM, r, cs_weight),
        ss=_OneHaloPairKernel("ss", logM, r, ss_weight),
    )


def test_one_halo_uses_factorial_moments_profiles_and_pair_variances():
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 1.0])
    NcNs = np.array([0.0, 3.0, 0.0])
    NsNs = np.array([0.0, 5.0, 0.0])
    u = np.array([[1.0, 2.0], [4.0, 8.0], [16.0, 32.0]])
    lam = np.array([[2.0, 1.0], [6.0, 3.0], [18.0, 9.0]])
    dispersions = GalaxyVelocityDispersions(
        sigma_c_sq=np.array([1.0, 4.0, 9.0]),
        sigma_s_sq=np.array([2.0, 5.0, 10.0]),
    )

    out = one_halo_velocity_moments(
        pair_kernels=_one_halo_pair_kernels(
            logM, np.array([1.0, 2.0]), dn, NcNs, NsNs, u, lam
        ),
        dispersions=dispersions,
        tolerance=1e-12,
    )

    expected_D_cs = np.trapezoid((dn * NcNs)[:, None] * u, logM, axis=0)
    expected_D_ss = np.trapezoid((dn * NsNs)[:, None] * lam, logM, axis=0)
    np.testing.assert_allclose(out.cs.D, expected_D_cs)
    np.testing.assert_allclose(out.sc.D, expected_D_cs)
    np.testing.assert_allclose(out.ss.D, expected_D_ss)
    np.testing.assert_allclose(out.cs.c20, 4.0 + 5.0)
    np.testing.assert_allclose(out.cs.c02, 4.0 + 5.0)
    np.testing.assert_allclose(out.ss.c20, 2.0 * 5.0)
    np.testing.assert_allclose(out.ss.c02, 2.0 * 5.0)
    np.testing.assert_array_equal(out.cc.valid, [False, False])


def test_one_halo_zero_cs_kernel_returns_zero_raw_density_and_nan_moments():
    out = one_halo_velocity_moments(
        pair_kernels=_one_halo_pair_kernels(
            np.array([0.0, 1.0, 2.0]),
            np.array([1.0, 2.0]),
            np.ones(3),
            np.zeros(3),
            np.ones(3),
            np.ones((3, 2)),
            np.ones((3, 2)),
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.ones(3), sigma_s_sq=np.ones(3)
        ),
        tolerance=1e-12,
    )

    np.testing.assert_array_equal(out.cs.D, np.zeros(2))
    np.testing.assert_array_equal(out.sc.D, np.zeros(2))
    np.testing.assert_array_equal(out.cs.valid, [False, False])


def test_pure_one_halo_cs_analytic_model():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0, 2.0])
    dn = np.array([1.0, 2.0, 1.0])
    NcNs = np.array([0.0, 3.0, 0.0])
    u = np.array([[1.0, 1.0], [2.0, 5.0], [3.0, 4.0]])
    out = one_halo_velocity_moments(
        pair_kernels=_one_halo_pair_kernels(
            logM,
            r,
            dn,
            NcNs,
            np.zeros(3),
            u,
            np.ones_like(u),
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.array([1.0, 4.0, 9.0]),
            sigma_s_sq=np.array([2.0, 9.0, 16.0]),
        ),
        tolerance=1e-12,
    )

    expected_D = np.trapezoid((dn * NcNs)[:, None] * u, logM, axis=0)
    expected_variance = 4.0 + 9.0
    np.testing.assert_allclose(out.cs.D, expected_D)
    np.testing.assert_allclose(out.sc.D, expected_D)
    np.testing.assert_allclose(out.cs.J10, 0.0)
    np.testing.assert_allclose(out.cs.J20, expected_D * expected_variance)
    np.testing.assert_allclose(out.cs.J02, expected_D * expected_variance)
    np.testing.assert_allclose(out.cs.m10, 0.0)
    np.testing.assert_allclose(out.cs.c20, expected_variance)
    np.testing.assert_allclose(out.cs.c02, expected_variance)
    np.testing.assert_array_equal(out.ss.D, np.zeros(r.size))


def test_pure_one_halo_ss_analytic_model():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0, 2.0])
    dn = np.array([1.0, 2.0, 1.0])
    NsNs = np.array([0.0, 5.0, 0.0])
    lam = np.array([[1.0, 1.0], [3.0, 6.0], [2.0, 4.0]])
    out = one_halo_velocity_moments(
        pair_kernels=_one_halo_pair_kernels(
            logM,
            r,
            dn,
            np.zeros(3),
            NsNs,
            np.ones_like(lam),
            lam,
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.array([1.0, 4.0, 9.0]),
            sigma_s_sq=np.array([2.0, 9.0, 16.0]),
        ),
        tolerance=1e-12,
    )

    expected_D = np.trapezoid((dn * NsNs)[:, None] * lam, logM, axis=0)
    expected_variance = 2.0 * 9.0
    np.testing.assert_allclose(out.ss.D, expected_D)
    np.testing.assert_allclose(out.ss.J10, 0.0)
    np.testing.assert_allclose(out.ss.J20, expected_D * expected_variance)
    np.testing.assert_allclose(out.ss.J02, expected_D * expected_variance)
    np.testing.assert_allclose(out.ss.m10, 0.0)
    np.testing.assert_allclose(out.ss.c20, expected_variance)
    np.testing.assert_allclose(out.ss.c02, expected_variance)
    np.testing.assert_array_equal(out.cs.D, np.zeros(r.size))
    np.testing.assert_array_equal(out.sc.D, np.zeros(r.size))


def test_one_halo_mass_dependent_satellite_variance_uses_profile_mass_weights():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0, 2.0])
    dn = np.array([1.0, 0.7, 0.3])
    NsNs = np.array([0.4, 1.0, 2.0])
    lam = np.array([[8.0, 1.0], [2.0, 3.0], [0.5, 9.0]])
    sigma_s_sq = np.array([1.0, 4.0, 16.0])
    out = one_halo_velocity_moments(
        pair_kernels=_one_halo_pair_kernels(
            logM,
            r,
            dn,
            np.zeros(3),
            NsNs,
            np.ones_like(lam),
            lam,
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.zeros(3),
            sigma_s_sq=sigma_s_sq,
        ),
        tolerance=1e-12,
    )

    weight = (dn * NsNs)[:, None] * lam
    expected_D = np.trapezoid(weight, logM, axis=0)
    expected_J20 = np.trapezoid(
        weight * (2.0 * sigma_s_sq)[:, None],
        logM,
        axis=0,
    )
    np.testing.assert_allclose(out.ss.D, expected_D)
    np.testing.assert_allclose(out.ss.J20, expected_J20)
    np.testing.assert_allclose(out.ss.c20, expected_J20 / expected_D)
    np.testing.assert_allclose(out.ss.c02, expected_J20 / expected_D)
    assert out.ss.c20[0] != pytest.approx(out.ss.c20[1])


def test_two_halo_converts_to_raw_moments_before_mass_mixing():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0, 2.0])
    shape = (3, 3, 2)
    dn = np.ones(3)
    N_c = np.array([0.0, 1.0, 0.0])
    N_s = np.array([1.0, 0.0, 1.0])
    m10 = np.zeros(shape)
    m10[:, :, 0] = np.array(
        [[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0], [-7.0, -8.0, -9.0]]
    )
    m10[:, :, 1] = 2.0 * m10[:, :, 0]
    halo = HaloPairMoments(
        m10=m10,
        c20=np.full(shape, 11.0),
        c02=np.full(shape, 7.0),
    )
    dispersions = GalaxyVelocityDispersions(
        sigma_c_sq=np.array([1.0, 4.0, 9.0]),
        sigma_s_sq=np.array([16.0, 25.0, 36.0]),
    )
    zero_xi = np.zeros(shape)
    pair_kernels = _point_pair_kernels(
        logM,
        r,
        dn,
        N_c,
        N_s,
        {"cc": zero_xi, "cs": zero_xi, "sc": zero_xi, "ss": zero_xi},
    )

    out = two_halo_velocity_moments(
        pair_kernels=pair_kernels,
        halo_moments=halo,
        dispersions=dispersions,
        tolerance=1e-12,
    )

    # cc selects only M1=M2=1.  cs selects M1=1 and an equal mixture of
    # satellite masses 0 and 2; the different conditional means contribute
    # an explicit between-mass variance.
    np.testing.assert_allclose(out.cc.m10, [-5.0, -10.0])
    np.testing.assert_allclose(out.cc.c20, 11.0 + 4.0 + 4.0)
    np.testing.assert_allclose(out.cc.c02, 7.0 + 4.0 + 4.0)
    np.testing.assert_allclose(out.cs.m10, [-5.0, -10.0])
    expected_between = np.array([1.0, 4.0])
    expected_residual = 4.0 + 0.5 * (16.0 + 36.0)
    np.testing.assert_allclose(
        out.cs.c20, 11.0 + expected_residual + expected_between
    )
    np.testing.assert_allclose(out.cs.c02, 7.0 + expected_residual)


def test_two_halo_single_occupied_mass_reproduces_fixed_mass_equations():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0])
    shape = (3, 3, 1)
    occupied = np.array([0.0, 1.0, 0.0])
    pair_kernels = _point_pair_kernels(
        logM,
        r,
        np.ones(3),
        occupied,
        occupied,
        {name: np.zeros(shape) for name in ("cc", "cs", "sc", "ss")},
    )
    halo = HaloPairMoments(
        m10=np.full(shape, -4.0),
        c20=np.full(shape, 5.0),
        c02=np.full(shape, 7.0),
    )
    dispersions = GalaxyVelocityDispersions(
        sigma_c_sq=np.array([0.0, 4.0, 0.0]),
        sigma_s_sq=np.array([0.0, 25.0, 0.0]),
    )

    out = two_halo_velocity_moments(
        pair_kernels=pair_kernels,
        halo_moments=halo,
        dispersions=dispersions,
        tolerance=1e-12,
    )

    expected_residual = {"cc": 8.0, "cs": 29.0, "sc": 29.0, "ss": 50.0}
    for channel, sigma_pair_sq in expected_residual.items():
        result = getattr(out, channel)
        np.testing.assert_allclose(result.D, 1.0)
        np.testing.assert_allclose(result.J10, -4.0)
        np.testing.assert_allclose(result.J20, 5.0 + sigma_pair_sq + 16.0)
        np.testing.assert_allclose(result.J02, 7.0 + sigma_pair_sq)
        np.testing.assert_allclose(result.m10, -4.0)
        np.testing.assert_allclose(result.m20, 5.0 + sigma_pair_sq + 16.0)
        np.testing.assert_allclose(result.m02, 7.0 + sigma_pair_sq)
        np.testing.assert_allclose(result.c20, 5.0 + sigma_pair_sq)
        np.testing.assert_allclose(result.c02, 7.0 + sigma_pair_sq)
        np.testing.assert_array_equal(result.r, r)
        assert result.pair_density is result.D
        assert result.j10 is result.J10
        assert result.j20 is result.J20
        assert result.j02 is result.J02
        assert result.pair_channel == channel
        assert result.halo_term == "2h"
        assert result.assumptions["profile_geometry"] == "host_center"


def test_two_halo_all_four_residual_variance_expressions_are_axis_ordered():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0])
    shape = (3, 3, 1)
    # Select only the ordered mass pair (M1=0, M2=2). This makes cs and sc
    # numerically distinct and catches a swapped residual-variance axis.
    pair_factor = np.zeros(shape)
    pair_factor[0, 2, 0] = 1.0
    excess = pair_factor - 1.0
    pair_kernels = _point_pair_kernels(
        logM,
        r,
        np.ones(3),
        np.ones(3),
        np.ones(3),
        {name: excess for name in ("cc", "cs", "sc", "ss")},
    )
    halo = HaloPairMoments(
        m10=np.full(shape, -2.0),
        c20=np.full(shape, 5.0),
        c02=np.full(shape, 7.0),
    )
    dispersions = GalaxyVelocityDispersions(
        sigma_c_sq=np.array([1.0, 2.0, 4.0]),
        sigma_s_sq=np.array([9.0, 12.0, 16.0]),
    )

    out = two_halo_velocity_moments(
        pair_kernels=pair_kernels,
        halo_moments=halo,
        dispersions=dispersions,
        tolerance=1e-12,
    )

    expected = {"cc": 1.0 + 4.0, "cs": 1.0 + 16.0,
                "sc": 9.0 + 4.0, "ss": 9.0 + 16.0}
    for channel, sigma_pair_sq in expected.items():
        result = getattr(out, channel)
        np.testing.assert_allclose(result.c20, 5.0 + sigma_pair_sq)
        np.testing.assert_allclose(result.c02, 7.0 + sigma_pair_sq)


def test_two_halo_constant_satellite_variance_shifts_cs_and_ss():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0])
    shape = (3, 3, 1)
    zero = np.zeros(shape)
    out = two_halo_velocity_moments(
        pair_kernels=_point_pair_kernels(
            logM,
            r,
            np.ones(3),
            np.ones(3),
            np.ones(3),
            {name: zero for name in ("cc", "cs", "sc", "ss")},
        ),
        halo_moments=HaloPairMoments(
            m10=np.full(shape, -3.0),
            c20=np.full(shape, 5.0),
            c02=np.full(shape, 7.0),
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.zeros(3),
            sigma_s_sq=np.full(3, 11.0),
        ),
        tolerance=1e-12,
    )

    np.testing.assert_allclose(out.cs.c20, 5.0 + 11.0)
    np.testing.assert_allclose(out.sc.c02, 7.0 + 11.0)
    np.testing.assert_allclose(out.ss.c20, 5.0 + 22.0)
    np.testing.assert_allclose(out.ss.c02, 7.0 + 22.0)


def test_two_mass_mixture_c20_includes_between_mean_variance():
    logM = np.array([0.0, 1.0])
    r = np.array([1.0])
    means = np.array([[-1.0, -3.0], [-3.0, -5.0]])[:, :, None]
    shape = means.shape
    zero = np.zeros(shape)
    out = two_halo_velocity_moments(
        pair_kernels=_point_pair_kernels(
            logM,
            r,
            np.ones(2),
            np.ones(2),
            np.ones(2),
            {name: zero for name in ("cc", "cs", "sc", "ss")},
        ),
        halo_moments=HaloPairMoments(
            m10=means,
            c20=np.full(shape, 7.0),
            c02=np.full(shape, 4.0),
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.zeros(2),
            sigma_s_sq=np.zeros(2),
        ),
        tolerance=1e-12,
    )

    weighted_mean = -3.0
    weighted_variance = np.mean((means[..., 0] - weighted_mean) ** 2)
    assert weighted_variance == pytest.approx(2.0)
    assert out.cc.m10[0] == pytest.approx(weighted_mean)
    assert out.cc.c20[0] == pytest.approx(7.0 + weighted_variance)
    assert out.cc.c20[0] != pytest.approx(7.0)


def test_symmetric_auto_sample_cs_and_sc_agree_after_mass_axis_swap():
    logM = np.array([0.0, 1.0, 2.0])
    r = np.array([1.0, 2.0])
    m1, m2, rr = np.meshgrid(logM, logM, r, indexing="ij")
    symmetric_m10 = -2.0 - m1 - m2 - 0.1 * rr
    symmetric_c20 = 5.0 + (m1 - m2) ** 2 + 0.0 * rr
    symmetric_c02 = 7.0 + 0.5 * (m1 + m2) + 0.0 * rr
    xi = 0.1 * (1.0 + m1) * (1.0 + m2) / rr
    out = two_halo_velocity_moments(
        pair_kernels=_point_pair_kernels(
            logM,
            r,
            np.array([1.0, 0.8, 0.4]),
            np.array([0.2, 0.7, 1.0]),
            np.array([0.1, 0.5, 1.2]),
            {name: xi for name in ("cc", "cs", "sc", "ss")},
        ),
        halo_moments=HaloPairMoments(
            m10=symmetric_m10,
            c20=symmetric_c20,
            c02=symmetric_c02,
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.array([1.0, 4.0, 9.0]),
            sigma_s_sq=np.array([16.0, 25.0, 36.0]),
        ),
        tolerance=1e-12,
    )

    for name in ("D", "J10", "J20", "J02", "m10", "c20", "c02"):
        np.testing.assert_allclose(getattr(out.cs, name), getattr(out.sc, name))


def test_two_halo_uses_one_plus_xi_and_rejects_negative_pair_weights():
    logM = np.array([0.0, 1.0, 2.0])
    shape = (3, 3, 1)
    halo = HaloPairMoments(
        m10=np.full(shape, -3.0),
        c20=np.full(shape, 5.0),
        c02=np.full(shape, 7.0),
    )
    dispersions = GalaxyVelocityDispersions(
        sigma_c_sq=np.zeros(3), sigma_s_sq=np.zeros(3)
    )
    half_pairs = np.full(shape, -0.5)
    r = np.array([1.0])
    correlations = {
        "cc": half_pairs,
        "cs": half_pairs,
        "sc": half_pairs,
        "ss": half_pairs,
    }
    kwargs = dict(
        pair_kernels=_point_pair_kernels(
            logM, r, np.ones(3), np.ones(3), np.ones(3), correlations
        ),
        halo_moments=halo,
        dispersions=dispersions,
        tolerance=1e-12,
    )

    out = two_halo_velocity_moments(**kwargs)

    # Integral of unity over [0, 2] is 2 on each mass axis; xi=-0.5 halves
    # the actual-pair density from 4 to 2.
    assert out.cc.D[0] == pytest.approx(2.0)
    assert out.cc.m10[0] == pytest.approx(-3.0)

    invalid = np.full(shape, -1.01)
    with pytest.raises(ValueError, match=r"1 \+ xi_hh_cc"):
        invalid_kwargs = kwargs.copy()
        invalid_correlations = correlations.copy()
        invalid_correlations["cc"] = invalid
        invalid_kwargs["pair_kernels"] = _point_pair_kernels(
            logM,
            r,
            np.ones(3),
            np.ones(3),
            np.ones(3),
            invalid_correlations,
        )
        two_halo_velocity_moments(**invalid_kwargs)


class _ConstantMomentHOD(HOD):
    def N_c(self, logM):
        return np.ones_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.full_like(np.asarray(logM, dtype=float), 0.5)

    def NcNs(self, logM):
        return np.full_like(np.asarray(logM, dtype=float), 0.25)

    def NsNs_minus_1(self, logM):
        # Keep the public normalization test independent of finite-window
        # ringing in the NFW self-convolution.
        return np.zeros_like(np.asarray(logM, dtype=float))


class _CentralOnlyHOD(HOD):
    def N_c(self, logM):
        return np.ones_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))


class _SatelliteOnlyHOD(HOD):
    def N_c(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.ones_like(np.asarray(logM, dtype=float))

    def NcNs(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))

    def NsNs_minus_1(self, logM):
        # Keep this public edge case free of finite-window self-convolution
        # ringing. The nonzero one-halo ss relation is tested analytically.
        return np.zeros_like(np.asarray(logM, dtype=float))


class _EmptyHOD(HOD):
    def N_c(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))

    def NcNs(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))

    def NsNs_minus_1(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))

    def NcNs(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))

    def NsNs_minus_1(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))


def _small_public_model():
    logM = np.array([12.0, 13.0, 14.0])
    r = np.logspace(-1.0, 1.0, 16)
    mass_factor = np.array([1.0, 1.1, 1.2])
    xi_hh = (
        mass_factor[:, None, None]
        * mass_factor[None, :, None]
        * (0.05 / r)[None, None, :]
    )
    return HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=np.array([2.0, 1.0, 0.5]) * 1e-4,
        r=r,
        xi_hh=xi_hh,
        profile=NFWProfile(c_model="duffy08", halo_def="200m"),
    )


def test_central_only_hod_with_zero_residual_reproduces_halo_moments():
    hm = _small_public_model()
    shape = hm.xi_hh.shape
    halo = TabulatedHaloPairMoments(
        r=hm.r,
        logM=hm.logM,
        m10=np.full(shape, -80.0),
        c20=np.full(shape, 400.0),
        c02=np.full(shape, 225.0),
    )

    out = hm.galaxy_velocity_moments(
        _CentralOnlyHOD(),
        halo,
        sigma_c_sq=np.zeros(hm.logM.size),
        sigma_s_sq=np.zeros(hm.logM.size),
    )

    np.testing.assert_allclose(out.two_halo.cc.m10, -80.0)
    np.testing.assert_allclose(out.two_halo.cc.c20, 400.0)
    np.testing.assert_allclose(out.two_halo.cc.c02, 225.0)
    np.testing.assert_array_equal(out.two_halo.cs.D, np.zeros(hm.r.size))
    np.testing.assert_array_equal(out.two_halo.sc.D, np.zeros(hm.r.size))
    np.testing.assert_array_equal(out.two_halo.ss.D, np.zeros(hm.r.size))
    assert np.all(np.isnan(out.two_halo.ss.m10))
    np.testing.assert_allclose(out.total.m10, out.two_halo.cc.m10)
    assert out.pair_density is out.total.D
    assert out.valid is out.total.valid
    assert out.m10 is out.total.m10
    assert out.c20 is out.total.c20
    assert out.c02 is out.total.c02
    los = out.project_los(np.array([0.0, 0.5, 1.0]))
    assert los.c3 is None
    assert los.c4 is None
    np.testing.assert_allclose(los.c2[0], out.c02)
    np.testing.assert_allclose(los.c2[-1], out.c20)


def test_satellite_only_hod_and_empty_sample_are_supported():
    hm = _small_public_model()
    shape = hm.xi_hh.shape
    halo = TabulatedHaloPairMoments(
        r=hm.r,
        logM=hm.logM,
        m10=np.full(shape, -40.0),
        c20=np.full(shape, 100.0),
        c02=np.full(shape, 80.0),
    )
    sigma_s_sq = np.full(hm.logM.size, 25.0)

    satellites = hm.galaxy_velocity_moments(
        _SatelliteOnlyHOD(),
        halo,
        sigma_c_sq=np.zeros(hm.logM.size),
        sigma_s_sq=sigma_s_sq,
    )

    assert satellites.n_c == 0.0
    assert satellites.n_s > 0.0
    np.testing.assert_array_equal(satellites.two_halo.cc.D, np.zeros(hm.r.size))
    np.testing.assert_array_equal(satellites.two_halo.cs.D, np.zeros(hm.r.size))
    np.testing.assert_array_equal(satellites.two_halo.sc.D, np.zeros(hm.r.size))
    assert np.all(satellites.two_halo.ss.D > 0.0)
    np.testing.assert_allclose(satellites.two_halo.ss.c20, 100.0 + 50.0)
    np.testing.assert_allclose(satellites.two_halo.ss.c02, 80.0 + 50.0)
    np.testing.assert_allclose(
        satellites.total.D,
        satellites.one_halo.ss.D + satellites.two_halo.ss.D,
    )
    assert np.all(satellites.total.c20[satellites.total.valid] >= 0.0)
    assert np.all(satellites.total.c02[satellites.total.valid] >= 0.0)

    empty = hm.galaxy_velocity_moments(
        _EmptyHOD(),
        halo,
        sigma_c_sq=np.zeros(hm.logM.size),
        sigma_s_sq=np.zeros(hm.logM.size),
    )
    empty_clustering = hm.galaxy_clustering(_EmptyHOD())

    assert empty.n_g == 0.0
    np.testing.assert_array_equal(empty.total.D, np.zeros(hm.r.size))
    np.testing.assert_array_equal(empty.total.J10, np.zeros(hm.r.size))
    np.testing.assert_array_equal(empty.total.J20, np.zeros(hm.r.size))
    np.testing.assert_array_equal(empty.total.J02, np.zeros(hm.r.size))
    assert np.all(~empty.total.valid)
    assert np.all(np.isnan(empty.total.m10))
    np.testing.assert_array_equal(
        empty.total.D,
        empty.n_g**2 * (1.0 + empty_clustering.xi_gg),
    )


def test_tabulated_and_callable_providers_produce_identical_results():
    hm = _small_public_model()
    m1, m2, rr = np.meshgrid(hm.logM, hm.logM, hm.r, indexing="ij")
    tables = {
        "m10": -30.0 - 0.5 * (m1 + m2) - rr,
        "c20": 100.0 + (m1 - m2) ** 2 + 0.0 * rr,
        "c02": 80.0 + 0.25 * (m1 + m2) + 0.0 * rr,
        "c30": -5.0 - rr + 0.0 * (m1 + m2),
        "c12": -2.0 + 0.0 * (rr + m1 + m2),
        "c40": 40_000.0 + 0.0 * (rr + m1 + m2),
        "c22": 10_000.0 + 0.0 * (rr + m1 + m2),
        "c04": 20_000.0 + 0.0 * (rr + m1 + m2),
    }
    tabulated_halo = TabulatedHaloPairMoments(
        r=hm.r,
        logM=hm.logM,
        **tables,
    )
    callable_halo = CallableHaloPairMoments(
        m10=lambda radius, mass1, mass2: (
            -30.0 - 0.5 * (mass1 + mass2) - radius
        ),
        c20=lambda radius, mass1, mass2: (
            100.0 + (mass1 - mass2) ** 2 + 0.0 * radius
        ),
        c02=lambda radius, mass1, mass2: (
            80.0 + 0.25 * (mass1 + mass2) + 0.0 * radius
        ),
        c30=lambda radius, mass1, mass2: (
            -5.0 - radius + 0.0 * (mass1 + mass2)
        ),
        c12=lambda radius, mass1, mass2: (
            -2.0 + 0.0 * (radius + mass1 + mass2)
        ),
        c40=lambda radius, mass1, mass2: (
            40_000.0 + 0.0 * (radius + mass1 + mass2)
        ),
        c22=lambda radius, mass1, mass2: (
            10_000.0 + 0.0 * (radius + mass1 + mass2)
        ),
        c04=lambda radius, mass1, mass2: (
            20_000.0 + 0.0 * (radius + mass1 + mass2)
        ),
    )
    tabulated_dispersion = TabulatedGalaxyVelocityDispersions(
        logM=hm.logM,
        sigma_c_sq=np.array([1.0, 2.0, 3.0]),
        sigma_s_sq=np.array([4.0, 5.0, 6.0]),
    )
    callable_dispersion = CallableGalaxyVelocityDispersions(
        sigma_c_sq=lambda mass: mass - 11.0,
        sigma_s_sq=lambda mass: mass - 8.0,
    )

    tabulated = hm.galaxy_velocity_moments(
        _ConstantMomentHOD(),
        tabulated_halo,
        tabulated_dispersion,
    )
    callable_result = hm.galaxy_velocity_moments(
        _ConstantMomentHOD(),
        callable_halo,
        callable_dispersion,
    )

    for channel in ("cc", "cs", "sc", "ss"):
        left = getattr(tabulated.two_halo, channel)
        right = getattr(callable_result.two_halo, channel)
        for name in (
            "D", "J10", "J20", "J02", "J30", "J12", "J40", "J22", "J04",
            "m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04",
            "c20", "c02", "c30", "c12", "c40", "c22", "c04",
        ):
            np.testing.assert_allclose(getattr(left, name), getattr(right, name))
    assert tabulated.total.has_higher_order
    assert callable_result.total.has_higher_order
    assert tabulated.c30 is tabulated.total.c30
    assert tabulated.c12 is tabulated.total.c12
    assert tabulated.c40 is tabulated.total.c40
    assert tabulated.c22 is tabulated.total.c22
    assert tabulated.c04 is tabulated.total.c04
    assert tabulated.project_los(0.5).has_higher_order
    for name in ("J30", "J12", "J40", "J22", "J04"):
        np.testing.assert_allclose(
            getattr(tabulated.total, name),
            getattr(callable_result.total, name),
        )


def test_public_api_rejects_asymmetric_halo_moment_tables():
    hm = _small_public_model()
    shape = hm.xi_hh.shape
    asymmetric = np.zeros(shape)
    asymmetric[0, 1] = 1.0
    halo = TabulatedHaloPairMoments(
        r=hm.r,
        logM=hm.logM,
        m10=asymmetric,
        c20=np.ones(shape),
        c02=np.ones(shape),
    )

    with pytest.raises(ValueError, match=r"m10_h is asymmetric under M1 <-> M2"):
        hm.galaxy_velocity_moments(
            _CentralOnlyHOD(),
            halo,
            sigma_c_sq=np.zeros(hm.logM.size),
            sigma_s_sq=np.zeros(hm.logM.size),
        )


def test_public_api_rejects_negative_conditional_halo_variances():
    hm = _small_public_model()
    shape = hm.xi_hh.shape
    for name in ("c20", "c02"):
        fields = {
            "m10": np.zeros(shape),
            "c20": np.ones(shape),
            "c02": np.ones(shape),
        }
        fields[name][0, 0, 0] = -1.0
        halo = TabulatedHaloPairMoments(r=hm.r, logM=hm.logM, **fields)
        with pytest.raises(ValueError, match=f"{name}_h"):
            hm.galaxy_velocity_moments(
                _CentralOnlyHOD(),
                halo,
                sigma_c_sq=np.zeros(hm.logM.size),
                sigma_s_sq=np.zeros(hm.logM.size),
            )


def test_public_total_reproduces_existing_ordered_pair_normalization():
    logM = np.linspace(12.0, 14.0, 4)
    dn = np.array([2.0, 1.5, 1.0, 0.5]) * 1e-4
    r = np.logspace(-2.0, -0.3, 48)
    xi_hh = np.zeros((logM.size, logM.size, r.size))
    hm = HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=dn,
        r=r,
        xi_hh=xi_hh,
        profile=NFWProfile(c_model="duffy08", halo_def="200m"),
    )
    hod = _ConstantMomentHOD()
    shape = xi_hh.shape
    halo_provider = TabulatedHaloPairMoments(
        r=r,
        logM=logM,
        m10=np.full(shape, -100.0),
        c20=np.full(shape, 400.0),
        c02=np.full(shape, 225.0),
    )

    velocity = hm.galaxy_velocity_moments(
        hod,
        halo_provider,
        sigma_c_sq=np.zeros(logM.size),
        sigma_s_sq=np.full(logM.size, 25.0),
    )
    clustering = hm.galaxy_clustering(hod)

    np.testing.assert_allclose(
        velocity.one_halo.cs.D / (velocity.n_c * velocity.n_s),
        clustering.xi_1h_cs,
    )
    np.testing.assert_allclose(
        velocity.two_halo.cc.D / velocity.n_c**2 - 1.0,
        clustering.xi_2h_cc,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        velocity.two_halo.cs.D / (velocity.n_c * velocity.n_s) - 1.0,
        clustering.xi_2h_cs,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        velocity.two_halo.sc.D / (velocity.n_s * velocity.n_c) - 1.0,
        clustering.xi_2h_cs,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        velocity.total.D / velocity.n_g**2 - 1.0,
        clustering.xi_gg,
        rtol=1e-12,
        atol=1e-14,
    )
    one_halo_total = velocity.total_one_halo()
    two_halo_total = velocity.total_two_halo()
    one_halo_cs_sc = velocity.combined_cs_sc(halo_term="1h")
    combined_cs_sc = velocity.combined_cs_sc()
    np.testing.assert_allclose(
        one_halo_cs_sc.D,
        velocity.one_halo.cs.D + velocity.one_halo.sc.D,
    )
    np.testing.assert_allclose(one_halo_cs_sc.D, 2.0 * velocity.one_halo.cs.D)
    assert one_halo_cs_sc.pair_channel == "cs+sc"
    assert one_halo_cs_sc.halo_term == "1h"
    np.testing.assert_allclose(
        combined_cs_sc.D,
        velocity.channels.cs.D + velocity.channels.sc.D,
    )
    for name in ("D", "J10", "J20", "J02"):
        np.testing.assert_allclose(
            getattr(velocity.total, name),
            getattr(one_halo_total, name) + getattr(two_halo_total, name),
        )
    assert one_halo_total.halo_term == "1h"
    assert two_halo_total.halo_term == "2h"
    np.testing.assert_allclose(
        velocity.total.D,
        velocity.n_g**2 * (1.0 + clustering.xi_gg),
        rtol=1e-12,
        atol=1e-18,
    )
    assert velocity.channel("cs") is velocity.channels.cs
    assert velocity.channel("ss", halo_term="1h") is velocity.one_halo.ss
    assert velocity.all_pairs() is velocity.total
    assert np.all(velocity.total.m10 < 0.0)
    assert np.all(velocity.total.c20[velocity.total.valid] >= 0.0)
    assert np.all(velocity.total.c02[velocity.total.valid] >= 0.0)


def test_fourier_two_halo_profiles_match_clustering_pair_density():
    logM = np.linspace(12.0, 14.0, 4)
    dn = np.array([2.0, 1.5, 1.0, 0.5]) * 1e-4
    r = np.logspace(-2.0, 2.0, 128)
    mass_factor = 1.0 + 0.05 * np.arange(logM.size)
    radial = 0.05 * np.exp(-(r / 4.0) ** 2)
    xi_hh = (
        mass_factor[:, None, None]
        * mass_factor[None, :, None]
        * radial[None, None, :]
    )
    hm = HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=dn,
        r=r,
        xi_hh=xi_hh,
        profile=NFWProfile(c_model="duffy08", halo_def="200m"),
        two_halo_profile="fourier",
    )
    hod = _ConstantMomentHOD()
    moments = TabulatedHaloPairMoments(
        r=r,
        logM=logM,
        m10=np.full(xi_hh.shape, -50.0),
        c20=np.full(xi_hh.shape, 100.0),
        c02=np.full(xi_hh.shape, 80.0),
    )

    velocity = hm.galaxy_velocity_moments(
        hod,
        moments,
        sigma_c_sq=np.zeros(logM.size),
        sigma_s_sq=np.ones(logM.size),
    )
    clustering = hm.galaxy_clustering(hod)

    np.testing.assert_allclose(
        velocity.two_halo.cs.D / (velocity.n_c * velocity.n_s) - 1.0,
        clustering.xi_2h_cs,
        rtol=2e-10,
        atol=2e-10,
    )
    np.testing.assert_allclose(
        velocity.two_halo.sc.D / (velocity.n_s * velocity.n_c) - 1.0,
        clustering.xi_2h_cs,
        rtol=2e-10,
        atol=2e-10,
    )
    np.testing.assert_allclose(
        velocity.two_halo.ss.D / velocity.n_s**2 - 1.0,
        clustering.xi_2h_ss,
        rtol=2e-10,
        atol=2e-10,
    )
    np.testing.assert_allclose(
        velocity.total.D,
        velocity.n_g**2 * (1.0 + clustering.xi_gg),
        rtol=2e-10,
        atol=2e-18,
    )


def test_signed_one_halo_transform_component_preserves_clustering_sum():
    logM = np.linspace(11.5, 14.5, 16)
    dn = 1e-3 * 10.0 ** (-(logM - 12.0))
    r = np.logspace(-1.5, 1.5, 96)
    xi_hh = np.zeros((logM.size, logM.size, r.size))
    hm = HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=dn,
        r=r,
        xi_hh=xi_hh,
        profile=NFWProfile(),
    )
    hod = ZhengHOD(
        logMcut=12.5, logM1=13.7, alpha=1.0, sigma=0.3
    )
    moments = TabulatedHaloPairMoments(
        r=r,
        logM=logM,
        m10=np.full(xi_hh.shape, -20.0),
        c20=np.full(xi_hh.shape, 100.0),
        c02=np.full(xi_hh.shape, 80.0),
    )

    velocity = hm.galaxy_velocity_moments(
        hod,
        moments,
        sigma_c_sq=np.zeros(logM.size),
        sigma_s_sq=np.ones(logM.size),
    )
    clustering = hm.galaxy_clustering(hod)

    assert np.any(velocity.one_halo.ss.D < 0.0)
    np.testing.assert_allclose(
        velocity.one_halo.ss.D / velocity.n_s**2,
        clustering.xi_1h_ss,
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_array_equal(
        velocity.one_halo.ss.valid,
        velocity.one_halo.ss.D > 0.0,
    )
    assert np.all(velocity.total.valid)
    np.testing.assert_allclose(
        velocity.total.D,
        velocity.n_g**2 * (1.0 + clustering.xi_gg),
        rtol=2e-12,
        atol=2e-18,
    )


def test_exact_halo_exclusion_returns_zero_density_and_nan_moments():
    logM = np.array([0.0, 1.0, 2.0])
    shape = (3, 3, 1)
    excluded = np.full(shape, -1.0)
    r = np.array([1.0])
    out = two_halo_velocity_moments(
        pair_kernels=_point_pair_kernels(
            logM,
            r,
            np.ones(3),
            np.ones(3),
            np.ones(3),
            {"cc": excluded, "cs": excluded, "sc": excluded, "ss": excluded},
        ),
        halo_moments=HaloPairMoments(
            m10=np.full(shape, -10.0),
            c20=np.ones(shape),
            c02=np.ones(shape),
        ),
        dispersions=GalaxyVelocityDispersions(
            sigma_c_sq=np.zeros(3), sigma_s_sq=np.zeros(3)
        ),
        tolerance=1e-12,
    )

    assert out.cc.D[0] == 0.0
    assert out.cc.J10[0] == 0.0
    assert out.cc.J20[0] == 0.0
    assert out.cc.J02[0] == 0.0
    assert np.all(
        np.isfinite([out.cc.D[0], out.cc.J10[0], out.cc.J20[0], out.cc.J02[0]])
    )
    assert not out.cc.valid[0]
    assert np.isnan(out.cc.m10[0])
    assert np.isnan(out.cc.c20[0])
    assert np.isnan(out.cc.c02[0])


def test_two_halo_monte_carlo_matches_all_ordered_channels():
    rng = np.random.default_rng(8128)
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 0.7, 0.3])
    N_c = np.array([0.2, 0.7, 1.0])
    N_s = np.array([0.1, 0.5, 1.4])
    m1, m2 = np.meshgrid(logM, logM, indexing="ij")
    m10_2d = -40.0 - 5.0 * (m1 - 12.0) - 8.0 * (m2 - 12.0)
    c20_2d = 100.0 + 10.0 * (m1 - 12.0) + 6.0 * (m2 - 12.0)
    c02_2d = 64.0 + 4.0 * (m1 - 12.0) + 3.0 * (m2 - 12.0)
    halo = HaloPairMoments(
        m10=m10_2d[:, :, None],
        c20=c20_2d[:, :, None],
        c02=c02_2d[:, :, None],
    )
    dispersions = GalaxyVelocityDispersions(
        sigma_c_sq=np.array([0.0, 9.0, 16.0]),
        sigma_s_sq=np.array([25.0, 36.0, 49.0]),
    )
    zero = np.zeros((3, 3, 1))
    r = np.array([1.0])
    predicted = two_halo_velocity_moments(
        pair_kernels=_point_pair_kernels(
            logM,
            r,
            dn,
            N_c,
            N_s,
            {"cc": zero, "cs": zero, "sc": zero, "ss": zero},
        ),
        halo_moments=halo,
        dispersions=dispersions,
        tolerance=1e-12,
    )
    node_weights = _trapz_node_weights(logM)
    n_draw = 180_000
    types = {
        "cc": (N_c, N_c, dispersions.sigma_c_sq, dispersions.sigma_c_sq),
        "cs": (N_c, N_s, dispersions.sigma_c_sq, dispersions.sigma_s_sq),
        "sc": (N_s, N_c, dispersions.sigma_s_sq, dispersions.sigma_c_sq),
        "ss": (N_s, N_s, dispersions.sigma_s_sq, dispersions.sigma_s_sq),
    }
    for name, (N1, N2, sigma1, sigma2) in types.items():
        p1 = node_weights * dn * N1
        p2 = node_weights * dn * N2
        p1 /= p1.sum()
        p2 /= p2.sum()
        i = rng.choice(3, size=n_draw, p=p1)
        j = rng.choice(3, size=n_draw, p=p2)
        vr = rng.normal(m10_2d[i, j], np.sqrt(c20_2d[i, j]))
        vt = rng.normal(0.0, np.sqrt(c02_2d[i, j]))
        pair_sigma = np.sqrt(sigma1[i] + sigma2[j])
        vr += rng.normal(0.0, pair_sigma)
        vt += rng.normal(0.0, pair_sigma)

        result = getattr(predicted, name)
        assert vr.mean() == pytest.approx(result.m10[0], abs=0.12)
        assert vr.var() == pytest.approx(result.c20[0], rel=0.012)
        assert vt.var() == pytest.approx(result.c02[0], rel=0.012)


def test_one_halo_monte_carlo_matches_cs_and_ss_relations():
    rng = np.random.default_rng(2718)
    sigma_c_sq = 9.0
    sigma_s_sq = 36.0
    n_draw = 250_000
    central = rng.normal(0.0, np.sqrt(sigma_c_sq), size=n_draw)
    satellite_1 = rng.normal(0.0, np.sqrt(sigma_s_sq), size=n_draw)
    satellite_2 = rng.normal(0.0, np.sqrt(sigma_s_sq), size=n_draw)
    cs = satellite_1 - central
    ss = satellite_2 - satellite_1

    assert cs.mean() == pytest.approx(0.0, abs=0.05)
    assert cs.var() == pytest.approx(sigma_c_sq + sigma_s_sq, rel=0.01)
    assert ss.mean() == pytest.approx(0.0, abs=0.05)
    assert ss.var() == pytest.approx(2.0 * sigma_s_sq, rel=0.01)


def test_public_api_rejects_negative_input_variance():
    logM = np.array([12.0, 13.0, 14.0])
    r = np.logspace(-1.0, 0.0, 8)
    shape = (3, 3, 8)
    hm = HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=np.ones(3),
        r=r,
        xi_hh=np.zeros(shape),
        profile=NFWProfile(),
    )
    moments = TabulatedHaloPairMoments(
        r=r,
        logM=logM,
        m10=np.zeros(shape),
        c20=np.ones(shape),
        c02=np.ones(shape),
    )

    with pytest.raises(ValueError, match="sigma_c_sq"):
        hm.galaxy_velocity_moments(
            _ConstantMomentHOD(),
            moments,
            sigma_c_sq=np.array([0.0, -1.0, 0.0]),
            sigma_s_sq=np.zeros(3),
        )
