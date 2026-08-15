import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from annyun import HaloModel, NFWProfile, ZhengHOD
from annyun.ft import interp_along_last_logx, pk2xi_along_axis, xi2pk_along_axis
from annyun.hod import HOD
from annyun.kernels import (
    P_2h_cs,
    P_2h_ss,
    double_mass_integral,
    xi_1h_cs,
    xi_1h_ss,
    xi_2h_cc,
    xi_2h_cross,
)


class _ToyHOD(HOD):
    def N_c(self, logM):
        return np.array([0.2, 0.6, 0.9, 1.0])

    def N_s(self, logM):
        return np.array([0.1, 0.4, 0.8, 1.3])

    def NcNs(self, logM):
        # Deliberately not N_c * N_s and not the base-class default.
        return np.array([0.03, 0.3, 0.9, 1.5])

    def NsNs_minus_1(self, logM):
        # Deliberately non-Poisson.
        return np.array([0.01, 0.12, 0.7, 2.1])


def _make_model(*, two_halo_profile="point", xi_hh=None):
    logM = np.linspace(12.0, 14.0, 4)
    r = np.logspace(-2.0, 2.0, 128)
    dn = np.array([2.0, 1.5, 1.0, 0.5]) * 1e-4
    if xi_hh is None:
        bias = 1.0 + 0.08 * np.arange(logM.size)
        radial = 0.08 * np.exp(-(r / 5.0) ** 2)
        xi_hh = (
            bias[:, None, None]
            * bias[None, :, None]
            * radial[None, None, :]
        )
    return HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=dn,
        r=r,
        xi_hh=xi_hh,
        profile=NFWProfile(c_model="duffy08", halo_def="200m"),
        two_halo_profile=two_halo_profile,
    )


@pytest.mark.parametrize("two_halo_profile", ["point", "fourier"])
def test_public_clustering_matches_pre_refactor_numerical_route(two_halo_profile):
    """Reconstruct every public field using the pre-refactor kernel sequence."""
    hm = _make_model(two_halo_profile=two_halo_profile)
    hod = ZhengHOD(
        logMcut=12.4, logM1=13.4, alpha=1.0, sigma=0.25, kappa=1.0
    )
    result = hm.galaxy_clustering(hod)
    N_c = hod.N_c(hm.logM)
    N_s = hod.N_s(hm.logM)
    n_c = np.trapezoid(hm.dn_dlogM * N_c, hm.logM)
    n_s = np.trapezoid(hm.dn_dlogM * N_s, hm.logM)
    n_g = n_c + n_s
    f_c, f_s = n_c / n_g, n_s / n_g

    xi_1cs = xi_1h_cs(
        hm.logM, hm.dn_dlogM, hod.NcNs(hm.logM), hm.u_s_r, n_c, n_s
    )
    xi_1ss = xi_1h_ss(
        hm.logM,
        hm.dn_dlogM,
        hod.NsNs_minus_1(hm.logM),
        hm.lambda_ss_r,
        n_s,
    )
    xi_2cc = xi_2h_cc(hm.logM, hm.dn_dlogM, N_c, hm.xi_hh, n_c)

    if two_halo_profile == "point":
        xi_2cs = xi_2h_cross(
            hm.logM, hm.dn_dlogM, N_c, N_s, hm.xi_hh, n_c, n_s
        )
        xi_2ss = xi_2h_cross(
            hm.logM, hm.dn_dlogM, N_s, N_s, hm.xi_hh, n_s, n_s
        )
        _, P_2cs = xi2pk_along_axis(hm.r, xi_2cs)
        _, P_2ss = xi2pk_along_axis(hm.r, xi_2ss)
        P_2cs = hm._regrid_k(P_2cs)
        P_2ss = hm._regrid_k(P_2ss)
    else:
        P_2cs_transform = P_2h_cs(
            hm.logM,
            hm.dn_dlogM,
            N_c,
            N_s,
            hm.transform_u_s_k,
            hm.P_hh_transform_k,
            n_c,
            n_s,
        )
        P_2ss_transform = P_2h_ss(
            hm.logM,
            hm.dn_dlogM,
            N_s,
            hm.transform_u_s_k,
            hm.P_hh_transform_k,
            n_s,
        )
        P_2cs = interp_along_last_logx(
            hm.transform_k, P_2cs_transform, hm.k, bounds_error=False
        )
        P_2ss = interp_along_last_logx(
            hm.transform_k, P_2ss_transform, hm.k, bounds_error=False
        )
        _, xi_2cs_transform = pk2xi_along_axis(
            hm.transform_k, P_2cs_transform
        )
        _, xi_2ss_transform = pk2xi_along_axis(
            hm.transform_k, P_2ss_transform
        )
        xi_2cs = interp_along_last_logx(
            hm.transform_r, xi_2cs_transform, hm.r
        )
        xi_2ss = interp_along_last_logx(
            hm.transform_r, xi_2ss_transform, hm.r
        )

    _, P_1cs = xi2pk_along_axis(hm.r, xi_1cs)
    _, P_1ss = xi2pk_along_axis(hm.r, xi_1ss)
    _, P_2cc = xi2pk_along_axis(hm.r, xi_2cc)
    P_1cs = hm._regrid_k(P_1cs)
    P_1ss = hm._regrid_k(P_1ss)
    P_2cc = hm._regrid_k(P_2cc)
    xi_gg = (
        f_c**2 * xi_2cc
        + 2.0 * f_c * f_s * (xi_1cs + xi_2cs)
        + f_s**2 * (xi_1ss + xi_2ss)
    )
    P_gg = (
        f_c**2 * P_2cc
        + 2.0 * f_c * f_s * (P_1cs + P_2cs)
        + f_s**2 * (P_1ss + P_2ss)
    )

    assert result.n_c == n_c
    assert result.n_s == n_s
    assert result.n_g == n_g
    assert result.f_c == f_c
    assert result.f_s == f_s
    expected = {
        "xi_gg": xi_gg,
        "xi_1h_cs": xi_1cs,
        "xi_1h_ss": xi_1ss,
        "xi_2h_cc": xi_2cc,
        "xi_2h_cs": xi_2cs,
        "xi_2h_ss": xi_2ss,
        "P_gg": P_gg,
        "P_1h_cs": P_1cs,
        "P_1h_ss": P_1ss,
        "P_2h_cc": P_2cc,
        "P_2h_cs": P_2cs,
        "P_2h_ss": P_2ss,
    }
    for name, values in expected.items():
        np.testing.assert_array_equal(getattr(result, name), values)


def test_one_halo_mass_weights_reuse_factorial_moments_and_profiles():
    hm = _make_model()
    hod = _ToyHOD()
    pair = hm._galaxy_pair_kernels(hod)
    expected_cs = (
        hm.dn_dlogM * hod.NcNs(hm.logM)
    )[:, None] * hm.u_s_r
    expected_ss = (
        hm.dn_dlogM * hod.NsNs_minus_1(hm.logM)
    )[:, None] * hm.lambda_ss_r

    np.testing.assert_array_equal(pair.one_halo.cs.mass_weight, expected_cs)
    np.testing.assert_array_equal(pair.one_halo.sc.mass_weight, expected_cs)
    np.testing.assert_array_equal(pair.one_halo.ss.mass_weight, expected_ss)
    np.testing.assert_array_equal(
        pair.one_halo.cs.integrate(validate_pair_density=False),
        np.trapezoid(expected_cs, hm.logM, axis=0),
    )
    np.testing.assert_array_equal(
        pair.one_halo.ss.integrate(validate_pair_density=False),
        np.trapezoid(expected_ss, hm.logM, axis=0),
    )
    field = hm.r[None, :] + 0.5 * hm.logM[:, None]
    expected_weighted = np.trapezoid(expected_cs * field, hm.logM, axis=0)
    np.testing.assert_allclose(pair.one_halo.cs.integrate(field), expected_weighted)
    np.testing.assert_allclose(
        pair.one_halo.cs.integrate(lambda r, mass: r + 0.5 * mass),
        expected_weighted,
    )
    integrated = pair.one_halo.cs.integrate_many(
        {"D": None, "weighted": field},
        validate_pair_density=False,
    )
    np.testing.assert_array_equal(
        integrated["D"],
        pair.one_halo.cs.integrate(validate_pair_density=False),
    )
    np.testing.assert_allclose(integrated["weighted"], expected_weighted)


def test_ordered_channel_sums_reproduce_old_auto_correlation_decomposition():
    hm = _make_model()
    hod = _ToyHOD()
    result = hm.galaxy_clustering(hod)
    pair = hm._galaxy_pair_kernels(hod, default_chunk_size=1)

    D_1cs = pair.one_halo.cs.integrate(validate_pair_density=False)
    D_1sc = pair.one_halo.sc.integrate(validate_pair_density=False)
    D_1ss = pair.one_halo.ss.integrate(validate_pair_density=False)
    D_2cc = pair.two_halo.cc.integrate_actual(chunk_size=1)
    D_2cs = pair.two_halo.cs.integrate_actual(chunk_size=1)
    D_2sc = pair.two_halo.sc.integrate_actual(chunk_size=1)
    D_2ss = pair.two_halo.ss.integrate_actual(chunk_size=1)

    np.testing.assert_allclose(
        D_1cs + D_1sc,
        2.0 * result.n_c * result.n_s * result.xi_1h_cs,
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        pair.two_halo.cs.integrated_excess_correlation()
        + pair.two_halo.sc.integrated_excess_correlation(),
        2.0 * result.n_c * result.n_s * result.xi_2h_cs,
        rtol=1e-14,
    )
    total_D = D_1cs + D_1sc + D_1ss + D_2cc + D_2cs + D_2sc + D_2ss
    np.testing.assert_allclose(
        total_D / result.n_g**2 - 1.0,
        result.xi_gg,
        rtol=2e-12,
        atol=2e-12,
    )


def test_two_halo_actual_weight_uses_one_plus_xi_and_integrates_fields():
    template = _make_model()
    xi_hh = np.full_like(template.xi_hh, -0.25)
    hm = _make_model(xi_hh=xi_hh)
    hod = _ToyHOD()
    pair = hm._galaxy_pair_kernels(hod, default_chunk_size=1).two_halo.cs
    xi_before = hm.xi_hh.copy()
    N_c = hod.N_c(hm.logM)
    N_s = hod.N_s(hm.logM)
    w1 = hm.dn_dlogM * N_c
    w2 = hm.dn_dlogM * N_s

    chunks = list(pair.iter_actual_weight_chunks(chunk_size=1))
    np.testing.assert_array_equal(hm.xi_hh, xi_before)
    assert [weight.shape for _, weight in chunks] == [
        (1, hm.logM.size, hm.r.size)
    ] * hm.logM.size
    np.testing.assert_allclose(
        chunks[0][1],
        np.broadcast_to(
            w1[0] * w2[None, :, None] * 0.75,
            (1, hm.logM.size, hm.r.size),
        ),
        rtol=0.0,
        atol=0.0,
    )

    expected_D = double_mass_integral(
        hm.logM, w1, w2, np.full_like(hm.xi_hh, 0.75)
    )
    np.testing.assert_allclose(pair.integrate_actual(), expected_D, rtol=1e-14)

    field = (
        hm.r[None, None, :]
        + 0.2 * hm.logM[:, None, None]
        + 0.3 * hm.logM[None, :, None]
    )
    expected_J = double_mass_integral(
        hm.logM, w1, w2, 0.75 * field
    )
    np.testing.assert_allclose(
        pair.integrate_actual(field, chunk_size=1), expected_J, rtol=1e-14
    )
    np.testing.assert_allclose(
        pair.integrate_actual(
            lambda r, m1, m2: r + 0.2 * m1 + 0.3 * m2,
            chunk_size=1,
        ),
        expected_J,
        rtol=1e-14,
    )


def test_fourier_actual_pair_kernel_matches_existing_profiled_2pcf():
    hm = _make_model(two_halo_profile="fourier")
    hod = _ToyHOD()
    result = hm.galaxy_clustering(hod)
    pair = hm._galaxy_pair_kernels(hod, default_chunk_size=2)

    D_cs = pair.two_halo.cs.integrate_actual(chunk_size=2)
    D_sc = pair.two_halo.sc.integrate_actual(chunk_size=2)
    D_ss = pair.two_halo.ss.integrate_actual(chunk_size=2)
    np.testing.assert_allclose(
        D_cs / (result.n_c * result.n_s) - 1.0,
        result.xi_2h_cs,
        rtol=3e-10,
        atol=3e-10,
    )
    np.testing.assert_allclose(
        D_sc / (result.n_s * result.n_c) - 1.0,
        result.xi_2h_cs,
        rtol=3e-10,
        atol=3e-10,
    )
    np.testing.assert_allclose(
        D_ss / result.n_s**2 - 1.0,
        result.xi_2h_ss,
        rtol=3e-10,
        atol=3e-10,
    )


def test_pair_kernel_validates_pair_factors_and_integration_fields():
    template = _make_model()
    hm = _make_model(xi_hh=np.full_like(template.xi_hh, -1.01))
    pair = hm._galaxy_pair_kernels(_ToyHOD()).two_halo.cc
    with pytest.raises(ValueError, match=r"1 \+ xi_hh_cc"):
        pair.integrate_actual()

    valid_pair = _make_model()._galaxy_pair_kernels(_ToyHOD()).two_halo.cc
    with pytest.raises(ValueError, match="expected"):
        valid_pair.integrate_actual(lambda r, m1, m2: r)
    bad = np.ones(
        (valid_pair.logM.size, valid_pair.logM.size, valid_pair.r.size)
    )
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        valid_pair.integrate_actual(bad)
    with pytest.raises(ValueError, match="chunk_size"):
        next(valid_pair.iter_actual_weight_chunks(chunk_size=0))


def test_pair_kernel_reports_roundoff_level_exclusion_adjustment():
    template = _make_model()
    hm = _make_model(xi_hh=np.full_like(template.xi_hh, -1.0 - 5.0e-13))
    pair = hm._galaxy_pair_kernels(_ToyHOD()).two_halo.cc

    with pytest.warns(RuntimeWarning, match=r"negative 1 \+ xi_hh was set to zero"):
        density = pair.integrate_actual()

    np.testing.assert_array_equal(density, np.zeros_like(density))
