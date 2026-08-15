import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from annyun.halo_model import HaloModel
from annyun.hod import ZhengHOD
from annyun.profiles import NFWProfile


@pytest.fixture
def cosmo():
    return FlatLambdaCDM(H0=70, Om0=0.3)


@pytest.fixture
def small_inputs(cosmo):
    logM = np.linspace(11.5, 14.5, 6)
    r = np.logspace(-1.5, 1.5, 64)
    dn = 1e-3 * 10.0 ** (-logM)
    b = 1.0 + 0.1 * np.arange(len(logM))
    a = (r / 5.0) ** -1.5 * np.exp(-r / 30.0)
    xi_hh = (b[:, None, None] * b[None, :, None]) * a[None, None, :]
    return dict(cosmo=cosmo, z=0.0, logM=logM, dn_dlogM=dn, r=r, xi_hh=xi_hh)


def test_halo_model_constructor_shapes(small_inputs):
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **small_inputs)
    N_M = small_inputs["logM"].size
    N_r = small_inputs["r"].size
    assert hm.c_arr.shape == (N_M,)
    assert hm.R_h_arr.shape == (N_M,)
    assert hm.u_s_r.shape == (N_M, N_r)
    assert hm.u_s_k.shape == (N_M, hm.k.size)
    assert hm.lambda_ss_r.shape == (N_M, N_r)
    assert hm.P_hh_k.shape == (N_M, N_M, hm.k.size)


def test_halo_model_rejects_bad_xi_hh_shape(small_inputs):
    bad = small_inputs.copy()
    bad["xi_hh"] = np.zeros((5, 5, 64))
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    with pytest.raises(ValueError, match="xi_hh"):
        HaloModel(profile=profile, **bad)


def test_halo_model_rejects_nonfinite_xi_hh(small_inputs):
    bad = small_inputs.copy()
    xi_hh = small_inputs["xi_hh"].copy()
    xi_hh[0, 0, 0] = np.nan
    bad["xi_hh"] = xi_hh
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    with pytest.raises(ValueError, match="finite"):
        HaloModel(profile=profile, **bad)


def test_halo_model_rejects_bad_dn_shape(small_inputs):
    bad = small_inputs.copy()
    bad["dn_dlogM"] = np.zeros(5)
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    with pytest.raises(ValueError, match="dn_dlogM"):
        HaloModel(profile=profile, **bad)


def test_halo_model_default_k_is_paired_with_r(small_inputs):
    from annyun.ft import paired_k_from_r
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **small_inputs)
    np.testing.assert_allclose(hm.k, paired_k_from_r(small_inputs["r"]))


def test_halo_model_accepts_custom_k_of_different_size(small_inputs):
    """User can pass a custom k grid with a different size than r — interpolation kicks in."""
    inputs = small_inputs.copy()
    # paired k from r has size N_r = 64; pass a smaller custom k
    inputs["k"] = np.logspace(-1.5, 1.5, 32)
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **inputs)
    assert hm.k.size == 32
    assert hm.P_hh_k.shape[-1] == 32
    assert hm.u_s_k.shape[-1] == 32


def test_halo_model_accepts_internal_transform_grid(small_inputs):
    inputs = small_inputs.copy()
    logM = inputs["logM"]
    transform_r = np.logspace(-1.5, 1.5, 128)
    b = 1.0 + 0.1 * np.arange(len(logM))
    a = (transform_r / 5.0) ** -1.5 * np.exp(-transform_r / 30.0)
    inputs["transform_r"] = transform_r
    inputs["transform_xi_hh"] = (
        b[:, None, None] * b[None, :, None] * a[None, None, :]
    )
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **inputs)
    assert hm.transform_r.shape == transform_r.shape
    assert hm.P_hh_transform_k.shape[-1] == transform_r.size
    assert hm.P_hh_k.shape[-1] == hm.k.size
    assert hm.lambda_ss_r.shape == (logM.size, inputs["r"].size)


from annyun.hod import ZhengHOD
from annyun.kernels import xi_2h_cross
from annyun.result import ClusteringResult


@pytest.fixture
def hm_and_hod(small_inputs):
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **small_inputs)
    hod = ZhengHOD(logMcut=12.5, logM1=13.7, alpha=1.0, sigma=0.3, kappa=1.0)
    return hm, hod


def test_number_densities_positive(hm_and_hod):
    hm, hod = hm_and_hod
    n_c, n_s, n_g = hm.number_densities(hod)
    assert n_c > 0
    assert n_s > 0
    assert n_g == pytest.approx(n_c + n_s, rel=1e-12)


def test_halo_model_rejects_bad_hod_shape(hm_and_hod):
    hm, _ = hm_and_hod

    class BadHOD:
        def N_c(self, lm):
            return np.ones(lm.size + 1)
        def N_s(self, lm):
            return np.zeros_like(lm)
        def NcNs(self, lm):
            return np.zeros_like(lm)
        def NsNs_minus_1(self, lm):
            return np.zeros_like(lm)

    with pytest.raises(ValueError, match="shape"):
        hm.number_densities(BadHOD())


def test_halo_model_rejects_invalid_hod_values(hm_and_hod):
    hm, _ = hm_and_hod

    class BadHOD:
        def N_c(self, lm):
            return np.full_like(lm, 1.2)
        def N_s(self, lm):
            return np.zeros_like(lm)
        def NcNs(self, lm):
            return np.zeros_like(lm)
        def NsNs_minus_1(self, lm):
            return np.zeros_like(lm)

    with pytest.raises(ValueError, match="N_c"):
        hm.galaxy_clustering(BadHOD())


def test_galaxy_clustering_returns_result(hm_and_hod):
    hm, hod = hm_and_hod
    res = hm.galaxy_clustering(hod)
    assert isinstance(res, ClusteringResult)
    assert res.xi_gg.shape == hm.r.shape
    assert res.P_gg.shape == hm.k.shape
    for arr_name in ("xi_1h_cs", "xi_1h_ss", "xi_2h_cc", "xi_2h_cs", "xi_2h_ss"):
        assert getattr(res, arr_name).shape == hm.r.shape
    for arr_name in ("P_1h_cs", "P_1h_ss", "P_2h_cc", "P_2h_cs", "P_2h_ss"):
        assert getattr(res, arr_name).shape == hm.k.shape


def test_galaxy_clustering_sum_of_components(hm_and_hod):
    """xi_gg = f_c^2 xi_2h_cc + 2 f_c f_s (xi_1h_cs + xi_2h_cs) + f_s^2 (xi_1h_ss + xi_2h_ss)."""
    hm, hod = hm_and_hod
    res = hm.galaxy_clustering(hod)
    f_c, f_s = res.f_c, res.f_s
    rebuilt_xi = (
        f_c ** 2 * res.xi_2h_cc
        + 2.0 * f_c * f_s * (res.xi_1h_cs + res.xi_2h_cs)
        + f_s ** 2 * (res.xi_1h_ss + res.xi_2h_ss)
    )
    np.testing.assert_allclose(res.xi_gg, rebuilt_xi, rtol=1e-12, atol=1e-300)
    rebuilt_P = (
        f_c ** 2 * res.P_2h_cc
        + 2.0 * f_c * f_s * (res.P_1h_cs + res.P_2h_cs)
        + f_s ** 2 * (res.P_1h_ss + res.P_2h_ss)
    )
    np.testing.assert_allclose(res.P_gg, rebuilt_P, rtol=1e-12, atol=1e-300)


def test_point_two_halo_profile_uses_direct_xihh(hm_and_hod):
    hm, hod = hm_and_hod
    res = hm.galaxy_clustering(hod)
    N_c = hod.N_c(hm.logM)
    N_s = hod.N_s(hm.logM)
    expected_cs = xi_2h_cross(
        hm.logM, hm.dn_dlogM, N_c, N_s, hm.xi_hh,
        n_1=res.n_c, n_2=res.n_s,
    )
    expected_ss = xi_2h_cross(
        hm.logM, hm.dn_dlogM, N_s, N_s, hm.xi_hh,
        n_1=res.n_s, n_2=res.n_s,
    )
    np.testing.assert_allclose(res.xi_2h_cs, expected_cs, rtol=1e-12)
    np.testing.assert_allclose(res.xi_2h_ss, expected_ss, rtol=1e-12)


def test_galaxy_clustering_all_centrals_limit(small_inputs):
    """A HOD with N_s ≡ 0 → f_s = 0; xi_gg = xi_2h_cc."""
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **small_inputs)

    class CentralOnly(ZhengHOD):
        def N_s(self, logM):
            return np.zeros_like(np.asarray(logM, dtype=float))

    hod = CentralOnly(logMcut=12.5, logM1=99.0, alpha=1.0, sigma=0.3)
    res = hm.galaxy_clustering(hod)
    assert res.f_s == 0.0
    assert res.f_c == 1.0
    # With no satellites these components are 0/0 -- undefined, not null. The
    # total is still exact, because each enters weighted by the same vanishing
    # density.
    for name in ("xi_1h_cs", "xi_1h_ss", "xi_2h_cs", "xi_2h_ss"):
        assert np.all(np.isnan(getattr(res, name))), name
    for name in ("P_1h_cs", "P_1h_ss", "P_2h_cs", "P_2h_ss"):
        assert np.all(np.isnan(getattr(res, name))), name
    assert np.all(np.isfinite(res.xi_gg))
    assert np.all(np.isfinite(res.P_gg))
    np.testing.assert_allclose(res.xi_gg, res.xi_2h_cc, rtol=1e-12)
    np.testing.assert_allclose(res.P_gg, res.P_2h_cc, rtol=1e-12)


def test_linear_bias_limit_large_r(cosmo):
    """At large r and centrals-only, xi_gg → b_g^2 * xi_mm(r)."""
    logM = np.linspace(12.0, 15.0, 20)
    M = 10.0 ** logM
    dn = 1e-2 * (M / 1e13) ** -1.0
    b = 1.0 + 0.3 * (logM - 13.0)
    r = np.logspace(-1, 2, 256)
    xi_mm = 30.0 * (r / 5.0) ** -1.8 * np.exp(-r / 30.0)
    xi_hh = (b[:, None, None] * b[None, :, None]) * xi_mm[None, None, :]

    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(cosmo=cosmo, z=0.0, logM=logM, dn_dlogM=dn, r=r,
                   xi_hh=xi_hh, profile=profile)

    class CentralOnly:
        def N_c(self_, lm):
            return (lm >= 13.0).astype(float)
        def N_s(self_, lm):
            return np.zeros_like(np.asarray(lm, dtype=float))
        def NcNs(self_, lm):
            return self_.N_s(lm)
        def NsNs_minus_1(self_, lm):
            return self_.N_s(lm) ** 2

    hod = CentralOnly()
    res = hm.galaxy_clustering(hod)

    Nc = hod.N_c(logM)
    n_c = np.trapezoid(dn * Nc, logM)
    bg = np.trapezoid(dn * Nc * b, logM) / n_c

    expected = bg ** 2 * xi_mm
    large_r_mask = (r > 5.0) & (r < 50.0)
    np.testing.assert_allclose(
        res.xi_gg[large_r_mask], expected[large_r_mask], rtol=0.05
    )


def test_halo_model_warns_on_nan_in_dn(small_inputs):
    bad = small_inputs.copy()
    dn = small_inputs["dn_dlogM"].copy()
    dn[2] = np.nan
    bad["dn_dlogM"] = dn
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    with pytest.warns(UserWarning, match="NaN"):
        HaloModel(profile=profile, **bad)


def test_halo_model_rejects_an_unrealizable_default_convention_hod(small_inputs):
    """Theory and mock must agree on which occupation models are valid.

    The default moments assume Poisson satellites and a central in every halo
    that hosts one, which no sampler can realize where 1 - exp(-N_s) > N_c.
    """
    from annyun.hod import HOD

    class SatellitesWithoutCentrals(HOD):
        def N_c(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 1e-3)

        def N_s(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 1.5)

    hm = HaloModel(profile=NFWProfile(), **small_inputs)
    with pytest.raises(ValueError, match="cannot realize"):
        hm.galaxy_clustering(SatellitesWithoutCentrals())
    # Number densities do not use the factorial moments, so they stay available.
    n_c, n_s, n_g = hm.number_densities(SatellitesWithoutCentrals())
    assert n_g == pytest.approx(n_c + n_s)


def test_halo_model_leaves_custom_moment_conventions_unchecked(small_inputs):
    """An HOD supplying its own factorial moments is not bound by that constraint."""
    from annyun.hod import HOD

    class SatelliteOnly(HOD):
        def N_c(self, logM):
            return np.zeros_like(np.asarray(logM, dtype=float))

        def N_s(self, logM):
            return np.ones_like(np.asarray(logM, dtype=float))

        def NcNs(self, logM):
            return np.zeros_like(np.asarray(logM, dtype=float))

        def NsNs_minus_1(self, logM):
            return np.ones_like(np.asarray(logM, dtype=float))

    hm = HaloModel(profile=NFWProfile(), **small_inputs)
    result = hm.galaxy_clustering(SatelliteOnly())
    assert result.n_c == 0.0
    assert result.n_s > 0.0


def test_mass_resolution_sensitivity_reports_a_coarsening_shift(small_inputs):
    """The point-grid analogue of BinnedHaloModel.coarsening_sensitivity."""
    from annyun.hod import ZhengHOD

    fine = dict(small_inputs)
    logM = np.linspace(11.5, 14.5, 21)
    b = 1.0 + 0.1 * np.arange(logM.size)
    a = (fine["r"] / 5.0) ** -1.5 * np.exp(-fine["r"] / 30.0)
    fine.update(
        logM=logM,
        dn_dlogM=1e-3 * 10.0 ** (-logM),
        xi_hh=(b[:, None, None] * b[None, :, None]) * a[None, None, :],
    )
    hm = HaloModel(profile=NFWProfile(), **fine)
    hod = ZhengHOD(logMcut=12.5, logM1=13.5, alpha=1.0, sigma=0.3)

    sensitivity = hm.mass_resolution_sensitivity(hod)
    assert sensitivity.convergence_claim is False
    assert sensitivity.coarse_logM.size == 11
    assert sensitivity.coarse_logM[0] == logM[0]
    assert sensitivity.coarse_logM[-1] == logM[-1]
    assert sensitivity.delta_xi_gg.shape == fine["r"].shape
    # A real diagnostic: coarsening a steep HMF times a steep HOD moves n_g.
    assert abs(sensitivity.delta_n_g) > 0.0


def test_mass_resolution_sensitivity_needs_enough_nodes(small_inputs):
    from annyun.hod import ZhengHOD

    hm = HaloModel(profile=NFWProfile(), **small_inputs)
    small = dict(small_inputs)
    logM = np.linspace(12.0, 14.0, 4)
    b = np.ones(logM.size)
    a = (small["r"] / 5.0) ** -1.5
    small.update(
        logM=logM,
        dn_dlogM=1e-3 * 10.0 ** (-logM),
        xi_hh=(b[:, None, None] * b[None, :, None]) * a[None, None, :],
    )
    coarse = HaloModel(profile=NFWProfile(), **small)
    with pytest.raises(ValueError, match="at least 5 mass nodes"):
        coarse.mass_resolution_sensitivity(
            ZhengHOD(logMcut=12.5, logM1=13.5, alpha=1.0, sigma=0.3)
        )


def test_transform_products_are_computed_lazily(small_inputs):
    """The N_M**2 Hankel transforms dominate construction; HOD-only paths
    never read them, so they should not be paid for up front."""
    from annyun.hod import ZhengHOD

    hm = HaloModel(profile=NFWProfile(), **small_inputs)
    for name in ("P_hh_transform_k", "P_hh_k", "lambda_ss_r", "lambda_ss_transform_r"):
        assert name not in hm.__dict__, f"{name} was computed eagerly"

    hm.number_densities(ZhengHOD(logMcut=12.5, logM1=13.5, alpha=1.0, sigma=0.3))
    assert "P_hh_k" not in hm.__dict__

    first = hm.P_hh_k
    assert "P_hh_k" in hm.__dict__
    assert hm.P_hh_k is first  # cached, not recomputed
    assert first.shape == (
        small_inputs["logM"].size,
        small_inputs["logM"].size,
        hm.k.size,
    )
    # Input validation still happens at construction, not on first access.
    bad = dict(small_inputs)
    bad["dn_dlogM"] = np.zeros(3)
    with pytest.raises(ValueError):
        HaloModel(profile=NFWProfile(), **bad)


def test_regrid_warns_when_the_requested_k_exceeds_the_paired_grid(small_inputs):
    from annyun.ft import paired_k_from_r
    from annyun.hod import ZhengHOD

    paired = paired_k_from_r(small_inputs["r"])
    wide = dict(small_inputs)
    wide["k"] = np.geomspace(paired[0] * 0.1, paired[-1] * 10.0, 24)
    hm = HaloModel(profile=NFWProfile(), **wide)
    with pytest.warns(UserWarning, match="clamped to its edge values|not extrapolated"):
        hm.galaxy_clustering(ZhengHOD(logMcut=12.5, logM1=13.5, alpha=1.0, sigma=0.3))


def test_provider_with_the_wrong_signature_is_named(small_inputs):
    """runtime_checkable Protocols only check that evaluate exists."""
    from annyun.velocity import TabulatedHaloPairMoments

    class WrongSignature:
        def evaluate(self, radii, masses):  # not (r=, logM=)
            raise AssertionError("should never be called")

    hm = HaloModel(profile=NFWProfile(), **small_inputs)
    with pytest.raises(TypeError, match="WrongSignature.evaluate cannot be called"):
        hm.galaxy_velocity_moments(
            ZhengHOD(logMcut=12.5, logM1=13.5, alpha=1.0, sigma=0.3),
            WrongSignature(),
            sigma_c_sq=np.zeros(small_inputs["logM"].size),
            sigma_s_sq=np.ones(small_inputs["logM"].size),
        )


def test_empty_sample_totals_stay_defined(small_inputs):
    """Every component is undefined; the totals are still exactly zero.

    With no galaxies at all each component is 0/0, but each also enters the
    total weighted by the same vanishing density, so the weight must be applied
    before the value is read.
    """
    from annyun.hod import HOD

    class Empty(HOD):
        def N_c(self, logM):
            return np.zeros_like(np.asarray(logM, dtype=float))

        def N_s(self, logM):
            return np.zeros_like(np.asarray(logM, dtype=float))

    hm = HaloModel(profile=NFWProfile(), **small_inputs)
    res = hm.galaxy_clustering(Empty())

    assert res.n_g == 0.0
    assert res.f_c == 0.0 and res.f_s == 0.0
    assert np.all(np.isnan(res.xi_2h_cc))
    np.testing.assert_array_equal(res.xi_gg, np.zeros_like(res.xi_gg))
    np.testing.assert_array_equal(res.P_gg, np.zeros_like(res.P_gg))
