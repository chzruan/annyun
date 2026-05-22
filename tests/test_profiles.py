import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from annyun.profiles import Profile, NFWProfile


@pytest.fixture
def cosmo():
    return FlatLambdaCDM(H0=70, Om0=0.3)


def test_profile_is_abc():
    with pytest.raises(TypeError):
        Profile()


def test_nfw_c_and_R_arrays(cosmo):
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.linspace(11, 15, 20)
    c, R = p.c_and_R(logM, z=0.0, cosmo=cosmo)
    assert c.shape == R.shape == (20,)
    assert np.all(c > 0) and np.all(R > 0)


def test_nfw_u_r_shape(cosmo):
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([12.0, 13.0, 14.0])
    r = np.logspace(-2, 0.5, 30)
    u = p.u_r(r, logM, z=0.0, cosmo=cosmo)
    assert u.shape == (3, 30)


def test_nfw_u_r_zero_outside_R_h(cosmo):
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([12.0])
    c, R = p.c_and_R(logM, z=0.0, cosmo=cosmo)
    r = np.array([R[0] * 0.5, R[0] * 2.0])
    u = p.u_r(r, logM, z=0.0, cosmo=cosmo)
    assert u[0, 0] > 0
    assert u[0, 1] == 0.0


def test_nfw_u_r_normalized(cosmo):
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([13.0])
    c, R = p.c_and_R(logM, z=0.0, cosmo=cosmo)
    r = np.linspace(1e-4 * R[0], R[0], 10_000)
    u = p.u_r(r, logM, z=0.0, cosmo=cosmo)[0]
    integral = np.trapezoid(4 * np.pi * r ** 2 * u, r)
    assert integral == pytest.approx(1.0, rel=5e-3)


def test_nfw_u_k_low_k_limit(cosmo):
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([13.0])
    k = np.array([1e-5])
    uk = p.u_k(k, logM, z=0.0, cosmo=cosmo)
    assert uk.shape == (1, 1)
    assert uk[0, 0] == pytest.approx(1.0, rel=1e-4)


def test_nfw_u_k_matches_numerical_FT(cosmo):
    from scipy.special import spherical_jn
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([13.0])
    c, R = p.c_and_R(logM, z=0.0, cosmo=cosmo)
    R_h = R[0]
    k_test = np.array([0.1, 1.0, 5.0])
    r = np.linspace(1e-4 * R_h, R_h, 50_000)
    u = p.u_r(r, logM, z=0.0, cosmo=cosmo)[0]
    uk_analytic = p.u_k(k_test, logM, z=0.0, cosmo=cosmo)[0]
    uk_num = np.array([
        np.trapezoid(4 * np.pi * r ** 2 * u * spherical_jn(0, kk * r), r)
        for kk in k_test
    ])
    np.testing.assert_allclose(uk_analytic, uk_num, rtol=1e-2)


def test_nfw_u_k_decreasing_at_high_k(cosmo):
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([13.0])
    k = np.logspace(-2, 2, 50)
    uk = p.u_k(k, logM, z=0.0, cosmo=cosmo)[0]
    assert uk[0] == pytest.approx(1.0, rel=1e-2)
    assert uk[-1] < 0.05
