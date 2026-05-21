import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from annyun.concentration import ludlow, duffy08


@pytest.fixture
def cosmo():
    return FlatLambdaCDM(H0=70, Om0=0.3)


def test_duffy08_200m_value_at_z0(cosmo):
    M = 2e12
    c = duffy08(M, z=0.0, cosmo=cosmo, halo_def="200m")
    assert c == pytest.approx(10.14, rel=1e-6)


def test_duffy08_z_dependence(cosmo):
    M = 2e12
    c0 = duffy08(M, z=0.0, cosmo=cosmo, halo_def="200m")
    c1 = duffy08(M, z=1.0, cosmo=cosmo, halo_def="200m")
    assert c1 / c0 == pytest.approx(2.0 ** (-1.01), rel=1e-6)


def test_duffy08_array(cosmo):
    M = np.array([1e12, 1e13, 1e14])
    c = duffy08(M, z=0.5, cosmo=cosmo, halo_def="200c")
    assert c.shape == (3,)
    assert c[0] > c[1] > c[2]


def test_duffy08_unknown_def_raises(cosmo):
    with pytest.raises(ValueError, match="halo_def"):
        duffy08(1e13, z=0.0, cosmo=cosmo, halo_def="500c")


def test_ludlow_returns_positive(cosmo):
    M = np.logspace(11, 15, 20)
    c = ludlow(M, z=0.0, cosmo=cosmo)
    assert c.shape == (20,)
    assert np.all(c > 0)


def test_ludlow_monotone_decreasing_in_mass(cosmo):
    M = np.logspace(11, 15, 50)
    c = ludlow(M, z=0.0, cosmo=cosmo)
    assert np.all(np.diff(c) < 0)


def test_ludlow_decreases_with_redshift(cosmo):
    M = 1e13
    c0 = ludlow(M, z=0.0, cosmo=cosmo)
    c1 = ludlow(M, z=1.0, cosmo=cosmo)
    assert c1 < c0
