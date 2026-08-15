import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from annyun.cosmology import RHO_CRIT_0, rho_mean_comoving, rho_crit_comoving, halo_radius


@pytest.fixture
def cosmo():
    return FlatLambdaCDM(H0=70, Om0=0.3)


def test_rho_crit_constant():
    assert RHO_CRIT_0 == pytest.approx(2.77536627e11, rel=1e-6)


def test_rho_mean_comoving_is_z_independent(cosmo):
    a = rho_mean_comoving(cosmo, z=0.0)
    b = rho_mean_comoving(cosmo, z=1.5)
    assert a == pytest.approx(b, rel=1e-12)
    assert a == pytest.approx(0.3 * RHO_CRIT_0, rel=1e-6)


def test_halo_radius_200m_scales_as_M_one_third(cosmo):
    M = np.array([1e12, 1e13, 1e14])
    R = halo_radius(M, z=0.0, cosmo=cosmo, halo_def="200m")
    assert R[1] / R[0] == pytest.approx(10 ** (1 / 3), rel=1e-10)
    assert R[2] / R[1] == pytest.approx(10 ** (1 / 3), rel=1e-10)


def test_halo_radius_200m_value(cosmo):
    M = 1e13
    expected = (3 * M / (4 * np.pi * 200 * 0.3 * RHO_CRIT_0)) ** (1 / 3)
    R = halo_radius(M, z=0.0, cosmo=cosmo, halo_def="200m")
    assert R == pytest.approx(expected, rel=1e-10)


def test_halo_radius_200c_vs_200m_at_z0(cosmo):
    R_m = halo_radius(1e13, z=0.0, cosmo=cosmo, halo_def="200m")
    R_c = halo_radius(1e13, z=0.0, cosmo=cosmo, halo_def="200c")
    assert R_c / R_m == pytest.approx(0.3 ** (1 / 3), rel=1e-10)


def test_halo_radius_vir_z0_bryan_norman(cosmo):
    delta_vir = 18 * np.pi ** 2 + 82 * (-0.7) - 39 * (0.7) ** 2
    M = 1e13
    expected = (3 * M / (4 * np.pi * delta_vir * RHO_CRIT_0)) ** (1 / 3)
    R = halo_radius(M, z=0.0, cosmo=cosmo, halo_def="vir")
    assert R == pytest.approx(expected, rel=1e-6)


def test_halo_radius_unknown_def_raises(cosmo):
    with pytest.raises(ValueError, match="halo_def"):
        halo_radius(1e13, z=0.0, cosmo=cosmo, halo_def="500c")


# --------------------------------------------------------------------- #
# the flat matter + Lambda assumption is checked, not assumed
# --------------------------------------------------------------------- #

def test_validate_flat_lcdm_accepts_the_assumed_model(cosmo):
    from annyun.cosmology import validate_flat_lcdm

    validate_flat_lcdm(cosmo)


@pytest.mark.parametrize(
    "name, build",
    [
        (
            "radiation",
            lambda: FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=2.725),
        ),
        (
            "curvature",
            lambda: __import__("astropy.cosmology", fromlist=["LambdaCDM"]).LambdaCDM(
                H0=70, Om0=0.3, Ode0=0.6
            ),
        ),
        (
            "evolving dark energy",
            lambda: __import__("astropy.cosmology", fromlist=["w0waCDM"]).w0waCDM(
                H0=70, Om0=0.3, Ode0=0.7, w0=-0.9, wa=0.1
            ),
        ),
    ],
)
def test_validate_flat_lcdm_rejects_a_mismatched_ez(name, build):
    """Comparing against the object's own efunc catches every way it can differ.

    Enumerating attributes would have to anticipate each of these; comparing
    E(z) does not.
    """
    from annyun.cosmology import validate_flat_lcdm

    with pytest.raises(ValueError, match="does not match the flat matter"):
        validate_flat_lcdm(build())


def test_validate_flat_lcdm_accepts_an_object_without_efunc():
    """A duck-typed cosmology carrying only Om0 has nothing to disagree with."""
    from annyun.cosmology import validate_flat_lcdm

    class OnlyOm0:
        Om0 = 0.3

    validate_flat_lcdm(OnlyOm0())


def test_halo_model_rejects_a_mismatched_cosmology(cosmo):
    from astropy.cosmology import LambdaCDM
    from annyun.halo_model import HaloModel
    from annyun.profiles import NFWProfile

    logM = np.linspace(12.0, 14.0, 4)
    r = np.logspace(-1.0, 1.0, 16)
    xi = np.zeros((logM.size, logM.size, r.size))
    with pytest.raises(ValueError, match="does not match the flat matter"):
        HaloModel(
            cosmo=LambdaCDM(H0=70, Om0=0.3, Ode0=0.6),
            z=0.0,
            logM=logM,
            dn_dlogM=np.ones(logM.size),
            r=r,
            xi_hh=xi,
            profile=NFWProfile(),
        )
