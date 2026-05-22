import numpy as np
import pytest

halocat = pytest.importorskip("halocat")
pytestmark = pytest.mark.slow  # first run triggers expensive xi_hh measurement


def test_ingredients_basic_shapes():
    """Load HMF + xi_hh for LCDM/imodel=0/z=0.25 ibox=1; check shapes and symmetry."""
    from annyun._consistency import annyun_ingredients_from_halocat

    out = annyun_ingredients_from_halocat(
        gravity="LCDM",
        redshift=0.25,
        imodel=0,
        iboxes=[1],
    )
    assert set(out.keys()) >= {"logM", "dn_dlogM", "r", "xi_hh"}
    N_M = out["logM"].size
    N_r = out["r"].size
    assert out["dn_dlogM"].shape == (N_M,)
    assert out["xi_hh"].shape == (N_M, N_M, N_r)
    # Symmetrized to machine precision
    np.testing.assert_allclose(out["xi_hh"], out["xi_hh"].transpose(1, 0, 2),
                                rtol=0, atol=1e-12)


def test_ingredients_can_feed_HaloModel():
    """Loaded ingredients must construct a HaloModel without errors."""
    from astropy.cosmology import FlatLambdaCDM
    from annyun import HaloModel, NFWProfile
    from annyun._consistency import annyun_ingredients_from_halocat

    ingr = annyun_ingredients_from_halocat(
        gravity="LCDM", redshift=0.25, imodel=0, iboxes=[1],
    )
    cosmo = FlatLambdaCDM(H0=67.74, Om0=0.3089)
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(
        cosmo=cosmo, z=0.25, profile=profile,
        logM=ingr["logM"], dn_dlogM=ingr["dn_dlogM"],
        r=ingr["r"], xi_hh=ingr["xi_hh"],
    )
    assert hm.P_hh_k.shape == (ingr["logM"].size, ingr["logM"].size, hm.k.size)
