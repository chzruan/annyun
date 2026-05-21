import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from annyun.halo_model import HaloModel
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
