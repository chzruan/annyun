import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from annyun import HaloModel  # ensures the v0.1 imports still work
from annyun.populate import populate_hod
from annyun.profiles import NFWProfile
from annyun.hod import ZhengHOD


@pytest.fixture
def cosmo():
    return FlatLambdaCDM(H0=67.74, Om0=0.3089)


@pytest.fixture
def profile():
    return NFWProfile(c_model="duffy08", halo_def="200m")


@pytest.fixture
def hod():
    return ZhengHOD(logMcut=12.5, logM1=13.7, alpha=1.0, sigma=0.3, kappa=1.0)


def test_populate_empty_halos(cosmo, profile, hod):
    halos = {
        "x": np.zeros(0),
        "y": np.zeros(0),
        "z": np.zeros(0),
        "Mtot": np.zeros(0),
    }
    out = populate_hod(halos, hod, profile, cosmo, z=0.25,
                      box_size=1024.0, rng=np.random.default_rng(0))
    assert set(out.keys()) >= {"x", "y", "z", "gtype", "host_idx"}
    for k in ("x", "y", "z"):
        assert out[k].shape == (0,)
    assert out["gtype"].dtype == np.int8
    assert out["host_idx"].dtype == np.int64


def test_populate_deterministic_with_seed(cosmo, profile, hod):
    rng_state = lambda: np.random.default_rng(42)
    halos = {
        "x": np.array([100.0, 200.0, 300.0]),
        "y": np.array([100.0, 200.0, 300.0]),
        "z": np.array([100.0, 200.0, 300.0]),
        "Mtot": np.array([1e13, 5e13, 1e14]),
    }
    a = populate_hod(halos, hod, profile, cosmo, z=0.25,
                    box_size=1024.0, rng=rng_state())
    b = populate_hod(halos, hod, profile, cosmo, z=0.25,
                    box_size=1024.0, rng=rng_state())
    for k in ("x", "y", "z", "gtype", "host_idx"):
        np.testing.assert_array_equal(a[k], b[k])


def test_populate_periodic_wrap(cosmo, profile, hod):
    """Satellites near the box edge must wrap into [0, box_size)."""
    halos = {
        "x": np.array([0.0]),
        "y": np.array([0.0]),
        "z": np.array([0.0]),
        "Mtot": np.array([5e14]),
    }
    strong_hod = ZhengHOD(logMcut=11.0, logM1=12.5, alpha=1.0, sigma=0.1)
    out = populate_hod(halos, strong_hod, profile, cosmo, z=0.25,
                      box_size=1024.0, rng=np.random.default_rng(0))
    for k in ("x", "y", "z"):
        assert np.all(out[k] >= 0.0)
        assert np.all(out[k] < 1024.0)
    assert out["x"].size >= 1
