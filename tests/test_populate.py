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


def test_populate_mean_N_c_matches_hod(cosmo, profile, hod):
    """Mean central count per halo binned in logM matches hod.N_c."""
    rng = np.random.default_rng(0)
    n_halos = 20_000
    logM_all = rng.uniform(11.0, 15.0, size=n_halos)
    halos = {
        "x": rng.uniform(0, 1024, size=n_halos),
        "y": rng.uniform(0, 1024, size=n_halos),
        "z": rng.uniform(0, 1024, size=n_halos),
        "Mtot": 10.0 ** logM_all,
    }
    out = populate_hod(halos, hod, profile, cosmo, z=0.25,
                      box_size=1024.0, rng=rng)
    central_hosts = out["host_idx"][out["gtype"] == 0]
    nc_per_halo = np.zeros(n_halos, dtype=int)
    nc_per_halo[central_hosts] += 1

    bin_edges = np.linspace(11.0, 15.0, 16)
    bin_idx = np.digitize(logM_all, bin_edges) - 1
    for b in range(15):
        sel = bin_idx == b
        n_in_bin = sel.sum()
        if n_in_bin < 50:
            continue
        emp = nc_per_halo[sel].mean()
        bin_center = 0.5 * (bin_edges[b] + bin_edges[b + 1])
        expected = hod.N_c(np.array([bin_center]))[0]
        sem = np.sqrt(expected * (1 - expected) / n_in_bin) + 1e-12
        assert abs(emp - expected) < 3 * sem, (
            f"bin {b} center={bin_center:.2f}: emp={emp:.3f} expected={expected:.3f} sem={sem:.3f}"
        )


def test_populate_mean_N_s_matches_hod(cosmo, profile, hod):
    """Mean satellite count per halo binned in logM matches hod.N_s."""
    rng = np.random.default_rng(1)
    n_halos = 20_000
    logM_all = rng.uniform(11.0, 15.0, size=n_halos)
    halos = {
        "x": rng.uniform(0, 1024, size=n_halos),
        "y": rng.uniform(0, 1024, size=n_halos),
        "z": rng.uniform(0, 1024, size=n_halos),
        "Mtot": 10.0 ** logM_all,
    }
    out = populate_hod(halos, hod, profile, cosmo, z=0.25,
                      box_size=1024.0, rng=rng)
    sat_hosts = out["host_idx"][out["gtype"] == 1]
    ns_per_halo = np.bincount(sat_hosts, minlength=n_halos)

    bin_edges = np.linspace(11.0, 15.0, 16)
    bin_idx = np.digitize(logM_all, bin_edges) - 1
    for b in range(15):
        sel = bin_idx == b
        n_in_bin = sel.sum()
        if n_in_bin < 50:
            continue
        emp = ns_per_halo[sel].mean()
        bin_center = 0.5 * (bin_edges[b] + bin_edges[b + 1])
        # Use the true per-halo N_s mean (not bin-centre approximation) so
        # that convexity bias from N_s's power-law shape doesn't cause spurious
        # failures in wide bins at high mass.
        expected = hod.N_s(logM_all[sel]).mean()
        # Skip transition bins where expected N_s ≈ 0 (near the M_min cut-off)
        # because a handful of halos at the bin's upper edge dominate and the
        # Poisson SEM is ill-defined.
        if expected < 0.01:
            continue
        sem = np.sqrt(max(expected, 1e-6) / n_in_bin)
        assert abs(emp - expected) < 3 * sem, (
            f"bin {b} center={bin_center:.2f}: emp={emp:.3f} expected={expected:.3f} sem={sem:.3f}"
        )


def test_populate_centrals_only_high_M_limit(cosmo, profile):
    """At very high mass with σ→0, every halo gets a central."""
    centrals_only = ZhengHOD(logMcut=10.0, logM1=99.0, alpha=1.0, sigma=0.01)
    halos = {
        "x": np.array([100.0, 500.0, 900.0]),
        "y": np.array([100.0, 500.0, 900.0]),
        "z": np.array([100.0, 500.0, 900.0]),
        "Mtot": np.array([1e15, 1e15, 1e15]),
    }
    out = populate_hod(halos, centrals_only, profile, cosmo, z=0.25,
                      box_size=1024.0, rng=np.random.default_rng(0))
    assert (out["gtype"] == 0).sum() == 3
    assert (out["gtype"] == 1).sum() == 0
