import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from annyun import HaloModel  # ensures the v0.1 imports still work
from annyun.populate import populate_hod
from annyun.profiles import NFWProfile
from annyun.hod import HOD, ZhengHOD
from annyun.velocity_moments import GaussianVelocityBias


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


def test_populate_velocity_bias_adds_host_bulk_and_residuals(cosmo, profile, hod):
    rng = np.random.default_rng(912)
    n_halo = 4_000
    log_mass = np.linspace(12.5, 14.5, n_halo)
    halos = {
        "x": rng.uniform(0.0, 1024.0, n_halo),
        "y": rng.uniform(0.0, 1024.0, n_halo),
        "z": rng.uniform(0.0, 1024.0, n_halo),
        "vx": rng.normal(0.0, 300.0, n_halo),
        "vy": rng.normal(0.0, 300.0, n_halo),
        "vz": rng.normal(0.0, 300.0, n_halo),
        "Mtot": 10.0**log_mass,
    }
    sigma_vir = 250.0
    alpha_c = 0.2
    alpha_s = 1.0
    velocity_bias = GaussianVelocityBias(
        sigma_vir=lambda value: np.full_like(value, sigma_vir),
        alpha_c=alpha_c,
        alpha_s=alpha_s,
    )
    galaxies = populate_hod(
        halos,
        hod,
        profile,
        cosmo,
        z=0.25,
        box_size=1024.0,
        rng=np.random.default_rng(49),
        velocity_dispersions=velocity_bias,
    )

    residual = np.column_stack(
        [galaxies[name] for name in ("vx", "vy", "vz")]
    ) - np.column_stack(
        [halos[name][galaxies["host_idx"]] for name in ("vx", "vy", "vz")]
    )
    for gtype, expected_sigma in ((0, alpha_c * sigma_vir), (1, alpha_s * sigma_vir)):
        selected = galaxies["gtype"] == gtype
        assert np.count_nonzero(selected) > 1_000
        assert np.all(np.abs(residual[selected].mean(axis=0)) < 0.12 * expected_sigma)
        np.testing.assert_allclose(
            residual[selected].var(axis=0),
            expected_sigma**2,
            rtol=0.12,
        )


def test_populate_zero_velocity_bias_follows_host_bulk(cosmo, profile, hod):
    halos = {
        "x": np.array([100.0, 200.0, 300.0]),
        "y": np.array([100.0, 200.0, 300.0]),
        "z": np.array([100.0, 200.0, 300.0]),
        "vx": np.array([10.0, 20.0, 30.0]),
        "vy": np.array([-10.0, -20.0, -30.0]),
        "vz": np.array([1.0, 2.0, 3.0]),
        "Mtot": np.array([1.0e13, 5.0e13, 1.0e14]),
    }
    galaxies = populate_hod(
        halos,
        hod,
        profile,
        cosmo,
        z=0.25,
        box_size=1024.0,
        rng=np.random.default_rng(42),
        velocity_dispersions=GaussianVelocityBias(
            sigma_vir=lambda value: np.full_like(value, 250.0),
            alpha_c=0.0,
            alpha_s=0.0,
        ),
    )
    for name in ("vx", "vy", "vz"):
        np.testing.assert_array_equal(
            galaxies[name],
            halos[name][galaxies["host_idx"]],
        )


def test_populate_velocity_bias_supports_one_unique_halo_mass(cosmo, profile):
    halos = {
        "x": np.array([100.0]),
        "y": np.array([100.0]),
        "z": np.array([100.0]),
        "vx": np.array([10.0]),
        "vy": np.array([20.0]),
        "vz": np.array([30.0]),
        "Mtot": np.array([1.0e14]),
    }
    galaxies = populate_hod(
        halos,
        ZhengHOD(logMcut=10.0, logM1=99.0, alpha=1.0, sigma=0.1),
        profile,
        cosmo,
        z=0.25,
        box_size=1024.0,
        rng=np.random.default_rng(42),
        velocity_dispersions=GaussianVelocityBias(
            sigma_vir=lambda value: np.full_like(value, 250.0),
            alpha_c=0.0,
            alpha_s=0.0,
        ),
    )
    assert galaxies["gtype"].tolist() == [0]
    np.testing.assert_array_equal(
        [galaxies["vx"][0], galaxies["vy"][0], galaxies["vz"][0]],
        [10.0, 20.0, 30.0],
    )


def test_populate_velocity_bias_requires_halo_velocities(cosmo, profile, hod):
    halos = {
        "x": np.array([100.0, 200.0]),
        "y": np.array([100.0, 200.0]),
        "z": np.array([100.0, 200.0]),
        "Mtot": np.array([1.0e13, 2.0e13]),
    }
    with pytest.raises(ValueError, match="requires halo vx, vy, and vz"):
        populate_hod(
            halos,
            hod,
            profile,
            cosmo,
            z=0.25,
            box_size=1024.0,
            rng=np.random.default_rng(42),
            velocity_dispersions=GaussianVelocityBias(
                sigma_vir=lambda value: np.full_like(value, 250.0),
            ),
        )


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


def test_populate_realizes_default_hod_moments(cosmo, profile):
    """Populate convention matches HOD defaults for Nc, Ns, NcNs, and NsNs-1."""
    rng = np.random.default_rng(123)
    n_halos = 80_000
    logM_all = rng.uniform(11.5, 14.5, size=n_halos)
    halos = {
        "x": rng.uniform(0, 1024, size=n_halos),
        "y": rng.uniform(0, 1024, size=n_halos),
        "z": rng.uniform(0, 1024, size=n_halos),
        "Mtot": 10.0 ** logM_all,
    }
    hod = ZhengHOD(logMcut=12.5, logM1=13.8, alpha=1.0, sigma=0.35, kappa=1.0)
    out = populate_hod(
        halos, hod, profile, cosmo, z=0.25,
        box_size=1024.0, rng=rng,
    )

    central = np.zeros(n_halos, dtype=float)
    central[out["host_idx"][out["gtype"] == 0]] = 1.0
    sat = np.bincount(
        out["host_idx"][out["gtype"] == 1],
        minlength=n_halos,
    ).astype(float)

    observed = {
        "N_c": central,
        "N_s": sat,
        "NcNs": central * sat,
        "NsNs_minus_1": sat * (sat - 1.0),
    }
    expected = {
        "N_c": hod.N_c(logM_all),
        "N_s": hod.N_s(logM_all),
        "NcNs": hod.NcNs(logM_all),
        "NsNs_minus_1": hod.NsNs_minus_1(logM_all),
    }
    for name, obs in observed.items():
        exp_mean = expected[name].mean()
        sem = obs.std(ddof=1) / np.sqrt(n_halos)
        assert abs(obs.mean() - exp_mean) < 5 * sem + 1e-4, (
            f"{name}: observed={obs.mean():.4g} expected={exp_mean:.4g} sem={sem:.2g}"
        )


def test_populate_satellite_hosts_have_centrals(cosmo, profile, hod):
    rng = np.random.default_rng(4)
    n_halos = 5_000
    logM_all = rng.uniform(12.0, 15.0, size=n_halos)
    halos = {
        "x": rng.uniform(0, 1024, size=n_halos),
        "y": rng.uniform(0, 1024, size=n_halos),
        "z": rng.uniform(0, 1024, size=n_halos),
        "Mtot": 10.0 ** logM_all,
    }
    out = populate_hod(
        halos, hod, profile, cosmo, z=0.25,
        box_size=1024.0, rng=rng,
    )
    central_hosts = set(out["host_idx"][out["gtype"] == 0])
    sat_hosts = set(out["host_idx"][out["gtype"] == 1])
    assert sat_hosts <= central_hosts


def test_populate_rejects_infeasible_moment_convention(cosmo, profile):
    class InfeasibleHOD(HOD):
        def N_c(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 0.1)

        def N_s(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 1.0)

    halos = {
        "x": np.array([0.0]),
        "y": np.array([0.0]),
        "z": np.array([0.0]),
        "Mtot": np.array([1e13]),
    }
    with pytest.raises(ValueError, match="cannot realize"):
        populate_hod(
            halos, InfeasibleHOD(), profile, cosmo, z=0.25,
            box_size=1024.0, rng=np.random.default_rng(0),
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


def test_populate_radial_profile_matches_nfw(cosmo, profile):
    """Histogram of satellite r/R_h matches analytic NFW PDF."""
    from annyun._nfw_sampler import _mu

    big_hod = ZhengHOD(logMcut=11.0, logM1=11.5, alpha=1.0, sigma=0.1)
    halos = {
        "x": np.array([500.0]),
        "y": np.array([500.0]),
        "z": np.array([500.0]),
        "Mtot": np.array([1e15]),
    }
    out = populate_hod(halos, big_hod, profile, cosmo, z=0.25,
                      box_size=1024.0, rng=np.random.default_rng(0))
    sats = out["gtype"] == 1
    dx = out["x"][sats] - 500.0
    dy = out["y"][sats] - 500.0
    dz = out["z"][sats] - 500.0
    r_sat = np.sqrt(dx * dx + dy * dy + dz * dz)
    assert r_sat.size > 1_000, f"only {r_sat.size} satellites; HOD too weak"

    c, R_h = profile.c_and_R(np.array([np.log10(1e15)]), 0.25, cosmo)
    c_val, R_h_val = float(c[0]), float(R_h[0])

    n_bins = 30
    y_edges = np.linspace(0.0, 1.0, n_bins + 1)
    obs, _ = np.histogram(r_sat / R_h_val, bins=y_edges)
    F_lo = _mu(y_edges[:-1] * c_val) / _mu(c_val)
    F_hi = _mu(y_edges[1:] * c_val) / _mu(c_val)
    expected = r_sat.size * (F_hi - F_lo)
    nonzero = expected > 0
    chi2 = np.sum((obs[nonzero] - expected[nonzero]) ** 2 / expected[nonzero])
    dof = nonzero.sum() - 1
    upper = dof + 3 * np.sqrt(2 * dof)
    assert chi2 < upper, (
        f"NFW radial chi2={chi2:.1f} > 3sigma upper {upper:.1f} (dof={dof})"
    )


def test_populate_isotropy(cosmo, profile):
    """Satellite directions on a unit sphere are isotropic."""
    big_hod = ZhengHOD(logMcut=11.0, logM1=11.5, alpha=1.0, sigma=0.1)
    halos = {
        "x": np.array([500.0]),
        "y": np.array([500.0]),
        "z": np.array([500.0]),
        "Mtot": np.array([1e15]),
    }
    out = populate_hod(halos, big_hod, profile, cosmo, z=0.25,
                      box_size=1024.0, rng=np.random.default_rng(0))
    sats = out["gtype"] == 1
    dx = out["x"][sats] - 500.0
    dy = out["y"][sats] - 500.0
    dz = out["z"][sats] - 500.0
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    nx, ny, nz = dx / r, dy / r, dz / r

    n_sat = r.size
    sigma_mean = 1.0 / np.sqrt(n_sat)
    assert abs(nx.mean()) < 5 * sigma_mean
    assert abs(ny.mean()) < 5 * sigma_mean
    assert abs(nz.mean()) < 5 * sigma_mean

    mu = nz
    phi = np.arctan2(ny, nx) + np.pi
    mu_edges = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
    phi_edges = np.linspace(0.0, 2.0 * np.pi, 5)
    counts, _, _ = np.histogram2d(mu, phi, bins=[mu_edges, phi_edges])
    expected = n_sat / 12.0
    chi2 = np.sum((counts.flatten() - expected) ** 2 / expected)
    dof = 11
    upper = dof + 5 * np.sqrt(2 * dof)
    assert chi2 < upper, f"isotropy chi2={chi2:.1f} > 5sigma upper {upper:.1f}"
