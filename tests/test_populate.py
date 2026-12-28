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


# ---------------- one dispersion per halo (HaloDispersionVelocityBias) ----------------

def _moving_halos(n_halo, seed, lo=12.8, hi=14.6):
    rng = np.random.default_rng(seed)
    halos = {name: rng.uniform(0.0, 1024.0, n_halo) for name in ("x", "y", "z")}
    halos.update({name: rng.normal(0.0, 300.0, n_halo) for name in ("vx", "vy", "vz")})
    halos["Mtot"] = 10.0 ** np.linspace(lo, hi, n_halo)
    return halos


def _median_dispersion(log_mass):
    return 170.0 * 10.0 ** ((np.asarray(log_mass) - 13.0) / 3.0)


def test_populate_halo_dispersion_bias_does_not_move_the_galaxies(cosmo, profile, hod):
    from annyun.velocity import CallableGalaxyVelocityDispersions, HaloDispersionVelocityBias

    halos = _moving_halos(3_000, 5)
    fixed = CallableGalaxyVelocityDispersions(
        sigma_c_sq=lambda value: np.full_like(value, 30.0**2),
        sigma_s_sq=lambda value: np.full_like(value, 250.0**2),
    )
    per_halo = HaloDispersionVelocityBias(sigma_median=_median_dispersion, scatter=0.05)
    kwargs = dict(z=0.25, box_size=1024.0)
    a = populate_hod(halos, hod, profile, cosmo, rng=np.random.default_rng(7),
                     velocity_dispersions=fixed, **kwargs)
    b = populate_hod(halos, hod, profile, cosmo, rng=np.random.default_rng(7),
                     velocity_dispersions=per_halo, **kwargs)
    for key in ("x", "y", "z", "gtype", "host_idx"):
        np.testing.assert_array_equal(a[key], b[key])
    assert "sigma_h" not in a and b["sigma_h"].shape == b["x"].shape
    assert not np.array_equal(a["vx"], b["vx"])


def test_populate_halo_dispersion_bias_draws_one_dispersion_per_halo(cosmo, profile, hod):
    from annyun.velocity import HaloDispersionVelocityBias

    halos = _moving_halos(6_000, 11)
    scatter, alpha_c, alpha_s = 0.2, 0.3, 0.8
    bias = HaloDispersionVelocityBias(sigma_median=_median_dispersion, scatter=scatter,
                                      alpha_c=alpha_c, alpha_s=alpha_s)
    galaxies = populate_hod(halos, hod, profile, cosmo, z=0.25, box_size=1024.0,
                            rng=np.random.default_rng(3), velocity_dispersions=bias)
    host = galaxies["host_idx"]
    # the central and the satellites of a halo share its dispersion
    order = np.argsort(host, kind="stable")
    same_host = np.diff(host[order]) == 0
    assert same_host.sum() > 500
    np.testing.assert_array_equal(np.diff(galaxies["sigma_h"][order])[same_host], 0.0)
    # the drawn dispersions are lognormal about the median, with the given scatter
    log_ratio = np.log(galaxies["sigma_h"] / _median_dispersion(np.log10(halos["Mtot"][host])))
    first = np.r_[True, ~same_host]                      # one entry per occupied halo
    per_halo = log_ratio[order][first]
    assert abs(per_halo.mean()) < 0.02
    np.testing.assert_allclose(per_halo.std(), scatter, rtol=0.05)
    # residual velocities: alpha times the host's own dispersion, per component
    residual = np.column_stack([galaxies[name] for name in ("vx", "vy", "vz")]) - np.column_stack(
        [halos[name][host] for name in ("vx", "vy", "vz")])
    scaled = residual / galaxies["sigma_h"][:, None]
    for gtype, alpha in ((0, alpha_c), (1, alpha_s)):
        selected = galaxies["gtype"] == gtype
        assert np.count_nonzero(selected) > 1_000
        assert np.all(np.abs(scaled[selected].mean(axis=0)) < 0.1 * alpha)
        np.testing.assert_allclose(scaled[selected].var(axis=0), alpha**2, rtol=0.1)


def test_halo_dispersion_bias_means_and_validation(cosmo, profile, hod):
    from annyun.velocity import HaloDispersionVelocityBias

    masses = np.array([12.5, 13.0, 14.0])
    bias = HaloDispersionVelocityBias(sigma_median=_median_dispersion,
                                      scatter=lambda value: 0.05 + 0.0 * value,
                                      alpha_s=lambda value: 0.9 + 0.1 * (value - 13.5))
    assert bias.alpha_c == 0.14                                   # the defaults are 0.14 and 0.9
    mean_square = _median_dispersion(masses) ** 2 * np.exp(2 * 0.05**2)
    np.testing.assert_allclose(bias.mean_square_dispersion(logM=masses), mean_square)
    np.testing.assert_allclose(bias.fourth_moment_ratio(logM=masses), np.exp(4 * 0.05**2))
    evaluated = bias.evaluate(logM=masses)
    np.testing.assert_allclose(evaluated.sigma_c_sq, 0.14**2 * mean_square)
    np.testing.assert_allclose(evaluated.sigma_s_sq, (0.9 + 0.1 * (masses - 13.5)) ** 2 * mean_square)
    # without scatter every halo of a mass gets the median; repeated masses are allowed
    exact = HaloDispersionVelocityBias(sigma_median=_median_dispersion).sample(
        logM=np.array([13.0, 12.5, 13.0]), rng=np.random.default_rng(0))
    np.testing.assert_allclose(exact.sigma_h, _median_dispersion(np.array([13.0, 12.5, 13.0])))
    np.testing.assert_allclose(exact.sigma_s, 0.9 * exact.sigma_h)
    with pytest.raises(ValueError, match="alpha_s must be finite and non-negative"):
        HaloDispersionVelocityBias(sigma_median=_median_dispersion, alpha_s=-0.1)
    with pytest.raises(TypeError, match="function of logM"):
        HaloDispersionVelocityBias(sigma_median=170.0)
    with pytest.raises(ValueError, match="sigma_median must be positive"):
        HaloDispersionVelocityBias(sigma_median=lambda value: 0.0 * value).sample(
            logM=masses, rng=np.random.default_rng(0))
    empty = {name: np.zeros(0) for name in ("x", "y", "z", "vx", "vy", "vz", "Mtot")}
    out = populate_hod(empty, hod, profile, cosmo, z=0.25, box_size=1024.0,
                       rng=np.random.default_rng(0), velocity_dispersions=bias)
    assert out["sigma_h"].shape == (0,) and out["vx"].shape == (0,)


# ---------------- the satellites' dispersion against radius, and their own concentration ----------------

def test_populate_radial_shape_scales_each_satellite_and_nothing_else(cosmo, profile, hod):
    from annyun.jeans import jeans_shape_sq
    from annyun.velocity import HaloDispersionVelocityBias

    halos = _moving_halos(6_000, 21, lo=13.2, hi=14.8)
    flat = HaloDispersionVelocityBias(sigma_median=_median_dispersion, scatter=0.05)
    shaped = HaloDispersionVelocityBias(sigma_median=_median_dispersion, scatter=0.05, radial_shape="jeans")
    box = 1024.0
    kwargs = dict(z=0.25, box_size=box)
    a = populate_hod(halos, hod, profile, cosmo, rng=np.random.default_rng(8), velocity_dispersions=flat, **kwargs)
    b = populate_hod(halos, hod, profile, cosmo, rng=np.random.default_rng(8), velocity_dispersions=shaped, **kwargs)
    for key in ("x", "y", "z", "gtype", "host_idx", "sigma_h"):
        np.testing.assert_array_equal(a[key], b[key])
    central = a["gtype"] == 0
    for key in ("vx", "vy", "vz"):
        np.testing.assert_array_equal(a[key][central], b[key][central])
    # every satellite's own velocity is the earlier one times the Jeans shape at its place
    host = a["host_idx"][~central]
    c, R = profile.c_and_R(np.log10(halos["Mtot"]), 0.25, cosmo)
    offset = np.column_stack([a[k][~central] - halos[k][host] for k in ("x", "y", "z")])
    offset = (offset + 0.5 * box) % box - 0.5 * box             # across the periodic boundary
    x = np.linalg.norm(offset, axis=1) / R[host]
    assert x.max() <= 1.0 + 1e-9 and x.size > 10_000
    shape = np.sqrt(jeans_shape_sq(np.clip(x, 1e-6, 1.0), c[host]))
    for key in ("vx", "vy", "vz"):
        own_flat = a[key][~central] - halos[key][host]
        own_shaped = b[key][~central] - halos[key][host]
        np.testing.assert_allclose(own_shaped, own_flat * shape, rtol=1e-9, atol=1e-9)
    assert np.mean(shape**2) == pytest.approx(1.0, abs=0.01)     # the mean over a halo's satellites is unchanged
    with pytest.raises(ValueError, match='None or "jeans"'):
        HaloDispersionVelocityBias(sigma_median=_median_dispersion, radial_shape="isothermal")


def test_nfw_profile_with_its_own_satellite_concentration(cosmo, hod):
    from annyun.jeans import jeans_shape_sq
    from annyun.velocity import HaloDispersionVelocityBias

    log_mass = np.array([13.0, 14.0, 14.8])
    plain, wide = NFWProfile("duffy08", "200m"), NFWProfile("duffy08", "200m", concentration_bias=0.5)
    c, R = plain.c_and_R(log_mass, 0.25, cosmo)
    c_wide, R_wide = wide.c_and_R(log_mass, 0.25, cosmo)
    np.testing.assert_allclose(c_wide, 0.5 * c)
    np.testing.assert_array_equal(R_wide, R)
    np.testing.assert_array_equal(wide.host_c_and_R(log_mass, 0.25, cosmo)[0], c)
    with pytest.raises(ValueError, match="concentration_bias must be positive"):
        NFWProfile("duffy08", "200m", concentration_bias=0.0)
    # satellites sit farther out, and with the Jeans shape their velocities use the halo's own concentration
    halos = _moving_halos(4_000, 33, lo=13.6, hi=14.8)
    bias = HaloDispersionVelocityBias(sigma_median=_median_dispersion, radial_shape="jeans")
    box = 1024.0
    kwargs = dict(z=0.25, box_size=box, velocity_dispersions=bias)
    near = populate_hod(halos, hod, plain, cosmo, rng=np.random.default_rng(4), **kwargs)
    far = populate_hod(halos, hod, wide, cosmo, rng=np.random.default_rng(4), **kwargs)

    def scaled_radius(galaxies):
        satellite = galaxies["gtype"] == 1
        host = galaxies["host_idx"][satellite]
        offset = np.column_stack([galaxies[k][satellite] - halos[k][host] for k in ("x", "y", "z")])
        offset = (offset + 0.5 * box) % box - 0.5 * box
        radius = plain.c_and_R(np.log10(halos["Mtot"]), 0.25, cosmo)[1]
        return np.linalg.norm(offset, axis=1) / radius[host]

    assert np.mean(scaled_radius(far)) > 1.05 * np.mean(scaled_radius(near))
    # every satellite's own velocity: the one without the shape times the Jeans shape at its place, of tracers with half
    # the concentration (eta = 0.5) in a halo of the halo's own concentration
    flat = populate_hod(halos, hod, wide, cosmo, rng=np.random.default_rng(4), z=0.25, box_size=box,
                        velocity_dispersions=HaloDispersionVelocityBias(sigma_median=_median_dispersion))
    satellite = far["gtype"] == 1
    host = far["host_idx"][satellite]
    x = scaled_radius(far)
    assert x.size > 5_000 and x.max() <= 1.0 + 1e-9
    c_halo = plain.c_and_R(np.log10(halos["Mtot"]), 0.25, cosmo)[0]
    shape = np.sqrt(jeans_shape_sq(np.clip(x, 1e-6, 1.0), c_halo[host], 0.5))
    for key in ("vx", "vy", "vz"):
        own_flat = flat[key][satellite] - halos[key][host]
        own_shaped = far[key][satellite] - halos[key][host]
        np.testing.assert_allclose(own_shaped, own_flat * shape, rtol=1e-9, atol=1e-9)
    # the two wrong pairings (the satellites' concentration for the halo, with or without eta) differ by far more
    wrong = np.sqrt(jeans_shape_sq(np.clip(x, 1e-6, 1.0), wide.c_and_R(np.log10(halos["Mtot"]), 0.25, cosmo)[0][host], 1.0))
    assert np.max(np.abs(wrong / shape - 1.0)) > 0.05
    assert np.mean(shape**2) == pytest.approx(1.0, abs=0.01)     # unit mean square over these satellites too
    # a satellite concentration below one is outside the range of the radius sampler
    with pytest.raises(ValueError, match="below one"):
        populate_hod(halos, hod, NFWProfile("duffy08", "200m", concentration_bias=0.1), cosmo,
                     rng=np.random.default_rng(4), **kwargs)


def test_populate_base_scheme_reproduces_stored_numbers(cosmo, profile, hod):
    """The base scheme with a fixed seed against numbers stored from the commit that made the first catalogues.

    Guards the order and the number of the random draws: mock catalogues must stay reproducible.
    """
    from annyun.velocity import HaloDispersionVelocityBias

    bias = HaloDispersionVelocityBias(
        sigma_median=_median_dispersion,
        scatter=lambda value: 0.04 + 0.02 * (np.asarray(value) - 13.0),
        alpha_c=0.14,
        alpha_s=lambda value: 0.9 + 0.1 * (np.asarray(value) - 13.5),
    )
    galaxies = populate_hod(_moving_halos(500, 99), hod, profile, cosmo, z=0.25, box_size=1024.0,
                            rng=np.random.default_rng(20261207), velocity_dispersions=bias)
    index = np.array([0, 7, 100, 333, galaxies["x"].size - 1])
    assert galaxies["x"].size == 1355 and int((galaxies["gtype"] == 1).sum()) == 863
    np.testing.assert_array_equal(galaxies["host_idx"][index], [1, 9, 108, 341, 499])
    np.testing.assert_array_equal(galaxies["gtype"][index], [0, 0, 0, 0, 1])
    stored = {
        "x": ([578.653830947316, 624.6994002119036, 783.4791296348762, 979.6684267280566, 38.0639395021564],
              704844.0526186423),
        "vx": ([297.06088404534285, -407.88878980024805, 298.7186505918595, 464.78309028426423, -201.02956675692246],
               -35081.89335794562),
        "vz": ([-250.29129334227895, 157.42831668083406, -11.83832138982065, 239.7862589378057, -864.1118197812417],
               33918.43791779633),
        "sigma_h": ([137.50077233151893, 156.51240906643207, 197.7434462616689, 374.6526377303559, 579.3230742720076],
                    549643.5732876337),
    }
    for key, (values, total) in stored.items():
        np.testing.assert_allclose(galaxies[key][index], values, rtol=1e-11)
        np.testing.assert_allclose(np.sum(galaxies[key]), total, rtol=1e-10)


def test_populate_mass_dependent_bias_and_scatter(cosmo, profile, hod):
    from annyun.velocity import HaloDispersionVelocityBias

    halos = _moving_halos(8_000, 17, lo=13.0, hi=14.8)
    alpha_s = lambda value: 0.9 + 0.2 * (np.asarray(value) - 13.5)           # noqa: E731
    scatter = lambda value: 0.05 + 0.1 * (np.asarray(value) - 13.0)          # noqa: E731
    bias = HaloDispersionVelocityBias(sigma_median=_median_dispersion, scatter=scatter, alpha_c=0.2, alpha_s=alpha_s)
    galaxies = populate_hod(halos, hod, profile, cosmo, z=0.25, box_size=1024.0,
                            rng=np.random.default_rng(5), velocity_dispersions=bias)
    host = galaxies["host_idx"]
    log_mass = np.log10(halos["Mtot"][host])
    own = np.column_stack([galaxies[k] - halos[k][host] for k in ("vx", "vy", "vz")]) / galaxies["sigma_h"][:, None]
    satellite = galaxies["gtype"] == 1
    for lo, hi in ((13.0, 13.6), (13.6, 14.2), (14.2, 14.8)):
        use = satellite & (log_mass >= lo) & (log_mass < hi)
        assert use.sum() > 800
        np.testing.assert_allclose(np.mean(own[use] ** 2), np.mean(alpha_s(log_mass[use]) ** 2), rtol=0.06)
        # one dispersion per occupied halo: its log about the median has the scatter of that mass
        _, first = np.unique(host[use], return_index=True)
        ratio = np.log(galaxies["sigma_h"][use][first] / _median_dispersion(log_mass[use][first]))
        np.testing.assert_allclose(np.std(ratio / scatter(log_mass[use][first])), 1.0, rtol=0.1)


def test_a_model_of_one_variance_per_mass_can_refuse_a_radial_shape(cosmo, profile, hod):
    """The helper for models that have nothing for the shape. annyun's own models take it: tests/test_radial_shape.py."""
    from annyun.velocity import HaloDispersionVelocityBias, refuse_radial_shape

    shaped = HaloDispersionVelocityBias(sigma_median=_median_dispersion, radial_shape="jeans")
    refuse_radial_shape(HaloDispersionVelocityBias(sigma_median=_median_dispersion), "a model")
    refuse_radial_shape(object(), "a model")                      # providers without the attribute pass
    with pytest.raises(NotImplementedError, match="one velocity variance per mass"):
        refuse_radial_shape(shaped, "a model of one variance per mass")
