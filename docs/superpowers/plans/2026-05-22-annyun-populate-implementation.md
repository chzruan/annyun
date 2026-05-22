# annyun v0.2 (populate + consistency) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `populate_hod` (mock galaxy catalogues from a halo catalogue + HOD), plus a consistency pipeline that compares the mock ξ_gg from `populate_hod` against annyun's theory ξ_gg for the same HOD on the LCDM imodel=0 fiducial halocat at z=0.25.

**Architecture:** Two new public functions in `annyun.populate` — `populate_hod` (no halocat/pycorr deps; unit-testable in isolation) and `annyun_ingredients_from_halocat` (loader convenience). A `run_consistency` pipeline in `annyun._consistency` glues halocat I/O + populate + pycorr 2PCF + comparison. NFW satellite radii drawn via a vectorized analytic-inverse-CDF Newton solver in `annyun._nfw_sampler`.

**Tech Stack:** numpy, scipy, astropy, mcfit (already in core); pycorr 1.0.0, halocat (added as optional `[populate]` extra).

**Environment:** all `python` / `pip` invocations go through `micromamba run -n cosemu …`.

**Spec:** `docs/superpowers/specs/2026-05-22-annyun-populate-design.md`.

---

## File map

| Path | Purpose |
|---|---|
| `pyproject.toml` | add `[project.optional-dependencies.populate]` extra |
| `src/annyun/_nfw_sampler.py` | private: vectorized inverse-CDF NFW radial sampler |
| `src/annyun/populate.py` | public: `populate_hod`. No halocat/pycorr deps. |
| `src/annyun/_consistency.py` | `annyun_ingredients_from_halocat` + `run_consistency`. Depends on halocat + pycorr. |
| `src/annyun/__init__.py` | re-export `populate_hod`, `annyun_ingredients_from_halocat` |
| `tests/test_nfw_sampler.py` | unit, fast |
| `tests/test_populate.py` | unit, fast (no halocat/pycorr) |
| `tests/test_populate_integration.py` | slow integration; `importorskip("halocat")`, `importorskip("pycorr")` |
| `examples/mock_vs_theory.ipynb` | end-to-end comparison notebook |
| `scripts/run_consistency.py` | CLI batch wrapper |

Decision noted in plan that differs from the spec layout: spec listed only `populate.py` and `_nfw_sampler.py`. We split `populate.py` into two files — `populate.py` (core, dependency-free) and `_consistency.py` (halocat/pycorr-dependent) — to keep `populate.py` cleanly unit-testable without halocat installed.

---

## Task 1: Project scaffolding for v0.2

**Files:**
- Modify: `pyproject.toml`
- Create: `src/annyun/_nfw_sampler.py` (stub)
- Create: `src/annyun/populate.py` (stub)
- Create: `src/annyun/_consistency.py` (stub)
- Create: `examples/` and `scripts/` directories if missing

- [ ] **Step 1: Verify env has pycorr + halocat**

Run:
```bash
micromamba run -n cosemu python -c "import pycorr, halocat; print('pycorr', pycorr.__version__); print('halocat ok from', halocat.__file__)"
```
Expected: `pycorr 1.0.0` and `halocat ok from /cosma8/data/dp203/dc-ruan1/halocat/halocat/__init__.py`.

- [ ] **Step 2: Add optional `[populate]` extra to `pyproject.toml`**

Find:
```toml
[project.optional-dependencies]
test = ["pytest"]
notebook = ["matplotlib", "jupyter"]
```

Replace with:
```toml
[project.optional-dependencies]
test = ["pytest"]
notebook = ["matplotlib", "jupyter"]
populate = ["pycorr", "halocat"]
```

Then add a pytest marker registration at the bottom of `[tool.pytest.ini_options]` so the `slow` mark doesn't warn:

Find:
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

Replace with:
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q -m 'not slow'"
markers = ["slow: integration tests that load halocat data and run pycorr (deselected by default)"]
```

This way `pytest` runs only the fast suite by default, and `pytest -m slow` runs the integration test.

- [ ] **Step 3: Create stub files**

Create `src/annyun/_nfw_sampler.py`:

```python
"""Vectorized NFW radial sampler via analytic inverse CDF.

Used by `populate_hod` to draw satellite radii from the NFW profile.
"""
```

Create `src/annyun/populate.py`:

```python
"""HOD-populate: build a mock galaxy catalogue from a halo catalogue.

Core function lives here with no halocat / pycorr dependency. The
loader-and-pipeline glue lives in `annyun._consistency`.
"""
```

Create `src/annyun/_consistency.py`:

```python
"""Mock-vs-theory consistency pipeline.

Depends on halocat (catalogue + property loaders) and pycorr (2PCF
measurement). Import lazily so `import annyun.populate` does not pull
these in.
"""
```

- [ ] **Step 4: Create `examples/` and `scripts/` if missing**

```bash
mkdir -p examples scripts
```

- [ ] **Step 5: Confirm fast tests still pass**

```bash
micromamba run -n cosemu pytest -q
```
Expected: 57 passed, no warnings about unknown marks.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/annyun/_nfw_sampler.py src/annyun/populate.py src/annyun/_consistency.py
git commit -m "scaffold: v0.2 populate submodule + [populate] extra"
```

---

## Task 2: `_nfw_sampler.py` — vectorized inverse-CDF NFW radial sampler

**Files:**
- Create: `src/annyun/_nfw_sampler.py` (implement; was a stub in Task 1)
- Create: `tests/test_nfw_sampler.py`

**Math reference.** NFW CDF: `F(r|c) = μ(r/r_s) / μ(c)` with `μ(x) = ln(1+x) − x/(1+x)`. Inverse: given `u ~ U(0,1)`, solve `μ(x) = u·μ(c)` for `x ∈ [0, c]`, then `r = x · R_h / c`. Newton step: `x ← x − (μ(x) − target) / μ'(x)`, `μ'(x) = x / (1+x)²`. Initial guess `x₀ = c · u^(1/3)`.

- [ ] **Step 1: Write failing tests**

`tests/test_nfw_sampler.py`:

```python
import numpy as np
import pytest

from annyun._nfw_sampler import sample_nfw_radius, _mu


def test_mu_endpoints():
    assert _mu(0.0) == pytest.approx(0.0)
    # μ(c=5) = ln(6) - 5/6
    assert _mu(5.0) == pytest.approx(np.log(6.0) - 5.0 / 6.0, rel=1e-12)


def test_inverse_cdf_endpoint_u0_is_zero():
    """u=0 must give r=0 exactly (independent of c, R_h)."""
    c = np.array([5.0, 5.0, 5.0])
    R_h = np.array([1.0, 2.0, 3.0])
    u = np.zeros(3)
    r = sample_nfw_radius(u, c, R_h)
    np.testing.assert_array_equal(r, np.zeros(3))


def test_inverse_cdf_endpoint_u1_is_R_h():
    """u=1 must give r=R_h exactly (independent of c)."""
    c = np.array([1.0, 5.0, 30.0])
    R_h = np.array([1.0, 2.0, 3.0])
    u = np.ones(3)
    r = sample_nfw_radius(u, c, R_h)
    np.testing.assert_allclose(r, R_h, rtol=1e-12)


def test_newton_converges_for_wide_c_range():
    """For c ∈ {1, 3, 10, 30, 100}, residual must be < 1e-10 after default iters."""
    rng = np.random.default_rng(0)
    for c_val in [1.0, 3.0, 10.0, 30.0, 100.0]:
        n = 1000
        u = rng.uniform(size=n)
        c = np.full(n, c_val)
        R_h = np.ones(n)
        r = sample_nfw_radius(u, c, R_h)
        # back-check: μ(r·c/R_h) / μ(c) should equal u
        x = r * c / R_h
        residual = np.abs(_mu(x) - u * _mu(c)) / _mu(c)
        assert residual.max() < 1e-10, (
            f"c={c_val}: max relative residual {residual.max():.2e}"
        )


def test_inverse_cdf_distribution_matches_nfw_pdf():
    """Chi-square fit of histogram(r/R_h) against analytic NFW PDF for c=5."""
    rng = np.random.default_rng(0)
    n = 200_000
    c_val = 5.0
    u = rng.uniform(size=n)
    c = np.full(n, c_val)
    R_h = np.ones(n)
    r = sample_nfw_radius(u, c, R_h)

    # Bin in y = r/R_h ∈ (0, 1]; expected counts from F_y(y_hi) - F_y(y_lo).
    n_bins = 30
    y_edges = np.linspace(0.0, 1.0, n_bins + 1)
    obs, _ = np.histogram(r / R_h[0], bins=y_edges)

    # F_y(y) = F_x(y·c) = μ(y·c) / μ(c)
    F_lo = _mu(y_edges[:-1] * c_val) / _mu(c_val)
    F_hi = _mu(y_edges[1:] * c_val) / _mu(c_val)
    expected = n * (F_hi - F_lo)

    chi2 = np.sum((obs - expected) ** 2 / expected)
    dof = n_bins - 1
    # 3σ upper bound: chi2 < dof + 3*sqrt(2*dof) (Wilson-Hilferty would be tighter)
    upper = dof + 3 * np.sqrt(2 * dof)
    assert chi2 < upper, f"chi2={chi2:.1f} > 3sigma upper {upper:.1f} (dof={dof})"
```

- [ ] **Step 2: Run tests, confirm failure**

```bash
micromamba run -n cosemu pytest tests/test_nfw_sampler.py -v
```
Expected: ImportError on `annyun._nfw_sampler.sample_nfw_radius`.

- [ ] **Step 3: Implement `src/annyun/_nfw_sampler.py`**

```python
"""Vectorized NFW radial sampler via analytic inverse CDF.

Used by `populate_hod` to draw satellite radii from the NFW profile.
"""

import numpy as np


def _mu(x):
    """NFW mass profile: μ(x) = ln(1+x) − x/(1+x). x must be ≥ 0."""
    x = np.asarray(x, dtype=float)
    return np.log1p(x) - x / (1.0 + x)


def _mu_prime(x):
    """Derivative dμ/dx = x / (1+x)^2."""
    return x / (1.0 + x) ** 2


def sample_nfw_radius(u, c, R_h, n_iters=10, tol=1e-12):
    """Draw NFW radii given U(0,1) variates and per-sample (c, R_h).

    Parameters
    ----------
    u   : (N,) array of uniform variates in [0, 1].
    c   : (N,) array of per-sample concentrations.
    R_h : (N,) array of per-sample halo radii.

    Returns
    -------
    r   : (N,) array of radii, satisfying 0 ≤ r ≤ R_h elementwise.

    Notes
    -----
    Solves μ(x) = u·μ(c) on x ∈ [0, c] via Newton iteration, then
    r = x · R_h / c. Endpoints u=0 and u=1 are enforced exactly.
    """
    u = np.asarray(u, dtype=float)
    c = np.asarray(c, dtype=float)
    R_h = np.asarray(R_h, dtype=float)

    target = u * _mu(c)

    # Initial guess: uniform-density limit x ≈ c · u^(1/3).
    x = c * np.cbrt(u)

    # Mask u==0 and u==1 — Newton can fail at exact endpoints; we set them after.
    interior = (u > 0.0) & (u < 1.0)

    for _ in range(n_iters):
        diff = _mu(x) - target
        dx = diff / np.where(_mu_prime(x) > 0, _mu_prime(x), 1.0)
        # Only step on interior points; keep x bounded ≥ 0
        x = np.where(interior, np.maximum(x - dx, 1e-300), x)
        if np.all(np.abs(diff) < tol * np.maximum(_mu(c), 1e-300)):
            break

    # Enforce endpoints exactly.
    x = np.where(u <= 0.0, 0.0, x)
    x = np.where(u >= 1.0, c, x)

    return x * R_h / c
```

- [ ] **Step 4: Run tests, confirm pass**

```bash
micromamba run -n cosemu pytest tests/test_nfw_sampler.py -v
```
Expected: all 5 pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/_nfw_sampler.py tests/test_nfw_sampler.py
git commit -m "_nfw_sampler: vectorized inverse-CDF NFW radial sampler"
```

---

## Task 3: `populate_hod` — skeleton, edge cases, determinism, periodic wrap

**Files:**
- Modify: `src/annyun/populate.py`
- Create: `tests/test_populate.py`

The skeleton: empty-input → empty output; same-seed → identical output; positions periodic-wrapped. Centrals + satellites algorithms come in Task 4.

- [ ] **Step 1: Write failing tests**

`tests/test_populate.py`:

```python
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
    # Force lots of satellites: a high-mass halo at (0, 0, 0).
    halos = {
        "x": np.array([0.0]),
        "y": np.array([0.0]),
        "z": np.array([0.0]),
        "Mtot": np.array([5e14]),
    }
    # Strong satellite-favoring HOD so we definitely get some.
    strong_hod = ZhengHOD(logMcut=11.0, logM1=12.5, alpha=1.0, sigma=0.1)
    out = populate_hod(halos, strong_hod, profile, cosmo, z=0.25,
                      box_size=1024.0, rng=np.random.default_rng(0))
    # Every position must be in [0, box_size).
    for k in ("x", "y", "z"):
        assert np.all(out[k] >= 0.0)
        assert np.all(out[k] < 1024.0)
    # Must have produced at least one galaxy.
    assert out["x"].size >= 1
```

- [ ] **Step 2: Run, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_populate.py -v
```
Expected: ImportError on `populate_hod`.

- [ ] **Step 3: Implement `populate_hod` skeleton in `src/annyun/populate.py`**

REPLACE the stub contents of `src/annyun/populate.py` with:

```python
"""HOD-populate: build a mock galaxy catalogue from a halo catalogue.

Core function lives here with no halocat / pycorr dependency. The
loader-and-pipeline glue lives in `annyun._consistency`.
"""

import numpy as np

from ._nfw_sampler import sample_nfw_radius
from .hod import HOD
from .profiles import Profile


def populate_hod(halos, hod, profile, cosmo, z, box_size, rng=None):
    """Populate halos with mock galaxies under the given HOD.

    Parameters
    ----------
    halos : dict
        Halo arrays with keys 'x', 'y', 'z', 'Mtot' (Mpc/h, M_sun/h).
        Other keys are ignored.
    hod : HOD
        annyun HOD instance defining N_c(logM), N_s(logM).
    profile : Profile
        annyun Profile instance; supplies c(M) and R_h(M).
    cosmo : astropy FlatLambdaCDM
    z : float
    box_size : float, Mpc/h
    rng : np.random.Generator, optional. Default: np.random.default_rng().

    Returns
    -------
    galaxies : dict with arrays of shape (N_gal,):
        'x', 'y', 'z' : Mpc/h, wrapped to [0, box_size)
        'gtype'       : int8, 0=central, 1=satellite
        'host_idx'    : int64, index into input halo arrays
    """
    if not isinstance(hod, HOD):
        raise TypeError("hod must be an annyun.HOD instance")
    if not isinstance(profile, Profile):
        raise TypeError("profile must be an annyun.Profile instance")

    if rng is None:
        rng = np.random.default_rng()

    x_h = np.asarray(halos["x"], dtype=float)
    y_h = np.asarray(halos["y"], dtype=float)
    z_h = np.asarray(halos["z"], dtype=float)
    M = np.asarray(halos["Mtot"], dtype=float)
    n_h = M.size

    if n_h == 0:
        return {
            "x": np.zeros(0),
            "y": np.zeros(0),
            "z": np.zeros(0),
            "gtype": np.zeros(0, dtype=np.int8),
            "host_idx": np.zeros(0, dtype=np.int64),
        }

    logM = np.log10(M)

    # --- Centrals ---
    p_c = np.asarray(hod.N_c(logM), dtype=float)
    central_mask = rng.random(n_h) < p_c
    central_host = np.flatnonzero(central_mask)
    c_x = x_h[central_host]
    c_y = y_h[central_host]
    c_z = z_h[central_host]

    # --- Satellites ---
    lam_s = np.asarray(hod.N_s(logM), dtype=float)
    n_s_per_halo = rng.poisson(lam_s)
    n_sat_total = int(n_s_per_halo.sum())

    if n_sat_total > 0:
        sat_host = np.repeat(np.arange(n_h, dtype=np.int64), n_s_per_halo)
        c_per_halo, R_per_halo = profile.c_and_R(logM, z, cosmo)
        c_per_sat = c_per_halo[sat_host]
        R_per_sat = R_per_halo[sat_host]

        u = rng.uniform(size=n_sat_total)
        r = sample_nfw_radius(u, c_per_sat, R_per_sat)

        mu = rng.uniform(-1.0, 1.0, size=n_sat_total)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_sat_total)
        sin_t = np.sqrt(1.0 - mu * mu)
        dx = r * sin_t * np.cos(phi)
        dy = r * sin_t * np.sin(phi)
        dz = r * mu

        s_x = (x_h[sat_host] + dx) % box_size
        s_y = (y_h[sat_host] + dy) % box_size
        s_z = (z_h[sat_host] + dz) % box_size
    else:
        sat_host = np.zeros(0, dtype=np.int64)
        s_x = np.zeros(0)
        s_y = np.zeros(0)
        s_z = np.zeros(0)

    # Concatenate centrals + satellites
    out_x = np.concatenate([c_x, s_x])
    out_y = np.concatenate([c_y, s_y])
    out_z = np.concatenate([c_z, s_z])
    out_gtype = np.concatenate([
        np.zeros(central_host.size, dtype=np.int8),
        np.ones(n_sat_total, dtype=np.int8),
    ])
    out_host = np.concatenate([
        central_host.astype(np.int64),
        sat_host,
    ])

    # Centrals are already in-box (input halos are assumed in-box); enforce anyway.
    out_x %= box_size
    out_y %= box_size
    out_z %= box_size

    return {
        "x": out_x,
        "y": out_y,
        "z": out_z,
        "gtype": out_gtype,
        "host_idx": out_host,
    }
```

- [ ] **Step 4: Run, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_populate.py -v
```
Expected: 3 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/populate.py tests/test_populate.py
git commit -m "populate: populate_hod skeleton with edge-case + determinism tests"
```

---

## Task 4: `populate_hod` — mean N_c / N_s match HOD; centrals-only limit

**Files:**
- Modify: `tests/test_populate.py` (append tests)

The Task 3 implementation already computes centrals + satellites correctly. This task adds quantitative tests that the empirical occupation moments match the HOD inputs.

- [ ] **Step 1: Append failing tests**

Append to `tests/test_populate.py`:

```python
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
    # Per-halo central count ∈ {0, 1}: only one central per host_idx (centrals only).
    central_hosts = out["host_idx"][out["gtype"] == 0]
    nc_per_halo = np.zeros(n_halos, dtype=int)
    nc_per_halo[central_hosts] += 1

    # Bin by logM (15 bins), compute empirical mean.
    bin_edges = np.linspace(11.0, 15.0, 16)
    bin_idx = np.digitize(logM_all, bin_edges) - 1
    for b in range(15):
        sel = bin_idx == b
        n_in_bin = sel.sum()
        if n_in_bin < 50:
            continue
        emp = nc_per_halo[sel].mean()
        # HOD expectation at bin center.
        bin_center = 0.5 * (bin_edges[b] + bin_edges[b + 1])
        expected = hod.N_c(np.array([bin_center]))[0]
        # 3σ binomial standard error.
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
        expected = hod.N_s(np.array([bin_center]))[0]
        # 3σ Poisson SEM of the mean.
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
    # 3 centrals (one per halo), satellites ≈ 0 since logM1=99 ⇒ M/M1 = 1e-84
    assert (out["gtype"] == 0).sum() == 3
    assert (out["gtype"] == 1).sum() == 0
```

- [ ] **Step 2: Run, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_populate.py -v
```
Expected: 6 tests pass total (3 from Task 3 + 3 new).

- [ ] **Step 3: Commit**

```bash
git add tests/test_populate.py
git commit -m "populate: tests for N_c/N_s mean matching + centrals-only limit"
```

---

## Task 5: `populate_hod` — NFW radial + angular isotropy of satellites

**Files:**
- Modify: `tests/test_populate.py` (append tests)

- [ ] **Step 1: Append failing tests**

```python
def test_populate_radial_profile_matches_nfw(cosmo, profile):
    """Histogram of satellite r/R_h matches analytic NFW PDF."""
    from annyun._nfw_sampler import _mu

    # Single huge halo; HOD chosen to give ~10^5 satellites.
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
    assert r_sat.size > 5_000, f"only {r_sat.size} satellites; HOD too weak"

    # Use the same c_model and halo_def as the profile.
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
    # Mean direction should be ~0 to within 1/sqrt(N).
    sigma_mean = 1.0 / np.sqrt(n_sat)
    assert abs(nx.mean()) < 5 * sigma_mean
    assert abs(ny.mean()) < 5 * sigma_mean
    assert abs(nz.mean()) < 5 * sigma_mean

    # Bin (cos θ ∈ 3 bins) × (φ ∈ 4 bins) = 12 sky pixels; chi-square check.
    mu = nz
    phi = np.arctan2(ny, nx) + np.pi  # [0, 2π)
    mu_edges = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
    phi_edges = np.linspace(0.0, 2.0 * np.pi, 5)
    counts, _, _ = np.histogram2d(mu, phi, bins=[mu_edges, phi_edges])
    expected = n_sat / 12.0
    chi2 = np.sum((counts.flatten() - expected) ** 2 / expected)
    dof = 11
    upper = dof + 5 * np.sqrt(2 * dof)  # 5σ since this can have outliers
    assert chi2 < upper, f"isotropy chi2={chi2:.1f} > 5sigma upper {upper:.1f}"
```

- [ ] **Step 2: Run, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_populate.py -v
```
Expected: 8 tests pass.

- [ ] **Step 3: Commit**

```bash
git add tests/test_populate.py
git commit -m "populate: tests for NFW radial profile + angular isotropy"
```

---

## Task 6: `annyun_ingredients_from_halocat` — load HMF + xi_hh, assemble HaloModel inputs

**Files:**
- Modify: `src/annyun/_consistency.py`
- Create: `tests/test_consistency_ingredients.py`

Loads HMF and ξ_hh per ibox via halocat's `HMFLoader` and `XiHHLoader`, averages over `iboxes`, returns the dict that `HaloModel(...)` ingests.

**Note on output mass grid.** `HMFLoader.get_grid` returns dn/dlog10M on `log10M_bin_centre` shared across all realisations. `XiHHLoader.get_grid` returns ξ on `mass_bins` (pair edges) — these are the static `halocat.config.MASS_BINS`. Typically these differ. The helper takes user-provided `logM_edges` only for the *output* annyun mass grid, but in this v0.2 we follow the simpler path: **use halocat's `XiHHLoader.mass_bins` bin centres as annyun's `logM` grid**, and interpolate the HMF onto the same grid via log-log linear interpolation. The `logM_edges` arg in the spec is unused for v0.2 and will be removed (mentioned below).

- [ ] **Step 1: Write failing tests**

`tests/test_consistency_ingredients.py`:

```python
import numpy as np
import pytest

halocat = pytest.importorskip("halocat")  # skips whole module if not installed
pytestmark = pytest.mark.slow  # first run triggers expensive xi_hh measurement


def test_ingredients_basic_shapes(tmp_path):
    """Load HMF + xi_hh for LCDM/imodel=0/z=0.25 ibox=1 and assemble HaloModel inputs."""
    from annyun._consistency import annyun_ingredients_from_halocat

    out = annyun_ingredients_from_halocat(
        gravity="LCDM",
        redshift=0.25,
        imodel=0,
        iboxes=[1],   # single box for shape check
    )
    assert set(out.keys()) >= {"logM", "dn_dlogM", "r", "xi_hh"}
    N_M = out["logM"].size
    N_r = out["r"].size
    assert out["dn_dlogM"].shape == (N_M,)
    assert out["xi_hh"].shape == (N_M, N_M, N_r)
    # xi_hh symmetrized to within machine precision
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
    # Just check it constructed and cached arrays have right shape.
    assert hm.P_hh_k.shape == (ingr["logM"].size, ingr["logM"].size, hm.k.size)
```

- [ ] **Step 2: Run, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_consistency_ingredients.py -v
```
Expected: ImportError on `annyun._consistency.annyun_ingredients_from_halocat`.

- [ ] **Step 3: Implement `src/annyun/_consistency.py` — first half (`annyun_ingredients_from_halocat`)**

REPLACE the stub contents of `src/annyun/_consistency.py` with:

```python
"""Mock-vs-theory consistency pipeline.

Depends on halocat (catalogue + property loaders) and pycorr (2PCF
measurement). Import lazily so `import annyun.populate` does not pull
these in.
"""

import numpy as np


def _fiducial_cosmo(gravity="LCDM", imodel=0):
    """Return an astropy FlatLambdaCDM built from halocat's fiducial θ."""
    from astropy.cosmology import FlatLambdaCDM
    from halocat.cosmology import get_cosmology

    th = get_cosmology(gravity, imodel)
    return FlatLambdaCDM(H0=100.0 * th["h"], Om0=th["Omega_m"])


def annyun_ingredients_from_halocat(
    gravity="LCDM",
    redshift=0.25,
    imodel=0,
    iboxes=range(1, 11),
):
    """Average HMF and ξ_hh over halocat realisations; assemble HaloModel inputs.

    Returns
    -------
    dict with:
      'logM'     : (N_M,)             — bin centres from halocat's XiHH static grid
      'dn_dlogM' : (N_M,)             — ibox-mean HMF interpolated onto logM
      'r'        : (N_r,)             — halocat's ξ_hh r grid
      'xi_hh'    : (N_M, N_M, N_r)    — ibox-mean ξ_hh, symmetrized

    Notes
    -----
    Uses halocat's static XiHH mass-bin grid (`halocat.config.MASS_BINS`)
    as the output `logM` grid. The HMF (which lives on a different grid)
    is interpolated onto the XiHH mid-points via log–log linear interp.
    Empty/missing values in ξ_hh are replaced by zero before averaging.
    """
    from halocat import HMFLoader, XiHHLoader

    iboxes = list(iboxes)

    # --- ξ_hh: shape (G, Z, M, B, P, K) with G=Z=M=1, B=N_box ---
    xi_loader = XiHHLoader()
    xi_grid = xi_loader.get_grid(
        gravities=[gravity], redshifts=[redshift],
        imodels=[imodel], iboxes=iboxes,
    )
    r = np.asarray(xi_grid["r_edges"])  # (K+1,)
    r_centers = 0.5 * (r[:-1] + r[1:])
    # mass_bins is (P_bins, 2) — endpoints of each mass bin
    mass_bins = np.asarray(xi_grid["mass_bins"])     # (P_bins, 2)
    pair_indices = np.asarray(xi_grid["pair_indices"])  # (P, 2)
    xi_per_pair = np.asarray(xi_grid["xi"])  # (1, 1, 1, B, P, K)

    # Average over B; NaN means "no halos in bin" → treat as 0.
    xi_per_pair = np.where(np.isnan(xi_per_pair), 0.0, xi_per_pair)
    xi_mean = np.nanmean(xi_per_pair[0, 0, 0], axis=0)  # (P, K)

    N_M = mass_bins.shape[0]
    N_r = r_centers.size
    cube = np.zeros((N_M, N_M, N_r), dtype=float)
    for p, (i, j) in enumerate(pair_indices):
        i, j = int(i), int(j)
        cube[i, j] = xi_mean[p]
        cube[j, i] = xi_mean[p]
    # Symmetrize (already symmetric by construction, but enforce).
    cube = 0.5 * (cube + cube.transpose(1, 0, 2))

    # logM = mass-bin centers
    logM = 0.5 * (mass_bins[:, 0] + mass_bins[:, 1])

    # --- HMF: shape (G, Z, M, B, K_hmf) with K_hmf its own bin grid ---
    hmf_loader = HMFLoader()
    hmf_grid = hmf_loader.get_grid(
        gravities=[gravity], redshifts=[redshift],
        imodels=[imodel], iboxes=iboxes,
    )
    hmf_logM = np.asarray(hmf_grid["log10M_bin_centre"])  # (K_hmf,)
    dndlog10M = np.asarray(hmf_grid["dndlog10M"])         # (1,1,1,B,K_hmf)
    dn_mean = np.nanmean(dndlog10M[0, 0, 0], axis=0)      # (K_hmf,)
    # Log-log interp onto our logM grid (linear in logM, log in dn).
    # Use 1e-30 floor to avoid log(0) on empty bins.
    log_dn = np.log(np.maximum(dn_mean, 1e-30))
    log_dn_out = np.interp(logM, hmf_logM, log_dn)
    dn_dlogM = np.exp(log_dn_out)

    return {
        "logM": logM,
        "dn_dlogM": dn_dlogM,
        "r": r_centers,
        "xi_hh": cube,
    }
```

- [ ] **Step 4: Run tests**

```bash
micromamba run -n cosemu pytest -m slow tests/test_consistency_ingredients.py -v
```
Expected: both pass. The first run will likely auto-measure the missing files; budget 5-15 minutes for a cold cache (xi_hh measures ~50 mass-bin pairs per ibox via pycorr).

If the symmetry test fails because measured pair-averaged ξ are slightly asymmetric (n1, n2 weight differences), `cube = 0.5*(cube + cube.transpose(1,0,2))` already symmetrizes; the test should pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/_consistency.py tests/test_consistency_ingredients.py
git commit -m "_consistency: annyun_ingredients_from_halocat loader"
```

---

## Task 7: `run_consistency` — full pipeline glue

**Files:**
- Modify: `src/annyun/_consistency.py` (append `run_consistency`)
- Create: `tests/test_populate_integration.py`

- [ ] **Step 1: Write the integration test (failing)**

`tests/test_populate_integration.py`:

```python
import numpy as np
import pytest

pytest.importorskip("halocat")
pytest.importorskip("pycorr")
pytestmark = pytest.mark.slow


def test_run_consistency_2box():
    """End-to-end: 2-box consistency at 3σ tolerance on r ∈ [1, 30] Mpc/h."""
    from annyun._consistency import run_consistency
    from annyun import ZhengHOD, NFWProfile

    res = run_consistency(
        gravity="LCDM", redshift=0.25, imodel=0, iboxes=[1, 2],
        hod=ZhengHOD(logMcut=12.7, logM1=13.8, alpha=1.0, sigma=0.3, kappa=1.0),
        profile=NFWProfile(c_model="duffy08", halo_def="200m"),
        seed=0,
    )
    r = res["r"]
    theory = res["theory_xi_gg"]
    mock_mean = res["mock_mean"]
    mock_sem = res["mock_sem"]

    window = (r >= 1.0) & (r <= 30.0)
    diff = np.abs(mock_mean - theory)[window]
    sem_w = mock_sem[window]
    # 3σ tolerance for 2-box test (cosmic variance is large with N=2)
    fail = diff > 3.0 * sem_w
    assert not fail.any(), (
        f"{fail.sum()}/{fail.size} r-bins outside 3σ.\n"
        f"r failing: {r[window][fail]}\n"
        f"diff: {diff[fail]}\n"
        f"sem: {sem_w[fail]}"
    )
```

- [ ] **Step 2: Run, expect failure**

```bash
micromamba run -n cosemu pytest -m slow tests/test_populate_integration.py -v
```
Expected: ImportError on `run_consistency`.

- [ ] **Step 3: Append `run_consistency` to `src/annyun/_consistency.py`**

Append the following at the bottom of `src/annyun/_consistency.py`:

```python
def _measure_xi_gg_pycorr(positions, box_size, r_edges):
    """Run pycorr to measure ξ(s) in a periodic box."""
    from pycorr import TwoPointCorrelationFunction

    x = positions["x"]
    y = positions["y"]
    z = positions["z"]
    tpcf = TwoPointCorrelationFunction(
        "s", (r_edges,),
        data_positions1=[x, y, z],
        boxsize=box_size,
        position_type="xyz",
    )
    # pycorr returns sep centres and the correlation values.
    sepavg = tpcf.sepavg(axis=0)
    return sepavg, tpcf.corr


def _interp_log_log(x_out, x_in, y_in):
    """Linear-in-log interpolation; clip to positive y to allow log."""
    # Handle negative xi values: interp on signed |y| via log of magnitude is wrong.
    # Use plain linear interp in (log x, y) since xi can be negative at large r.
    return np.interp(np.log(x_out), np.log(x_in), y_in)


def run_consistency(
    gravity="LCDM",
    redshift=0.25,
    imodel=0,
    iboxes=range(1, 11),
    hod=None,
    profile=None,
    r_edges_pycorr=None,
    seed=0,
):
    """Compare mock ξ_gg from populate_hod against annyun's theory ξ_gg.

    Parameters
    ----------
    hod, profile : required annyun instances.
    r_edges_pycorr : optional (N_r+1,) array of pycorr bin edges.
        Default: log-spaced 0.1..63 Mpc/h with 33 edges.

    Returns
    -------
    dict with:
      'r'             : (N_r,)         — annyun's r grid (matches pycorr bin centres after interp)
      'theory_xi_gg'  : (N_r,)
      'mock_xi_gg'    : (N_box, N_r)
      'mock_mean'     : (N_r,)
      'mock_sem'      : (N_r,)
      'pass_mask'     : (N_r,) bool    — |mean - theory| < 2·sem
    """
    from halocat import config as hc_config
    from halocat.io import read_halo_hdf5

    from .populate import populate_hod

    iboxes = list(iboxes)

    if hod is None or profile is None:
        raise ValueError("hod and profile are required")

    if r_edges_pycorr is None:
        r_edges_pycorr = np.logspace(-1, np.log10(63.0), 33)

    cosmo = _fiducial_cosmo(gravity=gravity, imodel=imodel)

    # --- Theory ---
    ingr = annyun_ingredients_from_halocat(
        gravity=gravity, redshift=redshift, imodel=imodel, iboxes=iboxes,
    )
    hm = HaloModel(
        cosmo=cosmo, z=redshift, profile=profile,
        logM=ingr["logM"], dn_dlogM=ingr["dn_dlogM"],
        r=ingr["r"], xi_hh=ingr["xi_hh"],
    )
    theory_res = hm.galaxy_clustering(hod)
    theory_xi = theory_res.xi_gg
    r_out = hm.r  # we'll report theory on hm.r and interp mock onto same grid

    # --- Mock loop ---
    box_size = float(hc_config.BOX_SIZE)
    logM_floor = float(ingr["logM"].min() - 0.5 * np.diff(ingr["logM"])[0])

    n_box = len(iboxes)
    n_r = r_out.size
    mock_xi = np.zeros((n_box, n_r))
    for b, ibox in enumerate(iboxes):
        path = f"{hc_config.get_output_dir(gravity, redshift, imodel, ibox)}/halo.hdf5"
        data = read_halo_hdf5(path)
        mass = np.asarray(data[hc_config.MASS_COLUMN])
        sel = mass >= 10.0 ** logM_floor
        halos = {
            "x": np.asarray(data["x"])[sel],
            "y": np.asarray(data["y"])[sel],
            "z": np.asarray(data["z"])[sel],
            "Mtot": mass[sel],
        }
        rng = np.random.default_rng(seed + ibox)
        gals = populate_hod(
            halos, hod, profile, cosmo, z=redshift,
            box_size=box_size, rng=rng,
        )
        if gals["x"].size < 2:
            raise RuntimeError(f"ibox={ibox}: too few galaxies ({gals['x'].size})")
        sep_pycorr, xi_pycorr = _measure_xi_gg_pycorr(
            gals, box_size, r_edges_pycorr,
        )
        # Interpolate pycorr's xi onto annyun's r grid.
        mock_xi[b] = _interp_log_log(r_out, sep_pycorr, xi_pycorr)

    mock_mean = mock_xi.mean(axis=0)
    if n_box > 1:
        mock_sem = mock_xi.std(axis=0, ddof=1) / np.sqrt(n_box)
    else:
        mock_sem = np.full_like(mock_mean, np.inf)  # can't measure cosmic variance
    pass_mask = np.abs(mock_mean - theory_xi) < 2.0 * mock_sem

    return {
        "r": r_out,
        "theory_xi_gg": theory_xi,
        "mock_xi_gg": mock_xi,
        "mock_mean": mock_mean,
        "mock_sem": mock_sem,
        "pass_mask": pass_mask,
    }
```

Before this works, add the `HaloModel` import to the top of `_consistency.py` (from Task 6 it currently has only `import numpy as np`):

Find at the top of `src/annyun/_consistency.py`:
```python
import numpy as np


def _fiducial_cosmo(gravity="LCDM", imodel=0):
```

Replace with:
```python
import numpy as np

from .halo_model import HaloModel


def _fiducial_cosmo(gravity="LCDM", imodel=0):
```

- [ ] **Step 4: Run integration test**

```bash
micromamba run -n cosemu pytest -m slow tests/test_populate_integration.py -v
```
Expected: pass (3σ on 2 boxes). This may take 1-3 minutes on first run as halocat measures missing files. If a specific r-bin fails, inspect the printed diff/sem to understand — likely a small-r 1h-term mismatch.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/_consistency.py tests/test_populate_integration.py
git commit -m "_consistency: run_consistency end-to-end pipeline + slow integration test"
```

---

## Task 8: Re-exports in `__init__.py`

**Files:**
- Modify: `src/annyun/__init__.py`

- [ ] **Step 1: Update `src/annyun/__init__.py`**

Replace contents with:

```python
"""annyun: halo model + HOD for real-space galaxy clustering."""

__version__ = "0.2.0"

from .halo_model import HaloModel
from .hod import HOD, ZhengHOD
from .profiles import Profile, NFWProfile
from .result import ClusteringResult
from .populate import populate_hod
from . import cosmology, concentration, kernels, ft, grids

__all__ = [
    "HaloModel",
    "HOD",
    "ZhengHOD",
    "Profile",
    "NFWProfile",
    "ClusteringResult",
    "populate_hod",
    "cosmology",
    "concentration",
    "kernels",
    "ft",
    "grids",
]
```

Also bump `version` in `pyproject.toml`:

Find:
```toml
version = "0.1.0"
```

Replace with:
```toml
version = "0.2.0"
```

- [ ] **Step 2: Confirm top-level imports work**

```bash
micromamba run -n cosemu python -c "
from annyun import populate_hod, HaloModel, ZhengHOD, NFWProfile
import annyun
print('annyun', annyun.__version__)
"
```
Expected: `annyun 0.2.0`.

- [ ] **Step 3: Full fast-test suite still passes**

```bash
micromamba run -n cosemu pytest -q
```
Expected: all fast tests pass — target 70 = 57 v0.1 + 5 sampler + 8 populate. The 2 consistency-ingredients tests and the 1 integration test are marked `slow` and deselected by `addopts`.

- [ ] **Step 4: Commit**

```bash
git add src/annyun/__init__.py pyproject.toml
git commit -m "annyun: bump to 0.2.0, re-export populate_hod"
```

---

## Task 9: Comparison notebook `examples/mock_vs_theory.ipynb`

**Files:**
- Create: `examples/mock_vs_theory.ipynb`

- [ ] **Step 1: Generate the notebook**

Save the following as `_make_mock_nb.py` (then delete after running):

```python
import json, pathlib

cells_md = [
    "# annyun: mock vs theory consistency\n\n"
    "Compare ξ_gg(r) from mock galaxy catalogues (built by `populate_hod` "
    "on the LCDM imodel=0 fiducial halocat at z=0.25, averaged over ibox=1..10) "
    "against annyun's theory prediction for the same Zheng HOD.\n",
]

cells_code = [
"""import numpy as np
import matplotlib.pyplot as plt

from annyun import ZhengHOD, NFWProfile
from annyun._consistency import run_consistency
""",
"""hod = ZhengHOD(logMcut=12.7, logM1=13.8, alpha=1.0, sigma=0.3, kappa=1.0)
profile = NFWProfile(c_model="duffy08", halo_def="200m")

res = run_consistency(
    gravity="LCDM", redshift=0.25, imodel=0, iboxes=range(1, 11),
    hod=hod, profile=profile,
    seed=0,
)
print(f"N_box = {res['mock_xi_gg'].shape[0]}, N_r = {res['r'].size}")
""",
"""fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, height_ratios=[2, 1])

r = res["r"]
ax = axes[0]
ax.fill_between(r, res["mock_mean"] - res["mock_sem"], res["mock_mean"] + res["mock_sem"],
                alpha=0.3, label=r"mock $\\langle\\xi\\rangle \\pm 1\\sigma_{\\rm mean}$")
ax.plot(r, res["mock_mean"], 'o-', label="mock mean", ms=4)
ax.plot(r, res["theory_xi_gg"], 'k--', label="annyun theory")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylabel(r"$\\xi_{gg}(r)$")
ax.axvspan(1.0, 30.0, alpha=0.05, color="green", label="test window 1-30 Mpc/h")
ax.legend()

ax = axes[1]
resid = (res["mock_mean"] - res["theory_xi_gg"]) / res["theory_xi_gg"]
err = res["mock_sem"] / np.abs(res["theory_xi_gg"])
ax.errorbar(r, resid, yerr=err, fmt='o', ms=4)
ax.axhline(0, color='k', lw=0.5)
ax.axhline(0.1, color='gray', lw=0.5, ls=':')
ax.axhline(-0.1, color='gray', lw=0.5, ls=':')
ax.axvspan(1.0, 30.0, alpha=0.05, color="green")
ax.set_xscale("log")
ax.set_xlabel(r"$r$ [Mpc/h]")
ax.set_ylabel(r"$(\\langle{\\rm mock}\\rangle - {\\rm theory}) / {\\rm theory}$")
ax.set_ylim(-0.5, 0.5)
plt.tight_layout(); plt.show()
""",
"""window = (res["r"] >= 1.0) & (res["r"] <= 30.0)
n_pass = int(res["pass_mask"][window].sum())
n_total = int(window.sum())
print(f"Pass within 2σ on r∈[1,30] Mpc/h: {n_pass}/{n_total}")
""",
]

cells = []
for md in cells_md:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)})
for code in cells_code:
    cells.append({
        "cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
        "source": code.splitlines(keepends=True),
    })

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
pathlib.Path("examples").mkdir(exist_ok=True)
pathlib.Path("examples/mock_vs_theory.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote examples/mock_vs_theory.ipynb")
```

Then:
```bash
micromamba run -n cosemu python _make_mock_nb.py
rm _make_mock_nb.py
```

- [ ] **Step 2: Execute the notebook headless to bake in outputs**

```bash
micromamba run -n cosemu jupyter nbconvert --to notebook --execute examples/mock_vs_theory.ipynb --output examples/mock_vs_theory.ipynb --ExecutePreprocessor.timeout=900
```
Expected: completes; two figures embedded; "Pass within 2σ..." line printed. Runtime budget: 5-15 minutes on a normal node depending on cache state.

If it fails on a specific cell, capture the error and fix BEFORE proceeding. Common failure: ξ_hh cube auto-measurement times out — increase `--ExecutePreprocessor.timeout` or pre-warm the cache by running Task 6's tests first.

- [ ] **Step 3: Commit**

```bash
git add examples/mock_vs_theory.ipynb
git commit -m "examples: 10-box mock vs theory consistency notebook"
```

---

## Task 10: CLI script `scripts/run_consistency.py`

**Files:**
- Create: `scripts/run_consistency.py`

- [ ] **Step 1: Write the script**

`scripts/run_consistency.py`:

```python
#!/usr/bin/env python
"""CLI wrapper for annyun._consistency.run_consistency.

Writes result.npz and a PNG comparison figure.

Example:
    micromamba run -n cosemu python scripts/run_consistency.py \\
        --iboxes 1 2 3 4 5 6 7 8 9 10 \\
        --logMcut 12.7 --logM1 13.8 --alpha 1.0 --sigma 0.3 \\
        --out results/lcdm_z025/
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from annyun import ZhengHOD, NFWProfile
from annyun._consistency import run_consistency


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodel", type=int, default=0)
    p.add_argument("--iboxes", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--logMcut", type=float, default=12.7)
    p.add_argument("--logM1", type=float, default=13.8)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--c-model", default="duffy08")
    p.add_argument("--halo-def", default="200m")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    hod = ZhengHOD(
        logMcut=args.logMcut, logM1=args.logM1,
        alpha=args.alpha, sigma=args.sigma, kappa=args.kappa,
    )
    profile = NFWProfile(c_model=args.c_model, halo_def=args.halo_def)

    res = run_consistency(
        gravity=args.gravity, redshift=args.redshift, imodel=args.imodel,
        iboxes=args.iboxes, hod=hod, profile=profile, seed=args.seed,
    )

    np.savez(
        out_dir / "result.npz",
        r=res["r"], theory_xi_gg=res["theory_xi_gg"],
        mock_xi_gg=res["mock_xi_gg"], mock_mean=res["mock_mean"],
        mock_sem=res["mock_sem"], pass_mask=res["pass_mask"],
    )

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, height_ratios=[2, 1])
    r = res["r"]
    ax = axes[0]
    ax.fill_between(r, res["mock_mean"] - res["mock_sem"], res["mock_mean"] + res["mock_sem"], alpha=0.3)
    ax.plot(r, res["mock_mean"], "o-", ms=4, label="mock mean")
    ax.plot(r, res["theory_xi_gg"], "k--", label="theory")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylabel(r"$\xi_{gg}(r)$")
    ax.axvspan(1.0, 30.0, alpha=0.05, color="green")
    ax.legend()

    ax = axes[1]
    resid = (res["mock_mean"] - res["theory_xi_gg"]) / res["theory_xi_gg"]
    err = res["mock_sem"] / np.abs(res["theory_xi_gg"])
    ax.errorbar(r, resid, yerr=err, fmt="o", ms=4)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("log"); ax.set_xlabel(r"$r$ [Mpc/h]")
    ax.set_ylabel(r"$\Delta\xi/\xi$")
    ax.axvspan(1.0, 30.0, alpha=0.05, color="green")
    plt.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=120)

    window = (r >= 1.0) & (r <= 30.0)
    n_pass = int(res["pass_mask"][window].sum())
    n_total = int(window.sum())
    print(f"wrote {out_dir}/result.npz and {out_dir}/comparison.png")
    print(f"Pass within 2sigma on r in [1,30] Mpc/h: {n_pass}/{n_total}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-run on 2 boxes to verify it works**

```bash
micromamba run -n cosemu python scripts/run_consistency.py --iboxes 1 2 --out results/smoke/
ls results/smoke/
```
Expected: `result.npz` and `comparison.png` exist. Will be slow on first run (file auto-measurement).

- [ ] **Step 3: Commit**

```bash
git add scripts/run_consistency.py
# Don't commit results/ — it's transient output.
git commit -m "scripts: CLI wrapper for run_consistency"
```

- [ ] **Step 4: Add `results/` to `.gitignore` if not already covered**

`*.pdf` is already in `.gitignore`; results/ is not. Append:

```
results/
```

Commit:

```bash
git add .gitignore
git commit -m "gitignore: ignore results/"
```

---

## Self-review checklist

After all tasks complete:

- [ ] `pytest -q` — all fast tests pass (target 70)
- [ ] `pytest -m slow -q` — integration test passes at 3σ on 2 boxes
- [ ] `from annyun import populate_hod` works
- [ ] Notebook executed top-to-bottom; comparison plot looks sane
- [ ] CLI smoke test wrote `result.npz` and `comparison.png`
