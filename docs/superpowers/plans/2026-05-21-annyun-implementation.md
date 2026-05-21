# annyun Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python halo-model + HOD package that combines user-provided ingredients (HMF, ξ_hh, halo profile params) with a pluggable HOD to compute real-space galaxy clustering signals: n_g, ξ_gg(r), P_gg(k) with per-component decomposition.

**Architecture:** Class-based, single redshift per instance. `HaloModel` is the orchestrator: it ingests raw arrays, eagerly precomputes derived quantities (P_hh via mcfit, c(M), R_h(M), u_s(r), ū_s(k), λ_ss(r)) at construction, then `galaxy_clustering(hod)` runs cheap mass-integrals via pure-function kernels and returns a `ClusteringResult` with totals + 5-component breakdown in both r and k.

**Tech Stack:** numpy, scipy, astropy (cosmology), mcfit (FT), pytest.

**Environment:** all Python / pip invocations go through `micromamba run -n cosemu …`.

**Spec:** `docs/superpowers/specs/2026-05-21-annyun-design.md`.

---

## File map

| Path | Responsibility |
|---|---|
| `pyproject.toml` | package metadata + deps |
| `README.md` | quickstart + API summary |
| `src/annyun/__init__.py` | public re-exports |
| `src/annyun/cosmology.py` | astropy wrapper; `rho_mean_comoving`, `rho_crit_comoving`, `halo_radius` |
| `src/annyun/concentration.py` | `ludlow`, `duffy08` c-M relations |
| `src/annyun/profiles.py` | `Profile` ABC, `NFWProfile` |
| `src/annyun/hod.py` | `HOD` ABC, `ZhengHOD` |
| `src/annyun/ft.py` | mcfit wrappers: `xi2pk_along_axis`, `pk2xi_along_axis` |
| `src/annyun/grids.py` | `_validate_log_spaced`, `_validate_shapes` |
| `src/annyun/result.py` | `ClusteringResult` frozen dataclass |
| `src/annyun/kernels.py` | 5 stateless kernel functions |
| `src/annyun/halo_model.py` | `HaloModel` orchestrator |
| `tests/test_cosmology.py` | unit |
| `tests/test_concentration.py` | unit |
| `tests/test_profiles.py` | unit |
| `tests/test_hod.py` | unit |
| `tests/test_ft.py` | unit |
| `tests/test_kernels.py` | unit |
| `tests/test_halo_model.py` | integration |
| `examples/demo.ipynb` | end-to-end smoke test |

---

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/annyun/__init__.py`
- Create: `tests/__init__.py` (empty, marks pytest tests dir)
- Create: `README.md`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=61", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "annyun"
version = "0.1.0"
description = "Halo model + HOD for real-space galaxy clustering."
requires-python = ">=3.10"
dependencies = [
    "numpy",
    "scipy",
    "astropy",
    "mcfit",
]

[project.optional-dependencies]
test = ["pytest"]
notebook = ["matplotlib", "jupyter"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

- [ ] **Step 2: Create `src/annyun/__init__.py`**

```python
"""annyun: halo model + HOD for real-space galaxy clustering."""

__version__ = "0.1.0"
```

- [ ] **Step 3: Create `tests/__init__.py`**

Empty file (zero bytes).

- [ ] **Step 4: Create a minimal `README.md`**

````markdown
# annyun

Halo model + HOD for real-space galaxy clustering. User supplies ingredients (HMF, halo–halo 2PCF, cosmology); annyun returns `n_g`, `ξ_gg(r)`, `P_gg(k)` with per-component decomposition.

## Install

```bash
micromamba run -n cosemu pip install -e .
```

## Quickstart

See `examples/demo.ipynb`.
````

- [ ] **Step 5: Editable install**

Run:
```bash
micromamba run -n cosemu pip install -e .
```
Expected: install succeeds, "Successfully installed annyun-0.1.0".

- [ ] **Step 6: Smoke-test the install**

Run:
```bash
micromamba run -n cosemu python -c "import annyun; print(annyun.__version__)"
```
Expected output: `0.1.0`.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml src/annyun/__init__.py tests/__init__.py README.md
git commit -m "scaffold: project layout and editable install"
```

---

## Task 2: `cosmology.py` — halo radii for '200m', '200c', 'vir'

**Files:**
- Create: `src/annyun/cosmology.py`
- Create: `tests/test_cosmology.py`

**Math:**

In comoving Mpc/h with M in M_⊙/h, the critical density today is the h-independent constant `RHO_CRIT_0 = 2.77536627e11` (M_⊙/h)/(Mpc/h)³. The reference density used for each halo definition:

- `'200m'`: `Δ = 200`, ref density = `Om_m * RHO_CRIT_0` (comoving matter density — constant in z)
- `'200c'`: `Δ = 200`, ref density = `RHO_CRIT_0 * E(z)**2 / (1+z)**3` (comoving critical density at z)
- `'vir'`: `Δ = 18π² + 82x − 39x²` with `x = Om_m(z) − 1`, `Om_m(z) = Om_m·(1+z)³/E(z)²` (Bryan–Norman 1998); ref density is the same comoving critical density as `'200c'`

`R_h = (3M / (4π · Δ · ρ_ref))^(1/3)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_cosmology.py`:

```python
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from annyun.cosmology import RHO_CRIT_0, rho_mean_comoving, rho_crit_comoving, halo_radius


@pytest.fixture
def cosmo():
    return FlatLambdaCDM(H0=70, Om0=0.3)


def test_rho_crit_constant():
    # 2.77536627e11 (M_sun/h) / (Mpc/h)^3 — h-independent.
    assert RHO_CRIT_0 == pytest.approx(2.77536627e11, rel=1e-6)


def test_rho_mean_comoving_is_z_independent(cosmo):
    a = rho_mean_comoving(cosmo, z=0.0)
    b = rho_mean_comoving(cosmo, z=1.5)
    assert a == pytest.approx(b, rel=1e-12)
    assert a == pytest.approx(0.3 * RHO_CRIT_0, rel=1e-6)


def test_halo_radius_200m_scales_as_M_one_third(cosmo):
    M = np.array([1e12, 1e13, 1e14])
    R = halo_radius(M, z=0.0, cosmo=cosmo, halo_def="200m")
    # R ∝ M^(1/3)
    assert R[1] / R[0] == pytest.approx(10 ** (1 / 3), rel=1e-10)
    assert R[2] / R[1] == pytest.approx(10 ** (1 / 3), rel=1e-10)


def test_halo_radius_200m_value(cosmo):
    # Hand-computed: R = (3 M / (4 pi * 200 * Om_m * rho_crit_0))^(1/3)
    M = 1e13
    expected = (3 * M / (4 * np.pi * 200 * 0.3 * RHO_CRIT_0)) ** (1 / 3)
    R = halo_radius(M, z=0.0, cosmo=cosmo, halo_def="200m")
    assert R == pytest.approx(expected, rel=1e-10)


def test_halo_radius_200c_vs_200m_at_z0(cosmo):
    # At z=0, ρ_crit_co = ρ_crit_0; ρ_mean_co = Om_m * ρ_crit_0.
    # So R_200c / R_200m = (Om_m)^(1/3) ≈ 0.669 for Om_m=0.3
    R_m = halo_radius(1e13, z=0.0, cosmo=cosmo, halo_def="200m")
    R_c = halo_radius(1e13, z=0.0, cosmo=cosmo, halo_def="200c")
    assert R_c / R_m == pytest.approx(0.3 ** (1 / 3), rel=1e-10)


def test_halo_radius_vir_z0_bryan_norman(cosmo):
    # At z=0 with Om_m=0.3: Om_m(z=0)=0.3, x=-0.7, Δ_vir = 18π² + 82·(-0.7) - 39·0.49 ≈ 100.04
    delta_vir = 18 * np.pi ** 2 + 82 * (-0.7) - 39 * (0.7) ** 2
    M = 1e13
    expected = (3 * M / (4 * np.pi * delta_vir * RHO_CRIT_0)) ** (1 / 3)
    R = halo_radius(M, z=0.0, cosmo=cosmo, halo_def="vir")
    assert R == pytest.approx(expected, rel=1e-6)


def test_halo_radius_unknown_def_raises(cosmo):
    with pytest.raises(ValueError, match="halo_def"):
        halo_radius(1e13, z=0.0, cosmo=cosmo, halo_def="500c")
```

- [ ] **Step 2: Run tests, expect failure**

Run:
```bash
micromamba run -n cosemu pytest tests/test_cosmology.py -v
```
Expected: ImportError / ModuleNotFoundError on `annyun.cosmology`.

- [ ] **Step 3: Implement `src/annyun/cosmology.py`**

```python
"""Cosmology utilities in h-units (comoving Mpc/h, M_sun/h)."""

import numpy as np

# Critical density today in (M_sun/h) / (Mpc/h)^3.
# Numerically h-independent: rho_crit_0 [M_sun/Mpc^3] = 2.77536627e11 * h^2,
# so dividing by h^2 to convert to h-units gives a constant.
RHO_CRIT_0 = 2.77536627e11


def _E2(cosmo, z):
    """E(z)^2 = H(z)^2 / H_0^2 for FlatLambdaCDM."""
    return cosmo.Om0 * (1.0 + z) ** 3 + (1.0 - cosmo.Om0)


def rho_mean_comoving(cosmo, z=0.0):
    """Comoving mean matter density [(M_sun/h)/(Mpc/h)^3].

    Constant in z by construction.
    """
    return cosmo.Om0 * RHO_CRIT_0


def rho_crit_comoving(cosmo, z):
    """Comoving critical density at z [(M_sun/h)/(Mpc/h)^3].

    Equal to physical rho_crit(z) divided by (1+z)^3.
    """
    return RHO_CRIT_0 * _E2(cosmo, z) / (1.0 + z) ** 3


def _bryan_norman_delta_vir(cosmo, z):
    """Bryan & Norman 1998 virial overdensity wrt rho_crit_physical(z)."""
    Om_z = cosmo.Om0 * (1.0 + z) ** 3 / _E2(cosmo, z)
    x = Om_z - 1.0
    return 18.0 * np.pi ** 2 + 82.0 * x - 39.0 * x ** 2


def halo_radius(M, z, cosmo, halo_def="200m"):
    """Comoving halo radius in Mpc/h.

    Parameters
    ----------
    M : scalar or ndarray
        Halo mass in M_sun/h.
    z : float
        Redshift.
    cosmo : astropy FlatLambdaCDM
    halo_def : {'200m', '200c', 'vir'}

    Returns
    -------
    R : same shape as M, comoving Mpc/h.
    """
    if halo_def == "200m":
        delta = 200.0
        rho_ref = rho_mean_comoving(cosmo, z)
    elif halo_def == "200c":
        delta = 200.0
        rho_ref = rho_crit_comoving(cosmo, z)
    elif halo_def == "vir":
        # Bryan-Norman delta is wrt physical rho_crit(z).
        # Convert to comoving rho_crit by dividing physical by (1+z)^3,
        # which is the same as rho_crit_comoving above. So:
        delta = _bryan_norman_delta_vir(cosmo, z)
        rho_ref = rho_crit_comoving(cosmo, z)
    else:
        raise ValueError(f"unknown halo_def {halo_def!r}; expected '200m', '200c', or 'vir'")

    return np.cbrt(3.0 * np.asarray(M) / (4.0 * np.pi * delta * rho_ref))
```

- [ ] **Step 4: Run tests, expect pass**

Run:
```bash
micromamba run -n cosemu pytest tests/test_cosmology.py -v
```
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/cosmology.py tests/test_cosmology.py
git commit -m "cosmology: comoving densities and halo radii for 200m/200c/vir"
```

---

## Task 3: `concentration.py` — `ludlow` and `duffy08`

**Files:**
- Create: `src/annyun/concentration.py`
- Create: `tests/test_concentration.py`

**Math:**

`ludlow(M, z, cosmo)` — closed-form fit from Ludlow+2016, using an internal σ(M, z) fit so no linear-P_lin input is required. Returns c(M, z).

`duffy08(M, z, cosmo, halo_def)` — Duffy+2008 power-law fit. Different coefficients per halo definition.

| `halo_def` | `A` | `B` | `C` |
|---|---|---|---|
| `'200m'` | 10.14 | −0.081 | −1.01 |
| `'200c'` | 5.71 | −0.084 | −0.47 |
| `'vir'`  | 7.85 | −0.081 | −0.71 |

`c = A · (M / 2e12)^B · (1+z)^C`, with M in M_⊙/h.

- [ ] **Step 1: Write failing tests**

`tests/test_concentration.py`:

```python
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from annyun.concentration import ludlow, duffy08


@pytest.fixture
def cosmo():
    return FlatLambdaCDM(H0=70, Om0=0.3)


def test_duffy08_200m_value_at_z0(cosmo):
    # c = 10.14 * (M / 2e12)^(-0.081) * 1.0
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
    # c is monotone decreasing in M.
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
```

- [ ] **Step 2: Run tests, expect failure**

Run:
```bash
micromamba run -n cosemu pytest tests/test_concentration.py -v
```
Expected: ImportError on `annyun.concentration`.

- [ ] **Step 3: Implement `src/annyun/concentration.py`**

```python
"""Concentration–mass relations c(M, z).

All functions take M in M_sun/h and return dimensionless c.
"""

import numpy as np


_DUFFY08_COEFFS = {
    # halo_def: (A, B, C) for c = A * (M/2e12)^B * (1+z)^C
    "200m": (10.14, -0.081, -1.01),
    "200c": (5.71, -0.084, -0.47),
    "vir":  (7.85, -0.081, -0.71),
}


def duffy08(M, z, cosmo, halo_def="200m"):
    """Duffy+2008 power-law c(M, z). `cosmo` is accepted for API uniformity."""
    if halo_def not in _DUFFY08_COEFFS:
        raise ValueError(
            f"unknown halo_def {halo_def!r}; expected one of {list(_DUFFY08_COEFFS)}"
        )
    A, B, C = _DUFFY08_COEFFS[halo_def]
    M = np.asarray(M)
    return A * (M / 2.0e12) ** B * (1.0 + z) ** C


def ludlow(M, z, cosmo):
    """Ludlow+2016 c(M, z).

    Uses an internal sigma(M, z) fit; assumes a Planck-like power spectrum.
    `cosmo` is accepted for API uniformity (currently unused — the fit's sigma
    is hard-coded). Returns c (dimensionless, mass-definition implicit ~200c).
    """
    M = np.asarray(M, dtype=float)
    delta_sc = 1.686
    xi_inv = 1.0 / (M / 1e10)
    sig = 22.26 * xi_inv ** 0.292 / (
        1.0 + 1.53 * xi_inv ** 0.275 + 3.36 * xi_inv ** 0.198
    )
    nu = delta_sc / sig
    zp = 1.0 + z
    nu0 = (
        4.135
        - 0.564 * zp
        - 0.210 * zp ** 2
        + 0.0557 * zp ** 3
        - 0.00348 * zp ** 4
    )
    c0 = 3.395 * zp ** -0.215
    beta = 0.307 * zp ** 0.540
    g1 = 0.628 * zp ** -0.047
    g2 = 0.317 * zp ** -0.893
    return c0 * (nu / nu0) ** -g1 * (1.0 + (nu / nu0) ** (1.0 / beta)) ** (-beta * (g2 - g1))
```

- [ ] **Step 4: Run tests, expect pass**

Run:
```bash
micromamba run -n cosemu pytest tests/test_concentration.py -v
```
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/concentration.py tests/test_concentration.py
git commit -m "concentration: ludlow and duffy08 c-M relations"
```

---

## Task 4: `profiles.py` — `Profile` ABC and `NFWProfile`

**Files:**
- Create: `src/annyun/profiles.py`
- Create: `tests/test_profiles.py`

**Math:**

NFW number-density profile, truncated at R_h, normalized to unity:
- `r_s = R_h / c`
- `μ(c) = ln(1+c) − c/(1+c)`
- `u_r(r|M) = 1 / [4π r_s³ μ(c) · (r/r_s)(1 + r/r_s)²]` for `0 < r ≤ R_h`, else 0.

Fourier transform (Cooray & Sheth 2002, eq. 81; using `scipy.special.sici`):
- `η = k · r_s`
- `Si, Ci = sici((1+c)η)` and `sici(η)` (scipy returns Si, Ci tuple)
- `ū_k(k|M) = (1/μ(c)) · {sin(η)·[Si((1+c)η) − Si(η)]`
            `− sin(c η) / ((1+c)η)`
            `+ cos(η)·[Ci((1+c)η) − Ci(η)]}`

At k→0, `ū_k → 1`.

`Profile` instances are bound to a `c_model` (string) and `halo_def` (string). At construction time, given a `logM` grid, redshift, and cosmology, they can produce `c(M)`, `R_h(M)`, `u_r(r, logM)`, `ū_k(k, logM)`.

- [ ] **Step 1: Write failing tests**

`tests/test_profiles.py`:

```python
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
    r = np.logspace(-2, 0.5, 30)  # 0.01 to ~3 Mpc/h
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
    """∫_0^R_h 4π r² u(r) dr ≈ 1 by definition."""
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([13.0])
    c, R = p.c_and_R(logM, z=0.0, cosmo=cosmo)
    r = np.linspace(1e-4 * R[0], R[0], 10_000)
    u = p.u_r(r, logM, z=0.0, cosmo=cosmo)[0]
    integral = np.trapezoid(4 * np.pi * r ** 2 * u, r)
    assert integral == pytest.approx(1.0, rel=5e-3)


def test_nfw_u_k_low_k_limit(cosmo):
    """ū_k(k→0) → 1."""
    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([13.0])
    k = np.array([1e-5])
    uk = p.u_k(k, logM, z=0.0, cosmo=cosmo)
    assert uk.shape == (1, 1)
    assert uk[0, 0] == pytest.approx(1.0, rel=1e-4)


def test_nfw_u_k_matches_numerical_FT(cosmo):
    """Analytic ū_k(k) should match a direct 1D integral of u_r(r) j_0(kr) 4πr²."""
    from scipy.special import spherical_jn

    p = NFWProfile(c_model="duffy08", halo_def="200m")
    logM = np.array([13.0])
    c, R = p.c_and_R(logM, z=0.0, cosmo=cosmo)
    R_h = R[0]
    k_test = np.array([0.1, 1.0, 5.0])  # h/Mpc

    # high-resolution r grid for numerical FT
    r = np.linspace(1e-4 * R_h, R_h, 50_000)
    u = p.u_r(r, logM, z=0.0, cosmo=cosmo)[0]

    uk_analytic = p.u_k(k_test, logM, z=0.0, cosmo=cosmo)[0]
    # ũ(k) = ∫ 4π r² u(r) j_0(kr) dr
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
    # uk(k→0) ≈ 1; uk(k→large) → 0.
    assert uk[0] == pytest.approx(1.0, rel=1e-2)
    assert uk[-1] < 0.05
```

- [ ] **Step 2: Run tests, expect failure**

Run:
```bash
micromamba run -n cosemu pytest tests/test_profiles.py -v
```
Expected: ImportError.

- [ ] **Step 3: Implement `src/annyun/profiles.py`**

```python
"""Halo density profiles (number-density form, normalized to unity)."""

from abc import ABC, abstractmethod
import numpy as np
from scipy.special import sici

from .concentration import ludlow, duffy08
from .cosmology import halo_radius


_C_MODELS = {
    "ludlow": lambda M, z, cosmo, halo_def: ludlow(M, z, cosmo),
    "duffy08": lambda M, z, cosmo, halo_def: duffy08(M, z, cosmo, halo_def=halo_def),
}


class Profile(ABC):
    """Normalized halo density profile interface (number density per halo).

    Implementations expose `u_r(r, logM, z, cosmo)` returning shape (N_M, N_r),
    and `u_k(k, logM, z, cosmo)` returning shape (N_M, N_k). Both are
    dimensionless (in h-unit volumes).
    """

    @abstractmethod
    def c_and_R(self, logM, z, cosmo):
        """Return (c(M), R_h(M)) arrays, both shape (N_M,)."""

    @abstractmethod
    def u_r(self, r, logM, z, cosmo):
        """Real-space profile, shape (N_M, N_r)."""

    @abstractmethod
    def u_k(self, k, logM, z, cosmo):
        """Fourier-space profile, shape (N_M, N_k)."""


def _mu(c):
    return np.log1p(c) - c / (1.0 + c)


class NFWProfile(Profile):
    def __init__(self, c_model="duffy08", halo_def="200m"):
        if c_model not in _C_MODELS:
            raise ValueError(
                f"unknown c_model {c_model!r}; expected one of {list(_C_MODELS)}"
            )
        if halo_def not in {"200m", "200c", "vir"}:
            raise ValueError(
                f"unknown halo_def {halo_def!r}; expected '200m', '200c', or 'vir'"
            )
        self.c_model = c_model
        self.halo_def = halo_def

    def c_and_R(self, logM, z, cosmo):
        M = 10.0 ** np.asarray(logM)
        c = _C_MODELS[self.c_model](M, z, cosmo, self.halo_def)
        R = halo_radius(M, z, cosmo, halo_def=self.halo_def)
        return np.asarray(c), np.asarray(R)

    def u_r(self, r, logM, z, cosmo):
        c, R = self.c_and_R(logM, z, cosmo)  # (N_M,) each
        r_s = (R / c)[:, None]               # (N_M, 1)
        R_h = R[:, None]                     # (N_M, 1)
        mu_c = _mu(c)[:, None]               # (N_M, 1)
        r = np.asarray(r)[None, :]           # (1, N_r)

        x = r / r_s
        out = np.zeros((logM.size, r.size))
        # safe NFW evaluation only where 0 < r <= R_h
        mask = (r > 0) & (r <= R_h)
        # broadcast over (N_M, N_r)
        denom = 4.0 * np.pi * r_s ** 3 * mu_c * x * (1.0 + x) ** 2
        out = np.where(mask, 1.0 / denom, 0.0)
        return out

    def u_k(self, k, logM, z, cosmo):
        c, R = self.c_and_R(logM, z, cosmo)  # (N_M,)
        r_s = (R / c)[:, None]               # (N_M, 1)
        c_col = c[:, None]                   # (N_M, 1)
        mu_c = _mu(c)[:, None]               # (N_M, 1)
        k = np.asarray(k)[None, :]           # (1, N_k)

        eta = k * r_s                                       # (N_M, N_k)
        eta_safe = np.where(eta == 0, 1e-300, eta)          # avoid /0; replaced below
        eta_1pc = (1.0 + c_col) * eta_safe
        Si_e, Ci_e = sici(eta_safe)
        Si_1, Ci_1 = sici(eta_1pc)

        term_sin = np.sin(eta_safe) * (Si_1 - Si_e)
        term_csc = np.sin(c_col * eta_safe) / eta_1pc
        term_cos = np.cos(eta_safe) * (Ci_1 - Ci_e)

        uk = (term_sin - term_csc + term_cos) / mu_c
        # at k==0 the formula goes to 1 analytically; enforce
        uk = np.where(eta == 0, 1.0, uk)
        return uk
```

- [ ] **Step 4: Run tests, expect pass**

Run:
```bash
micromamba run -n cosemu pytest tests/test_profiles.py -v
```
Expected: all 8 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/profiles.py tests/test_profiles.py
git commit -m "profiles: Profile ABC and analytic NFW (u_r and u_k)"
```

---

## Task 5: `hod.py` — `HOD` ABC and `ZhengHOD`

**Files:**
- Create: `src/annyun/hod.py`
- Create: `tests/test_hod.py`

**Math (Zheng 2005):**

- `⟨N_c⟩(M) = ½ [1 + erf((logM − logM_cut) / (√2 σ))]`
- `⟨N_s⟩(M) = ⟨N_c⟩(M) · max(0, (M − κ M_cut) / M_1)^α`
- Factorial-moment defaults: `⟨N_c N_s⟩ = ⟨N_s⟩`, `⟨N_s(N_s−1)⟩ = ⟨N_s⟩²`.

- [ ] **Step 1: Write failing tests**

`tests/test_hod.py`:

```python
import numpy as np
import pytest
from scipy.special import erf
from annyun.hod import HOD, ZhengHOD


def test_hod_is_abc():
    with pytest.raises(TypeError):
        HOD()


@pytest.fixture
def zheng():
    return ZhengHOD(logMcut=12.0, logM1=13.5, alpha=1.0, sigma=0.3, kappa=1.0)


def test_zheng_N_c_at_cutoff(zheng):
    nc = zheng.N_c(np.array([12.0]))
    assert nc[0] == pytest.approx(0.5, rel=1e-10)


def test_zheng_N_c_monotone(zheng):
    logM = np.linspace(10, 15, 200)
    nc = zheng.N_c(logM)
    assert np.all(np.diff(nc) >= 0)


def test_zheng_N_c_limits(zheng):
    logM = np.array([5.0, 25.0])
    nc = zheng.N_c(logM)
    assert nc[0] == pytest.approx(0.0, abs=1e-10)
    assert nc[1] == pytest.approx(1.0, abs=1e-10)


def test_zheng_N_s_nonnegative(zheng):
    logM = np.linspace(10, 15, 200)
    ns = zheng.N_s(logM)
    assert np.all(ns >= 0)


def test_zheng_N_s_zero_below_kappa_Mcut(zheng):
    # κ M_cut = 1.0 * 10^12 → below logM=12 the satellite count must be 0.
    logM = np.array([10.0, 11.0, 11.9])
    ns = zheng.N_s(logM)
    np.testing.assert_array_equal(ns, np.zeros(3))


def test_zheng_N_s_power_law(zheng):
    # At high M, N_c ≈ 1, N_s ≈ ((M - κM_cut)/M_1)^α ≈ (M/M_1)^α
    logM = np.array([14.5])
    M = 10.0 ** logM
    M_cut = 10.0 ** 12.0
    M_1 = 10.0 ** 13.5
    expected = (M - M_cut) / M_1  # alpha = 1
    ns = zheng.N_s(logM)
    assert ns[0] == pytest.approx(expected[0], rel=1e-6)


def test_zheng_factorial_moments(zheng):
    logM = np.array([13.0, 14.0])
    ns = zheng.N_s(logM)
    np.testing.assert_allclose(zheng.NcNs(logM), ns)
    np.testing.assert_allclose(zheng.NsNs_minus_1(logM), ns ** 2)
```

- [ ] **Step 2: Run tests, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_hod.py -v
```
Expected: ImportError.

- [ ] **Step 3: Implement `src/annyun/hod.py`**

```python
"""Halo Occupation Distributions."""

from abc import ABC, abstractmethod
import numpy as np
from scipy.special import erf


class HOD(ABC):
    """Mean halo-occupation moments as functions of logM.

    Subclasses MUST implement `N_c(logM)` and `N_s(logM)`. Defaults for the
    factorial moments assume ≤1 central per halo (so ⟨N_c N_s⟩ = ⟨N_s⟩) and
    Poisson satellites (so ⟨N_s(N_s−1)⟩ = ⟨N_s⟩²). Override if needed.
    """

    @abstractmethod
    def N_c(self, logM): ...

    @abstractmethod
    def N_s(self, logM): ...

    def NcNs(self, logM):
        return self.N_s(logM)

    def NsNs_minus_1(self, logM):
        return self.N_s(logM) ** 2


class ZhengHOD(HOD):
    def __init__(self, logMcut, logM1, alpha, sigma, kappa=1.0):
        self.logMcut = float(logMcut)
        self.logM1 = float(logM1)
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.kappa = float(kappa)

    def N_c(self, logM):
        logM = np.asarray(logM, dtype=float)
        return 0.5 * (1.0 + erf((logM - self.logMcut) / (np.sqrt(2.0) * self.sigma)))

    def N_s(self, logM):
        logM = np.asarray(logM, dtype=float)
        M = 10.0 ** logM
        M_cut = 10.0 ** self.logMcut
        M_1 = 10.0 ** self.logM1
        diff = M - self.kappa * M_cut
        base = np.where(diff > 0, diff / M_1, 0.0)
        return self.N_c(logM) * base ** self.alpha
```

- [ ] **Step 4: Run tests, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_hod.py -v
```
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/hod.py tests/test_hod.py
git commit -m "hod: HOD ABC + Zheng05 implementation"
```

---

## Task 6: `ft.py` — mcfit wrappers

**Files:**
- Create: `src/annyun/ft.py`
- Create: `tests/test_ft.py`

mcfit's `xi2P` and `P2xi` take a log-spaced `r` (resp. `k`) and return a paired log-spaced `k` (resp. `r`) — the duality is `r_min * k_max = const`. We need wrappers that:
1. operate along an arbitrary axis (we'll FT along the last axis of a (N_M, N_M, N_r) cube)
2. return the paired conjugate grid in addition to the transformed array

mcfit signatures:
```python
from mcfit import xi2P, P2xi
H = xi2P(r, l=0, lowring=True)  # H is a callable; H(xi_r) returns (k, P_k)
```

- [ ] **Step 1: Write failing tests**

`tests/test_ft.py`:

```python
import numpy as np
import pytest
from annyun.ft import xi2pk_along_axis, pk2xi_along_axis, paired_k_from_r


def test_paired_k_from_r_returns_log_spaced_same_size():
    r = np.logspace(-2, 2, 128)
    k = paired_k_from_r(r)
    assert k.shape == r.shape
    # log spacing
    np.testing.assert_allclose(np.diff(np.log(k)), np.diff(np.log(k))[0], rtol=1e-10)


def test_xi2pk_roundtrip_on_known_gaussian():
    # xi(r) = exp(-r^2/2) ; this has a known analytic P(k) = (2π)^{3/2} exp(-k^2/2)
    # but mcfit accuracy isn't perfect at the edges — we test roundtrip instead.
    r = np.logspace(-2, 2, 256)
    xi = np.exp(-(r ** 2) / 2.0)
    k, Pk = xi2pk_along_axis(r, xi, axis=-1)
    r2, xi2 = pk2xi_along_axis(k, Pk, axis=-1)
    # mcfit returns r2 ≈ r (paired-paired-pairing should be original)
    np.testing.assert_allclose(r2, r, rtol=1e-10)
    # roundtrip mid-range accuracy ~1%
    mid = slice(64, -64)
    np.testing.assert_allclose(xi2[mid], xi[mid], rtol=1e-3, atol=1e-6)


def test_xi2pk_works_on_3d_cube():
    """Transform along the last axis of a (N_M, N_M, N_r) cube."""
    r = np.logspace(-2, 2, 128)
    # build a fake xi_hh cube: xi(r) * (1 + 0.1 * i + 0.05 * j)
    N_M = 3
    base = np.exp(-(r ** 2) / 2.0)
    factor = 1.0 + 0.1 * np.arange(N_M)[:, None] + 0.05 * np.arange(N_M)[None, :]
    xi_cube = factor[:, :, None] * base[None, None, :]
    k, Pk_cube = xi2pk_along_axis(r, xi_cube, axis=-1)
    assert Pk_cube.shape == (N_M, N_M, r.size)
    # Each (i,j) slice should equal `factor[i,j]` times the (i=0,j=0) result.
    Pk00 = Pk_cube[0, 0]
    for i in range(N_M):
        for j in range(N_M):
            np.testing.assert_allclose(Pk_cube[i, j], factor[i, j] * Pk00, rtol=1e-10)
```

- [ ] **Step 2: Run tests, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_ft.py -v
```
Expected: ImportError.

- [ ] **Step 3: Implement `src/annyun/ft.py`**

```python
"""mcfit-based Hankel transforms (real-space 2PCF ↔ Fourier power spectrum)."""

import numpy as np
from mcfit import xi2P, P2xi


def paired_k_from_r(r):
    """Return mcfit's paired log-spaced k grid for a given log-spaced r."""
    H = xi2P(np.asarray(r), l=0, lowring=True)
    k = H.y
    return np.asarray(k)


def paired_r_from_k(k):
    H = P2xi(np.asarray(k), l=0, lowring=True)
    r = H.y
    return np.asarray(r)


def _move_axis_to_last(a, axis):
    """Move `axis` to the last position; return (moved, perm) so we can undo."""
    a = np.asarray(a)
    ndim = a.ndim
    if axis < 0:
        axis = ndim + axis
    perm = [i for i in range(ndim) if i != axis] + [axis]
    return np.transpose(a, perm), perm


def _move_axis_back(a, perm):
    """Undo `_move_axis_to_last`."""
    inv = np.argsort(perm)
    return np.transpose(a, inv)


def xi2pk_along_axis(r, xi, axis=-1):
    """xi(r, ...) -> (k, P(k, ...)) along `axis`.

    Returns (k, P_k_array) where `k` is the mcfit-paired grid for `r`.
    """
    r = np.asarray(r)
    xi = np.asarray(xi)
    xi_moved, perm = _move_axis_to_last(xi, axis)
    flat = xi_moved.reshape(-1, r.size)
    H = xi2P(r, l=0, lowring=True)
    k = np.asarray(H.y)
    Pk = np.empty_like(flat)
    for i in range(flat.shape[0]):
        _, Pk[i] = H(flat[i], extrap=False)
    Pk_cube = Pk.reshape(xi_moved.shape)
    return k, _move_axis_back(Pk_cube, perm)


def pk2xi_along_axis(k, Pk, axis=-1):
    """P(k, ...) -> (r, xi(r, ...)) along `axis`."""
    k = np.asarray(k)
    Pk = np.asarray(Pk)
    Pk_moved, perm = _move_axis_to_last(Pk, axis)
    flat = Pk_moved.reshape(-1, k.size)
    H = P2xi(k, l=0, lowring=True)
    r = np.asarray(H.y)
    xi = np.empty_like(flat)
    for i in range(flat.shape[0]):
        _, xi[i] = H(flat[i], extrap=False)
    xi_cube = xi.reshape(Pk_moved.shape)
    return r, _move_axis_back(xi_cube, perm)
```

- [ ] **Step 4: Run tests, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_ft.py -v
```
Expected: all 3 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/ft.py tests/test_ft.py
git commit -m "ft: mcfit wrappers for axis-aware xi <-> P transforms"
```

---

## Task 7: `grids.py` and `result.py` — small utilities

**Files:**
- Create: `src/annyun/grids.py`
- Create: `src/annyun/result.py`
- Create: `tests/test_grids.py`

- [ ] **Step 1: Write failing tests**

`tests/test_grids.py`:

```python
import numpy as np
import pytest
from annyun.grids import is_log_spaced, validate_grids


def test_is_log_spaced_true():
    r = np.logspace(-2, 2, 50)
    assert is_log_spaced(r)


def test_is_log_spaced_false():
    r = np.linspace(0.01, 100, 50)
    assert not is_log_spaced(r)


def test_validate_grids_accepts_log_spaced():
    logM = np.linspace(11, 15, 10)
    r = np.logspace(-2, 1.5, 64)
    # No raise:
    validate_grids(logM=logM, r=r)


def test_validate_grids_rejects_nonmonotone_logM():
    bad = np.array([11.0, 13.0, 12.0])
    r = np.logspace(-2, 1.5, 64)
    with pytest.raises(ValueError, match="logM"):
        validate_grids(logM=bad, r=r)


def test_validate_grids_rejects_nonpositive_r():
    logM = np.linspace(11, 15, 10)
    bad = np.array([0.0, 0.1, 0.2])
    with pytest.raises(ValueError, match="r"):
        validate_grids(logM=logM, r=bad)


def test_validate_grids_warns_on_nonlog_r():
    logM = np.linspace(11, 15, 10)
    r = np.linspace(0.01, 100, 64)
    with pytest.warns(UserWarning, match="log-spaced"):
        validate_grids(logM=logM, r=r)
```

- [ ] **Step 2: Run tests, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_grids.py -v
```
Expected: ImportError.

- [ ] **Step 3: Implement `src/annyun/grids.py`**

```python
"""Grid validation utilities."""

import warnings
import numpy as np


def is_log_spaced(a, rtol=1e-6):
    """True if `a` is positive and uniformly spaced in log."""
    a = np.asarray(a, dtype=float)
    if a.size < 3 or np.any(a <= 0):
        return False
    d = np.diff(np.log(a))
    return np.allclose(d, d[0], rtol=rtol)


def validate_grids(*, logM, r, k=None):
    """Validate the user-provided grids; raise ValueError on hard errors and warn on soft ones."""
    logM = np.asarray(logM)
    r = np.asarray(r)
    if logM.ndim != 1 or logM.size < 2:
        raise ValueError("logM must be a 1D array with at least 2 entries")
    if np.any(np.diff(logM) <= 0):
        raise ValueError("logM must be strictly increasing")
    if r.ndim != 1 or r.size < 2:
        raise ValueError("r must be a 1D array with at least 2 entries")
    if np.any(r <= 0):
        raise ValueError("r entries must be strictly positive")
    if not is_log_spaced(r):
        warnings.warn(
            "r is not log-spaced; mcfit expects log spacing — accuracy may degrade",
            UserWarning,
            stacklevel=2,
        )
    if k is not None:
        k = np.asarray(k)
        if k.ndim != 1 or k.size < 2:
            raise ValueError("k must be a 1D array with at least 2 entries")
        if np.any(k <= 0):
            raise ValueError("k entries must be strictly positive")
        if not is_log_spaced(k):
            warnings.warn(
                "k is not log-spaced; mcfit expects log spacing — accuracy may degrade",
                UserWarning,
                stacklevel=2,
            )
```

- [ ] **Step 4: Implement `src/annyun/result.py`**

```python
"""Output container for HaloModel.galaxy_clustering."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClusteringResult:
    r: np.ndarray
    k: np.ndarray

    # number densities
    n_c: float
    n_s: float
    n_g: float
    f_c: float
    f_s: float

    # configuration-space components and total
    xi_gg: np.ndarray
    xi_1h_cs: np.ndarray
    xi_1h_ss: np.ndarray
    xi_2h_cc: np.ndarray
    xi_2h_cs: np.ndarray
    xi_2h_ss: np.ndarray

    # Fourier-space components and total
    P_gg: np.ndarray
    P_1h_cs: np.ndarray
    P_1h_ss: np.ndarray
    P_2h_cc: np.ndarray
    P_2h_cs: np.ndarray
    P_2h_ss: np.ndarray
```

- [ ] **Step 5: Run grid tests, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_grids.py -v
```
Expected: all 6 tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/annyun/grids.py src/annyun/result.py tests/test_grids.py
git commit -m "grids+result: validation helpers and ClusteringResult dataclass"
```

---

## Task 8: `kernels.py` — 1h kernels (`xi_1h_cs`, `xi_1h_ss`)

**Files:**
- Create: `src/annyun/kernels.py`
- Create: `tests/test_kernels.py`

**Math:**

- `xi_1h_cs(r) = (1 / (n_c · n_s)) · ∫ dlogM · (dn/dlogM) · ⟨N_c N_s⟩(M) · u_s(r|M)`
- `xi_1h_ss(r) = (1 / n_s²) · ∫ dlogM · (dn/dlogM) · ⟨N_s(N_s−1)⟩(M) · λ_ss(r|M)`

For trapezoidal integration on a logM grid we use `np.trapezoid` along axis 0.

- [ ] **Step 1: Write failing tests**

`tests/test_kernels.py`:

```python
import numpy as np
import pytest
from annyun.kernels import xi_1h_cs, xi_1h_ss


def test_xi_1h_cs_zero_for_zero_NcNs():
    logM = np.linspace(11, 15, 5)
    dn = np.ones_like(logM)
    NcNs = np.zeros_like(logM)
    u_s_r = np.ones((5, 10))
    out = xi_1h_cs(logM, dn, NcNs, u_s_r, n_c=1.0, n_s=1.0)
    np.testing.assert_array_equal(out, np.zeros(10))


def test_xi_1h_cs_one_mass_bin_limit():
    """If NcNs is a delta-like spike on one mass index and dn ≈ uniform, output ≈ u_s for that bin / norm."""
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 1.0, 1.0])
    # u_s differs per mass bin so we can identify which one was picked.
    u_s_r = np.array([
        [1.0, 2.0, 3.0],   # mass bin 0
        [10.0, 20.0, 30.0],  # mass bin 1
        [100.0, 200.0, 300.0],  # mass bin 2
    ])
    NcNs = np.array([0.0, 1.0, 0.0])
    n_c, n_s = 0.5, 0.5
    out = xi_1h_cs(logM, dn, NcNs, u_s_r, n_c=n_c, n_s=n_s)
    # Trapezoid with weights [0, 1, 0] on uniform logM (dx=1):
    # ∫ ≈ trapz([0*u0, 1*u1, 0*u2], dx=1) = 0.5*u1
    expected = (0.5 * u_s_r[1]) / (n_c * n_s)
    np.testing.assert_allclose(out, expected)


def test_xi_1h_cs_zero_n_c_returns_zeros():
    """Guarded division: if n_c == 0, result is zero (no centrals to pair with)."""
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 1.0, 1.0])
    NcNs = np.array([0.5, 1.0, 1.5])
    u_s_r = np.ones((3, 4))
    out = xi_1h_cs(logM, dn, NcNs, u_s_r, n_c=0.0, n_s=0.5)
    np.testing.assert_array_equal(out, np.zeros(4))


def test_xi_1h_ss_matches_hand_computation():
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 1.0])
    NsNs = np.array([0.0, 4.0, 9.0])
    lam = np.array([
        [0.1, 0.2],
        [1.0, 2.0],
        [10.0, 20.0],
    ])
    n_s = 0.5
    out = xi_1h_ss(logM, dn, NsNs, lam, n_s=n_s)
    # integrand[i,j] = dn[i] * NsNs[i] * lam[i,j]
    integrand = (dn * NsNs)[:, None] * lam
    expected = np.trapezoid(integrand, logM, axis=0) / n_s ** 2
    np.testing.assert_allclose(out, expected)
```

- [ ] **Step 2: Run tests, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_kernels.py -v
```
Expected: ImportError.

- [ ] **Step 3: Implement (initial) `src/annyun/kernels.py`**

```python
"""Stateless halo-model kernels — pure functions on numpy arrays.

Conventions
-----------
All mass integrals are trapezoidal on the provided `logM` grid (axis 0).
Shapes:
  logM        : (N_M,)
  dn_dlogM    : (N_M,)
  weight_M    : (N_M,) — e.g. N_c(M), NcNs(M), NsNs_m1(M)
  u_s_r       : (N_M, N_r)
  u_s_k       : (N_M, N_k)
  lambda_ss_r : (N_M, N_r)
  xi_hh       : (N_M, N_M, N_r)
  P_hh        : (N_M, N_M, N_k)
"""

import numpy as np


def _safe_inv(x):
    """Return 1/x but 0 where x == 0 (so kernels return zeros when no centrals/sats exist)."""
    return np.where(x == 0, 0.0, 1.0 / np.where(x == 0, 1.0, x))


def xi_1h_cs(logM, dn_dlogM, NcNs, u_s_r, n_c, n_s):
    """One-halo central-satellite term in r-space, shape (N_r,)."""
    weight = (dn_dlogM * NcNs)[:, None]            # (N_M, 1)
    integrand = weight * u_s_r                     # (N_M, N_r)
    integral = np.trapezoid(integrand, logM, axis=0)  # (N_r,)
    return integral * (_safe_inv(n_c) * _safe_inv(n_s))


def xi_1h_ss(logM, dn_dlogM, NsNs_m1, lambda_ss_r, n_s):
    """One-halo satellite-satellite term in r-space, shape (N_r,)."""
    weight = (dn_dlogM * NsNs_m1)[:, None]
    integrand = weight * lambda_ss_r
    integral = np.trapezoid(integrand, logM, axis=0)
    return integral * (_safe_inv(n_s) ** 2)
```

- [ ] **Step 4: Run tests, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_kernels.py -v
```
Expected: all 4 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/kernels.py tests/test_kernels.py
git commit -m "kernels: 1h_cs and 1h_ss mass integrals"
```

---

## Task 9: `kernels.py` — 2h kernels (`xi_2h_cc`, `P_2h_cs`, `P_2h_ss`)

**Files:**
- Modify: `src/annyun/kernels.py`
- Modify: `tests/test_kernels.py`

**Math:**

`xi_2h_cc(r) = (1/n_c²) · ∫∫ dlogM₁ dlogM₂ · (dn/dlogM)(M₁) · (dn/dlogM)(M₂) · N_c(M₁) · N_c(M₂) · ξ_hh(r|M₁,M₂)`

In Fourier space:
- `P_2h_cs(k) = (1 / (n_c · n_s)) · ∫∫ dlogM₁ dlogM₂ · (dn/dlogM)(M₁)·N_c(M₁) · (dn/dlogM)(M₂)·N_s(M₂)·ū_s(k|M₂) · P_hh(k|M₁,M₂)`
- `P_2h_ss(k) = (1 / n_s²) · ∫∫ dlogM₁ dlogM₂ · (dn/dlogM)(M₁)·N_s(M₁)·ū_s(k|M₁) · (dn/dlogM)(M₂)·N_s(M₂)·ū_s(k|M₂) · P_hh(k|M₁,M₂)`

Implementation: a `_double_mass_integral(logM, w1, w2, cube)` helper that computes `∫∫ dlogM₁ dlogM₂ · w1[i] · w2[j] · cube[i,j,:]` via two `np.trapezoid` calls along axes 0 and 1.

- [ ] **Step 1: Add failing tests to `tests/test_kernels.py`**

Append to `tests/test_kernels.py`:

```python
from annyun.kernels import xi_2h_cc, P_2h_cs, P_2h_ss


def test_xi_2h_cc_separable_check():
    """If xi_hh[i,j,r] = a(r) * b(i)*b(j), then xi_2h_cc(r) = (1/n_c^2) * (int_w_b)^2 * a(r)."""
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 3.0])
    Nc = np.array([0.5, 0.7, 0.9])
    b = np.array([0.1, 0.2, 0.4])  # bias-like per-mass factor
    a = np.array([1.0, 2.0, 3.0, 4.0])  # r-dependence
    xi_hh = (b[:, None, None] * b[None, :, None]) * a[None, None, :]

    n_c = 1.234
    out = xi_2h_cc(logM, dn, Nc, xi_hh, n_c=n_c)

    w = dn * Nc * b  # (N_M,)
    W = np.trapezoid(w, logM)  # ∫ dlogM dn Nc b
    expected = (W ** 2) * a / n_c ** 2
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_P_2h_cs_separable_check():
    """Analogous separable test for cs (asymmetric: N_c on one side, N_s*u on the other)."""
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 3.0])
    Nc = np.array([0.5, 0.7, 0.9])
    Ns = np.array([0.0, 1.5, 4.0])
    u_s_k = np.array([
        [0.9, 0.5, 0.1],
        [0.95, 0.6, 0.2],
        [1.0, 0.7, 0.3],
    ])  # (N_M, N_k)
    # separable P_hh: b_i * b_j * a(k)
    b = np.array([0.1, 0.2, 0.4])
    a = np.array([10.0, 20.0, 30.0])
    P_hh = (b[:, None, None] * b[None, :, None]) * a[None, None, :]
    n_c, n_s = 0.8, 1.2

    out = P_2h_cs(logM, dn, Nc, Ns, u_s_k, P_hh, n_c=n_c, n_s=n_s)

    w1 = dn * Nc * b  # (N_M,)
    # w2 depends on k because u_s_k does:
    # full integrand = w1[i] * (dn[j]*Ns[j]*u_s_k[j,k]*b[j]) * a[k] → factorize
    W1 = np.trapezoid(w1, logM)  # scalar
    inner = (dn * Ns * b)[:, None] * u_s_k  # (N_M, N_k)
    W2_k = np.trapezoid(inner, logM, axis=0)  # (N_k,)
    expected = W1 * W2_k * a / (n_c * n_s)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_P_2h_ss_symmetric_separable_check():
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 3.0])
    Ns = np.array([0.0, 1.5, 4.0])
    u_s_k = np.array([
        [0.9, 0.5, 0.1],
        [0.95, 0.6, 0.2],
        [1.0, 0.7, 0.3],
    ])
    b = np.array([0.1, 0.2, 0.4])
    a = np.array([10.0, 20.0, 30.0])
    P_hh = (b[:, None, None] * b[None, :, None]) * a[None, None, :]
    n_s = 1.2

    out = P_2h_ss(logM, dn, Ns, u_s_k, P_hh, n_s=n_s)

    inner = (dn * Ns * b)[:, None] * u_s_k
    W = np.trapezoid(inner, logM, axis=0)  # (N_k,)
    expected = W ** 2 * a / n_s ** 2
    np.testing.assert_allclose(out, expected, rtol=1e-12)
```

- [ ] **Step 2: Run new tests, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_kernels.py -v
```
Expected: failures on the three new tests (ImportError on `xi_2h_cc`, `P_2h_cs`, `P_2h_ss`).

- [ ] **Step 3: Extend `src/annyun/kernels.py`**

Append the following at the bottom of `src/annyun/kernels.py`:

```python
def _double_mass_integral(logM, w1, w2, cube):
    """∫∫ dlogM1 dlogM2 · w1[i] * w2[j] * cube[i, j, :]  → shape (cube.shape[2],).

    `w1` is (N_M,) or (N_M, N_x); `w2` is (N_M,) or (N_M, N_x). Cube is (N_M, N_M, N_x).
    """
    w1 = np.asarray(w1)
    w2 = np.asarray(w2)
    if w1.ndim == 1:
        w1 = w1[:, None]   # (N_M, 1)
    if w2.ndim == 1:
        w2 = w2[:, None]   # (N_M, 1)
    # integrand[i, j, x] = w1[i, x] * w2[j, x] * cube[i, j, x]
    integrand = w1[:, None, :] * w2[None, :, :] * cube
    inner = np.trapezoid(integrand, logM, axis=1)  # integrate over j → (N_M, N_x)
    return np.trapezoid(inner, logM, axis=0)       # integrate over i → (N_x,)


def xi_2h_cc(logM, dn_dlogM, N_c, xi_hh, n_c):
    """Two-halo central-central term in r-space, shape (N_r,)."""
    w = dn_dlogM * N_c                                  # (N_M,)
    integral = _double_mass_integral(logM, w, w, xi_hh)  # (N_r,)
    inv = _safe_inv(n_c)
    return integral * inv * inv


def P_2h_cs(logM, dn_dlogM, N_c, N_s, u_s_k, P_hh, n_c, n_s):
    """Two-halo central-satellite term in k-space, shape (N_k,)."""
    w1 = dn_dlogM * N_c                                 # (N_M,)
    w2 = (dn_dlogM * N_s)[:, None] * u_s_k              # (N_M, N_k)
    integral = _double_mass_integral(logM, w1, w2, P_hh)  # (N_k,)
    return integral * (_safe_inv(n_c) * _safe_inv(n_s))


def P_2h_ss(logM, dn_dlogM, N_s, u_s_k, P_hh, n_s):
    """Two-halo satellite-satellite term in k-space, shape (N_k,)."""
    w = (dn_dlogM * N_s)[:, None] * u_s_k               # (N_M, N_k)
    integral = _double_mass_integral(logM, w, w, P_hh)  # (N_k,)
    inv = _safe_inv(n_s)
    return integral * inv * inv
```

- [ ] **Step 4: Run all kernel tests, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_kernels.py -v
```
Expected: all 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/kernels.py tests/test_kernels.py
git commit -m "kernels: 2h cc/cs/ss double-mass integrals"
```

---

## Task 10: `halo_model.py` — constructor + eager precompute

**Files:**
- Create: `src/annyun/halo_model.py`
- Create: `tests/test_halo_model.py`

- [ ] **Step 1: Write failing tests**

`tests/test_halo_model.py`:

```python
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
    """Tiny but well-formed inputs for shape-checking."""
    logM = np.linspace(11.5, 14.5, 6)
    r = np.logspace(-1.5, 1.5, 64)
    dn = 1e-3 * 10.0 ** (-logM)  # arbitrary monotone-decreasing HMF
    # Build a separable xi_hh = b_i*b_j*a(r) with mild positive values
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
    bad["xi_hh"] = np.zeros((5, 5, 64))  # wrong N_M
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    with pytest.raises(ValueError, match="xi_hh"):
        HaloModel(profile=profile, **bad)


def test_halo_model_rejects_bad_dn_shape(small_inputs):
    bad = small_inputs.copy()
    bad["dn_dlogM"] = np.zeros(5)  # wrong size
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    with pytest.raises(ValueError, match="dn_dlogM"):
        HaloModel(profile=profile, **bad)


def test_halo_model_default_k_is_paired_with_r(small_inputs):
    from annyun.ft import paired_k_from_r
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **small_inputs)
    np.testing.assert_allclose(hm.k, paired_k_from_r(small_inputs["r"]))
```

- [ ] **Step 2: Run tests, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_halo_model.py -v
```
Expected: ImportError on `annyun.halo_model`.

- [ ] **Step 3: Implement `src/annyun/halo_model.py`** (constructor only — no `galaxy_clustering` yet)

```python
"""HaloModel orchestrator: ingest user arrays, precompute derived quantities."""

import warnings
import numpy as np

from .ft import xi2pk_along_axis, pk2xi_along_axis, paired_k_from_r
from .grids import validate_grids
from .profiles import Profile


class HaloModel:
    """One redshift, one cosmology, one logM grid — all derived quantities eager-cached.

    Parameters
    ----------
    cosmo : astropy FlatLambdaCDM (or compatible)
    z : float
    logM : (N_M,)
    dn_dlogM : (N_M,)  HMF on the logM grid, (Mpc/h)^-3
    r : (N_r,)  log-spaced, comoving Mpc/h
    xi_hh : (N_M, N_M, N_r)  symmetric in axes 0,1
    profile : `Profile` instance
    k : (N_k,) optional; defaults to mcfit-paired grid from `r`.
    """

    def __init__(self, *, cosmo, z, logM, dn_dlogM, r, xi_hh, profile, k=None):
        validate_grids(logM=logM, r=r, k=k)
        logM = np.asarray(logM, dtype=float)
        dn_dlogM = np.asarray(dn_dlogM, dtype=float)
        r = np.asarray(r, dtype=float)
        xi_hh = np.asarray(xi_hh, dtype=float)

        N_M = logM.size
        N_r = r.size
        if dn_dlogM.shape != (N_M,):
            raise ValueError(f"dn_dlogM has shape {dn_dlogM.shape}; expected ({N_M},)")
        if xi_hh.shape != (N_M, N_M, N_r):
            raise ValueError(
                f"xi_hh has shape {xi_hh.shape}; expected ({N_M}, {N_M}, {N_r})"
            )
        if not isinstance(profile, Profile):
            raise TypeError("profile must be an annyun.Profile instance")
        if np.any(dn_dlogM < 0):
            warnings.warn("dn_dlogM has negative entries", UserWarning, stacklevel=2)

        # symmetrize xi_hh (tolerance check)
        sym = 0.5 * (xi_hh + xi_hh.transpose(1, 0, 2))
        asym = np.max(np.abs(xi_hh - sym))
        scale = np.max(np.abs(xi_hh)) + 1e-300
        if asym / scale > 1e-3:
            raise ValueError(
                f"xi_hh asymmetric beyond tolerance: max|delta|/max|xi| = {asym/scale:.2e}"
            )
        xi_hh = sym

        # Default k = mcfit-paired conjugate of r
        if k is None:
            k = paired_k_from_r(r)
        else:
            k = np.asarray(k, dtype=float)

        # eager precompute -------------------------------------------------
        c_arr, R_h_arr = profile.c_and_R(logM, z, cosmo)            # (N_M,) each
        u_s_r = profile.u_r(r, logM, z, cosmo)                       # (N_M, N_r)
        u_s_k = profile.u_k(k, logM, z, cosmo)                       # (N_M, N_k)

        # P_hh(k|M1,M2) from xi_hh via FT along the r-axis
        k_paired, P_hh_k = xi2pk_along_axis(r, xi_hh, axis=-1)
        # If user supplied a custom k, interpolate (log–log linear) onto it.
        if not np.allclose(k_paired, k):
            log_k_paired = np.log(k_paired)
            log_k = np.log(k)
            # interpolate along last axis for each (i, j)
            P_hh_k_interp = np.empty((N_M, N_M, k.size))
            for i in range(N_M):
                for j in range(N_M):
                    P_hh_k_interp[i, j] = np.interp(log_k, log_k_paired, P_hh_k[i, j])
            P_hh_k = P_hh_k_interp

        # lambda_ss(r) = mcfit pk2xi of u_s_k^2 along the k-axis
        # but we need r to match the user-grid; if k is the paired grid of r
        # this returns r_paired = r exactly.
        r_paired, lambda_ss_r = pk2xi_along_axis(k, u_s_k ** 2, axis=-1)
        if not np.allclose(r_paired, r):
            log_r_paired = np.log(r_paired)
            log_r = np.log(r)
            lam_interp = np.empty((N_M, r.size))
            for i in range(N_M):
                lam_interp[i] = np.interp(log_r, log_r_paired, lambda_ss_r[i])
            lambda_ss_r = lam_interp

        # store --------------------------------------------------------------
        self.cosmo = cosmo
        self.z = z
        self.logM = logM
        self.dn_dlogM = dn_dlogM
        self.r = r
        self.k = k
        self.xi_hh = xi_hh
        self.profile = profile
        self.c_arr = c_arr
        self.R_h_arr = R_h_arr
        self.u_s_r = u_s_r
        self.u_s_k = u_s_k
        self.lambda_ss_r = lambda_ss_r
        self.P_hh_k = P_hh_k
```

- [ ] **Step 4: Run tests, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_halo_model.py -v
```
Expected: all 4 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/annyun/halo_model.py tests/test_halo_model.py
git commit -m "halo_model: constructor with eager precompute of derived ingredients"
```

---

## Task 11: `halo_model.py` — `number_densities` and `galaxy_clustering`

**Files:**
- Modify: `src/annyun/halo_model.py`
- Modify: `tests/test_halo_model.py`
- Modify: `src/annyun/__init__.py` (public re-exports)

- [ ] **Step 1: Add failing tests**

Append to `tests/test_halo_model.py`:

```python
from annyun.hod import ZhengHOD
from annyun.result import ClusteringResult


@pytest.fixture
def hm_and_hod(small_inputs):
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **small_inputs)
    hod = ZhengHOD(logMcut=12.5, logM1=13.7, alpha=1.0, sigma=0.3, kappa=1.0)
    return hm, hod


def test_number_densities_positive(hm_and_hod):
    hm, hod = hm_and_hod
    n_c, n_s, n_g = hm.number_densities(hod)
    assert n_c > 0
    assert n_s > 0
    assert n_g == pytest.approx(n_c + n_s, rel=1e-12)


def test_galaxy_clustering_returns_result(hm_and_hod):
    hm, hod = hm_and_hod
    res = hm.galaxy_clustering(hod)
    assert isinstance(res, ClusteringResult)
    assert res.xi_gg.shape == hm.r.shape
    assert res.P_gg.shape == hm.k.shape
    # all per-component arrays have matching shapes
    for arr_name in (
        "xi_1h_cs", "xi_1h_ss", "xi_2h_cc", "xi_2h_cs", "xi_2h_ss"
    ):
        assert getattr(res, arr_name).shape == hm.r.shape
    for arr_name in (
        "P_1h_cs", "P_1h_ss", "P_2h_cc", "P_2h_cs", "P_2h_ss"
    ):
        assert getattr(res, arr_name).shape == hm.k.shape


def test_galaxy_clustering_sum_of_components(hm_and_hod):
    """xi_gg = f_c^2 xi_2h_cc + 2 f_c f_s (xi_1h_cs + xi_2h_cs) + f_s^2 (xi_1h_ss + xi_2h_ss)."""
    hm, hod = hm_and_hod
    res = hm.galaxy_clustering(hod)
    f_c, f_s = res.f_c, res.f_s
    rebuilt_xi = (
        f_c ** 2 * res.xi_2h_cc
        + 2.0 * f_c * f_s * (res.xi_1h_cs + res.xi_2h_cs)
        + f_s ** 2 * (res.xi_1h_ss + res.xi_2h_ss)
    )
    np.testing.assert_allclose(res.xi_gg, rebuilt_xi, rtol=1e-12, atol=1e-300)
    rebuilt_P = (
        f_c ** 2 * res.P_2h_cc
        + 2.0 * f_c * f_s * (res.P_1h_cs + res.P_2h_cs)
        + f_s ** 2 * (res.P_1h_ss + res.P_2h_ss)
    )
    np.testing.assert_allclose(res.P_gg, rebuilt_P, rtol=1e-12, atol=1e-300)


def test_galaxy_clustering_all_centrals_limit(small_inputs):
    """σ→very small, α=0 (no Ns since (M-κMcut)^0 * Nc has the (M-κMcut)>0 mask…)
    Actually the cleanest 'all-centrals' is a HOD with N_s ≡ 0.
    """
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(profile=profile, **small_inputs)

    class CentralOnly(ZhengHOD):
        def N_s(self, logM):
            return np.zeros_like(np.asarray(logM, dtype=float))

    hod = CentralOnly(logMcut=12.5, logM1=99.0, alpha=1.0, sigma=0.3)
    res = hm.galaxy_clustering(hod)
    # No satellites → f_s = 0, all xi-components with N_s factors → 0
    assert res.f_s == 0.0
    assert res.f_c == 1.0
    np.testing.assert_array_equal(res.xi_1h_cs, np.zeros_like(res.xi_1h_cs))
    np.testing.assert_array_equal(res.xi_1h_ss, np.zeros_like(res.xi_1h_ss))
    np.testing.assert_array_equal(res.xi_2h_cs, np.zeros_like(res.xi_2h_cs))
    np.testing.assert_array_equal(res.xi_2h_ss, np.zeros_like(res.xi_2h_ss))
    # xi_gg should equal xi_2h_cc exactly (f_c=1)
    np.testing.assert_allclose(res.xi_gg, res.xi_2h_cc, rtol=1e-12)
```

- [ ] **Step 2: Run tests, expect failure**

```bash
micromamba run -n cosemu pytest tests/test_halo_model.py -v
```
Expected: failures (`HaloModel` has no `number_densities` / `galaxy_clustering`).

- [ ] **Step 3: Extend `src/annyun/halo_model.py`**

Add these imports at the top (next to the existing ones):

```python
from .kernels import xi_1h_cs, xi_1h_ss, xi_2h_cc, P_2h_cs, P_2h_ss
from .result import ClusteringResult
```

Append these methods to the `HaloModel` class:

```python
    def number_densities(self, hod):
        """Return (n_c, n_s, n_g) for this HOD."""
        N_c = hod.N_c(self.logM)
        N_s = hod.N_s(self.logM)
        n_c = float(np.trapezoid(self.dn_dlogM * N_c, self.logM))
        n_s = float(np.trapezoid(self.dn_dlogM * N_s, self.logM))
        return n_c, n_s, n_c + n_s

    def galaxy_clustering(self, hod):
        """Compute totals and per-component breakdown of galaxy clustering."""
        N_c = hod.N_c(self.logM)
        N_s = hod.N_s(self.logM)
        NcNs = hod.NcNs(self.logM)
        NsNs_m1 = hod.NsNs_minus_1(self.logM)

        n_c, n_s, n_g = self.number_densities(hod)
        f_c = n_c / n_g if n_g > 0 else 0.0
        f_s = n_s / n_g if n_g > 0 else 0.0

        # 1h terms in r-space
        xi_1cs = xi_1h_cs(self.logM, self.dn_dlogM, NcNs, self.u_s_r, n_c=n_c, n_s=n_s)
        xi_1ss = xi_1h_ss(self.logM, self.dn_dlogM, NsNs_m1, self.lambda_ss_r, n_s=n_s)

        # 2h_cc in r-space
        xi_2cc = xi_2h_cc(self.logM, self.dn_dlogM, N_c, self.xi_hh, n_c=n_c)

        # 2h cs/ss in k-space (most natural)
        P_2cs = P_2h_cs(self.logM, self.dn_dlogM, N_c, N_s, self.u_s_k, self.P_hh_k,
                       n_c=n_c, n_s=n_s)
        P_2ss = P_2h_ss(self.logM, self.dn_dlogM, N_s, self.u_s_k, self.P_hh_k,
                       n_s=n_s)

        # FT each component to fill out the other domain
        _, P_1cs = xi2pk_along_axis(self.r, xi_1cs)
        _, P_1ss = xi2pk_along_axis(self.r, xi_1ss)
        _, P_2cc = xi2pk_along_axis(self.r, xi_2cc)
        _, xi_2cs = pk2xi_along_axis(self.k, P_2cs)
        _, xi_2ss = pk2xi_along_axis(self.k, P_2ss)

        # interpolate FT outputs onto user grids if needed (cheap on 1D arrays)
        P_1cs = self._regrid_k(P_1cs)
        P_1ss = self._regrid_k(P_1ss)
        P_2cc = self._regrid_k(P_2cc)
        xi_2cs = self._regrid_r(xi_2cs)
        xi_2ss = self._regrid_r(xi_2ss)

        # combine totals
        xi_gg = (
            f_c ** 2 * xi_2cc
            + 2.0 * f_c * f_s * (xi_1cs + xi_2cs)
            + f_s ** 2 * (xi_1ss + xi_2ss)
        )
        P_gg = (
            f_c ** 2 * P_2cc
            + 2.0 * f_c * f_s * (P_1cs + P_2cs)
            + f_s ** 2 * (P_1ss + P_2ss)
        )

        return ClusteringResult(
            r=self.r, k=self.k,
            n_c=n_c, n_s=n_s, n_g=n_g, f_c=f_c, f_s=f_s,
            xi_gg=xi_gg,
            xi_1h_cs=xi_1cs, xi_1h_ss=xi_1ss,
            xi_2h_cc=xi_2cc, xi_2h_cs=xi_2cs, xi_2h_ss=xi_2ss,
            P_gg=P_gg,
            P_1h_cs=P_1cs, P_1h_ss=P_1ss,
            P_2h_cc=P_2cc, P_2h_cs=P_2cs, P_2h_ss=P_2ss,
        )

    def _regrid_k(self, arr):
        """If the FT returned a paired k-grid that differs from self.k, interp."""
        paired = paired_k_from_r(self.r)
        if np.allclose(paired, self.k):
            return arr
        return np.interp(np.log(self.k), np.log(paired), arr)

    def _regrid_r(self, arr):
        """If the FT returned a paired r-grid that differs from self.r, interp."""
        from .ft import paired_r_from_k
        paired = paired_r_from_k(self.k)
        if np.allclose(paired, self.r):
            return arr
        return np.interp(np.log(self.r), np.log(paired), arr)
```

- [ ] **Step 4: Update `src/annyun/__init__.py`** to re-export the public API

Replace the contents of `src/annyun/__init__.py` with:

```python
"""annyun: halo model + HOD for real-space galaxy clustering."""

__version__ = "0.1.0"

from .halo_model import HaloModel
from .hod import HOD, ZhengHOD
from .profiles import Profile, NFWProfile
from .result import ClusteringResult
from . import cosmology, concentration, kernels, ft, grids

__all__ = [
    "HaloModel",
    "HOD",
    "ZhengHOD",
    "Profile",
    "NFWProfile",
    "ClusteringResult",
    "cosmology",
    "concentration",
    "kernels",
    "ft",
    "grids",
]
```

- [ ] **Step 5: Run all tests, expect pass**

```bash
micromamba run -n cosemu pytest -v
```
Expected: every test in the repo passes.

- [ ] **Step 6: Commit**

```bash
git add src/annyun/halo_model.py src/annyun/__init__.py tests/test_halo_model.py
git commit -m "halo_model: number_densities and galaxy_clustering with full decomposition"
```

---

## Task 12: Integration test — large-r linear-bias limit

This integration test catches *signs* and *factor-of-2 bugs* in the 2h_cc kernel that the separable tests in Task 9 don't.

**Setup:** craft a `xi_hh` with linear-bias structure — `xi_hh(r|M_1,M_2) = b(M_1)·b(M_2)·xi_mm(r)` for a chosen `b(M)` array and `xi_mm(r)` — then a Zheng HOD where `N_c(M) ≈ 1` for M above a threshold and `N_s = 0`. The expected `xi_gg(r) → b_g²·xi_mm(r)` with `b_g = ∫ dlogM (dn/dlogM) N_c b(M) / n_c`.

**Files:**
- Modify: `tests/test_halo_model.py`

- [ ] **Step 1: Append the integration test**

```python
def test_linear_bias_limit_large_r(cosmo):
    """At large r and centrals-only, xi_gg → b_g^2 * xi_mm(r)."""
    logM = np.linspace(12.0, 15.0, 20)
    # arbitrary positive HMF + arbitrary positive linear-bias array
    M = 10.0 ** logM
    dn = 1e-2 * (M / 1e13) ** -1.0  # ~ (Mpc/h)^-3
    b = 1.0 + 0.3 * (logM - 13.0)   # b ~ 1 at logM=13, ~ 1.6 at logM=15
    # smooth, monotone xi_mm > 0 on a wide log-r grid
    r = np.logspace(-1, 2, 256)
    xi_mm = 30.0 * (r / 5.0) ** -1.8 * np.exp(-r / 30.0)
    xi_hh = (b[:, None, None] * b[None, :, None]) * xi_mm[None, None, :]

    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    hm = HaloModel(cosmo=cosmo, z=0.0, logM=logM, dn_dlogM=dn, r=r,
                   xi_hh=xi_hh, profile=profile)

    class CentralOnly:
        def N_c(self_, lm):
            # sharp threshold for cleanliness
            return (lm >= 13.0).astype(float)
        def N_s(self_, lm):
            return np.zeros_like(np.asarray(lm, dtype=float))
        def NcNs(self_, lm):
            return self_.N_s(lm)
        def NsNs_minus_1(self_, lm):
            return self_.N_s(lm) ** 2

    hod = CentralOnly()
    res = hm.galaxy_clustering(hod)

    # bg = ∫ dlogM dn Nc b / n_c
    Nc = hod.N_c(logM)
    n_c = np.trapezoid(dn * Nc, logM)
    bg = np.trapezoid(dn * Nc * b, logM) / n_c

    expected = bg ** 2 * xi_mm
    # check at large-ish r — accept ~5%; small-r differs because we sharply
    # masked N_c at the bin edge (trapezoid + sharp step ≠ analytic).
    large_r_mask = (r > 5.0) & (r < 50.0)
    np.testing.assert_allclose(
        res.xi_gg[large_r_mask], expected[large_r_mask], rtol=0.05
    )
```

- [ ] **Step 2: Run, expect pass**

```bash
micromamba run -n cosemu pytest tests/test_halo_model.py::test_linear_bias_limit_large_r -v
```
Expected: pass.

- [ ] **Step 3: Commit**

```bash
git add tests/test_halo_model.py
git commit -m "test: linear-bias limit at large r for centrals-only HOD"
```

---

## Task 13: Example notebook

**Files:**
- Create: `examples/demo.ipynb`

The notebook should not depend on `halocat` skills — it must be runnable in any cosemu environment. We'll **build a toy ingredient set** inline so the notebook is reproducible.

- [ ] **Step 1: Create `examples/demo.ipynb`**

Build the notebook from JSON. The simplest is to write a one-shot Python script that constructs an `.ipynb` skeleton with these cells in order:

**Cell 1 (markdown):**
```
# annyun demo

Build a toy ingredient set (HMF, ξ_hh with linear-bias structure, NFW profile),
run `HaloModel.galaxy_clustering` with a Zheng HOD, plot ξ_gg(r) with the
per-component decomposition.
```

**Cell 2 (code):**
```python
import numpy as np
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
from annyun import HaloModel, ZhengHOD, NFWProfile
```

**Cell 3 (code) — toy ingredients:**
```python
cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
z = 0.0

logM = np.linspace(11.5, 15.0, 25)
M = 10.0 ** logM
# toy HMF: Schechter-like power-law cutoff
dn_dlogM = 1e-2 * (M / 1e13) ** -0.9 * np.exp(-M / 1e15)

# toy linear bias + xi_mm
b = 1.0 + 0.5 * (logM - 13.0).clip(min=0)
r = np.logspace(-1, 1.8, 256)
xi_mm = 30.0 * (r / 5.0) ** -1.8 * np.exp(-r / 30.0)
xi_hh = (b[:, None, None] * b[None, :, None]) * xi_mm[None, None, :]

profile = NFWProfile(c_model="duffy08", halo_def="200m")
hm = HaloModel(cosmo=cosmo, z=z, logM=logM, dn_dlogM=dn_dlogM,
               r=r, xi_hh=xi_hh, profile=profile)
print("n_M, n_r, n_k =", logM.size, r.size, hm.k.size)
```

**Cell 4 (code) — pick HOD + compute:**
```python
hod = ZhengHOD(logMcut=12.7, logM1=13.8, alpha=1.0, sigma=0.3, kappa=1.0)
res = hm.galaxy_clustering(hod)
print(f"n_c = {res.n_c:.3e}, n_s = {res.n_s:.3e}, n_g = {res.n_g:.3e}")
print(f"f_c = {res.f_c:.3f}, f_s = {res.f_s:.3f}")
```

**Cell 5 (code) — plot ξ_gg(r) and components:**
```python
fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(res.r, res.xi_gg, "k-", lw=2.5, label="total")
ax.loglog(res.r, res.f_c**2 * res.xi_2h_cc, label=r"$f_c^2\,\xi_{cc}^{2h}$")
ax.loglog(res.r, 2 * res.f_c * res.f_s * res.xi_1h_cs, label=r"$2 f_c f_s\,\xi_{cs}^{1h}$")
ax.loglog(res.r, 2 * res.f_c * res.f_s * res.xi_2h_cs, label=r"$2 f_c f_s\,\xi_{cs}^{2h}$")
ax.loglog(res.r, res.f_s**2 * res.xi_1h_ss, label=r"$f_s^2\,\xi_{ss}^{1h}$")
ax.loglog(res.r, res.f_s**2 * res.xi_2h_ss, label=r"$f_s^2\,\xi_{ss}^{2h}$")
ax.set_xlabel(r"$r$ [Mpc/h]"); ax.set_ylabel(r"$\xi_{gg}(r)$")
ax.legend(); plt.tight_layout(); plt.show()
```

**Cell 6 (code) — plot P_gg(k):**
```python
fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(res.k, np.abs(res.P_gg), "k-", lw=2.5, label="|P_gg|")
ax.set_xlabel(r"$k$ [h/Mpc]"); ax.set_ylabel(r"$P_{gg}(k)$")
ax.legend(); plt.tight_layout(); plt.show()
```

To produce the file, run this Python snippet (the agent can copy-paste it into a script and execute):

```python
import json, pathlib

cells_md = [
    "# annyun demo\n\nBuild a toy ingredient set (HMF, ξ_hh with linear-bias structure, NFW profile), "
    "run `HaloModel.galaxy_clustering` with a Zheng HOD, plot ξ_gg(r) with the per-component decomposition.\n",
]

cells_code = [
"""import numpy as np
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
from annyun import HaloModel, ZhengHOD, NFWProfile
""",
"""cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
z = 0.0

logM = np.linspace(11.5, 15.0, 25)
M = 10.0 ** logM
dn_dlogM = 1e-2 * (M / 1e13) ** -0.9 * np.exp(-M / 1e15)

b = 1.0 + 0.5 * (logM - 13.0).clip(min=0)
r = np.logspace(-1, 1.8, 256)
xi_mm = 30.0 * (r / 5.0) ** -1.8 * np.exp(-r / 30.0)
xi_hh = (b[:, None, None] * b[None, :, None]) * xi_mm[None, None, :]

profile = NFWProfile(c_model="duffy08", halo_def="200m")
hm = HaloModel(cosmo=cosmo, z=z, logM=logM, dn_dlogM=dn_dlogM,
               r=r, xi_hh=xi_hh, profile=profile)
print("n_M, n_r, n_k =", logM.size, r.size, hm.k.size)
""",
"""hod = ZhengHOD(logMcut=12.7, logM1=13.8, alpha=1.0, sigma=0.3, kappa=1.0)
res = hm.galaxy_clustering(hod)
print(f"n_c = {res.n_c:.3e}, n_s = {res.n_s:.3e}, n_g = {res.n_g:.3e}")
print(f"f_c = {res.f_c:.3f}, f_s = {res.f_s:.3f}")
""",
"""fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(res.r, res.xi_gg, "k-", lw=2.5, label="total")
ax.loglog(res.r, res.f_c**2 * res.xi_2h_cc, label=r"$f_c^2\\,\\xi_{cc}^{2h}$")
ax.loglog(res.r, 2 * res.f_c * res.f_s * res.xi_1h_cs, label=r"$2 f_c f_s\\,\\xi_{cs}^{1h}$")
ax.loglog(res.r, 2 * res.f_c * res.f_s * res.xi_2h_cs, label=r"$2 f_c f_s\\,\\xi_{cs}^{2h}$")
ax.loglog(res.r, res.f_s**2 * res.xi_1h_ss, label=r"$f_s^2\\,\\xi_{ss}^{1h}$")
ax.loglog(res.r, res.f_s**2 * res.xi_2h_ss, label=r"$f_s^2\\,\\xi_{ss}^{2h}$")
ax.set_xlabel(r"$r$ [Mpc/h]"); ax.set_ylabel(r"$\\xi_{gg}(r)$")
ax.legend(); plt.tight_layout(); plt.show()
""",
"""fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(res.k, np.abs(res.P_gg), "k-", lw=2.5, label="|P_gg|")
ax.set_xlabel(r"$k$ [h/Mpc]"); ax.set_ylabel(r"$P_{gg}(k)$")
ax.legend(); plt.tight_layout(); plt.show()
""",
]

cells = []
for md in cells_md:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)})
for code in cells_code:
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "execution_count": None,
        "source": code.splitlines(keepends=True),
    })

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

pathlib.Path("examples").mkdir(exist_ok=True)
pathlib.Path("examples/demo.ipynb").write_text(json.dumps(nb, indent=1))
```

Run that snippet (e.g. `micromamba run -n cosemu python -c "..."` or save it to `_make_nb.py` and run, then delete).

- [ ] **Step 2: Run the notebook headless to verify it executes cleanly**

```bash
micromamba run -n cosemu jupyter nbconvert --to notebook --execute examples/demo.ipynb --output examples/demo.ipynb
```
Expected: completes without error; figures are embedded in `demo.ipynb`.

- [ ] **Step 3: Commit**

```bash
git add examples/demo.ipynb
git commit -m "examples: end-to-end demo notebook with toy ingredients"
```

---

## Task 14: README polish

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Rewrite `README.md` with the actual quickstart**

Replace `README.md` contents with:

````markdown
# annyun

Halo model + HOD for real-space galaxy clustering. User supplies ingredients (HMF, halo–halo 2PCF, cosmology); annyun returns `n_g`, `ξ_gg(r)`, `P_gg(k)` with per-component decomposition.

## Install

```bash
micromamba run -n cosemu pip install -e .
```

## Quickstart

```python
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from annyun import HaloModel, ZhengHOD, NFWProfile

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

# All M-dependent ingredients share one logM grid.
logM = np.linspace(11.5, 15.0, 25)
dn_dlogM = ...   # shape (N_M,)        — your HMF, (Mpc/h)^-3
r = np.logspace(-1, 1.8, 256)
xi_hh = ...      # shape (N_M, N_M, N_r) — your halo–halo 2PCF

profile = NFWProfile(c_model="duffy08", halo_def="200m")
hm = HaloModel(cosmo=cosmo, z=0.0, logM=logM, dn_dlogM=dn_dlogM,
               r=r, xi_hh=xi_hh, profile=profile)

hod = ZhengHOD(logMcut=12.7, logM1=13.8, alpha=1.0, sigma=0.3, kappa=1.0)
res = hm.galaxy_clustering(hod)

# totals
res.n_g, res.xi_gg, res.P_gg
# per-component (5 each, in both r and k):
res.xi_1h_cs, res.xi_1h_ss, res.xi_2h_cc, res.xi_2h_cs, res.xi_2h_ss
```

See `examples/demo.ipynb` for a complete end-to-end example.

## Concepts

- One `HaloModel` instance is bound to **one redshift, one cosmology, one logM grid**.
- HOD is **plugged in at call time** so a HOD parameter scan reuses one `HaloModel`.
- All FTs use [mcfit](https://github.com/eelregit/mcfit); both r- and k-space arrays come back in the result.
- Real-space only in v1. Redshift-space and velocity statistics are out of scope.

## Conventions

- Lengths: comoving Mpc/h. Wavenumbers: h/Mpc. Masses: M_⊙/h. `log = log₁₀`.

## Status

v0.1 — initial implementation.

## Reference

See `docs/superpowers/specs/2026-05-21-annyun-design.md` for the design.
````

- [ ] **Step 2: Run the full test suite once more**

```bash
micromamba run -n cosemu pytest -v
```
Expected: every test passes.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README quickstart and API summary"
```

---

## Self-review checklist

Once everything is committed, do a final pass:

- [ ] `pytest -v` — all green
- [ ] `python -c "import annyun; print(annyun.__version__)"` — prints `0.1.0`
- [ ] Notebook executes top to bottom
- [ ] Each public symbol in `annyun/__init__.py` is documented somewhere (docstring or README)
