# annyun v0.2 — HOD-populate + mock-vs-theory consistency

**Status:** approved 2026-05-22
**Scope:** v0.2 of annyun: add the simulation-side counterpart of the v0.1 theory pipeline. For a given halo catalogue, populate halos with mock galaxies under a chosen HOD; the measured ξ_gg from the mock catalogue should be statistically consistent with annyun's theory ξ_gg for the same HOD.

## 1. Goals and non-goals

### Goals
- Implement `populate_hod(halos, hod, profile, cosmo, z, box_size, rng)` returning mock galaxy positions for a halo catalogue.
- Provide a convenience `annyun_ingredients_from_halocat(...)` that assembles `HaloModel` inputs (HMF, ξ_hh) from a set of halocat realisations.
- Use annyun's existing `NFWProfile` for *both* the theory side and the satellite placement (so the comparison is internally consistent).
- Ship: unit tests (fast), an end-to-end integration test (slow, marked), a comparison notebook, and a CLI batch script.

### Non-goals (deferred)
- Redshift-space distortions, velocities, multipoles. Real-space only.
- Velocity bias, central velocity offset.
- Assembly bias (HOD depends only on M).
- HOD parameter scan / inference. The notebook covers one HOD.
- Per-halo Cvir / Rvir from the catalogue. We recompute (c, R_h) from `NFWProfile.c_and_R` for consistency with theory.

## 2. Inputs and conventions

- Halo catalogues via halocat skill `loading-halocat-catalogue`: `read_halo_hdf5(path)` returns a dict with `x, y, z` (Mpc/h), `Mtot` (M⊙/h), and other columns we ignore.
- Box size: `1024.0` Mpc/h.
- Redshift grid: `0.25` is a key of `Z_SNAP_MAP_FIDUCIAL`.
- Fiducial cosmology (`gravity="LCDM"`, `imodel=0`): `Omega_m=0.3089, h=0.6774`. We pull this via `halocat.cosmology.get_cosmology("LCDM", 0)` rather than hardcoding.
- Box realisations: `iboxes = range(1, 11)` (10 fiducial boxes).
- 2PCF measurement via the `measuring-2pcf-box` skill (`pycorr.TwoPointCorrelationFunction`).

## 3. Package layout

```
src/annyun/populate.py            # NEW: populate_hod + annyun_ingredients_from_halocat
src/annyun/_nfw_sampler.py        # NEW: vectorized inverse-CDF NFW radial sampler (private)

tests/test_populate.py            # unit
tests/test_nfw_sampler.py         # unit (math kernel in isolation)
tests/test_populate_integration.py# slow, halocat+pycorr required

examples/mock_vs_theory.ipynb     # 10-box averaged comparison notebook
scripts/run_consistency.py        # batch-friendly CLI
```

Updates:
- `src/annyun/__init__.py`: re-export `populate_hod` and `annyun_ingredients_from_halocat`.
- `pyproject.toml`: add an optional extra `populate` providing `pycorr` and `halocat`. Core install stays minimal.

## 4. Public API

```python
def populate_hod(
    halos: dict,             # arrays from halocat read_halo_hdf5
                             #   required keys: 'x','y','z','Mtot' (Mpc/h, M_sun/h)
                             #   other keys ignored
    hod: HOD,                # any annyun.HOD instance (N_c, N_s defined)
    profile: Profile,        # annyun.NFWProfile — supplies c(M), R_h(M)
    cosmo,                   # astropy FlatLambdaCDM
    z: float,
    box_size: float,         # Mpc/h, for periodic wrap
    rng: np.random.Generator | None = None,
) -> dict:
    """Populate halos with mock galaxies under the given HOD.

    Returns dict with arrays of shape (N_gal,):
        'x','y','z'     — positions in Mpc/h, wrapped to [0, box_size)
        'gtype'         — int8, 0 = central, 1 = satellite
        'host_idx'      — int64, index into input halo arrays
    """
```

```python
def annyun_ingredients_from_halocat(
    gravity: str = "LCDM",
    redshift: float = 0.25,
    imodel: int = 0,
    iboxes = range(1, 11),
    logM_edges: np.ndarray = np.linspace(11.5, 15.0, 26),
    r: np.ndarray = np.logspace(-1, 1.8, 64),
    pycorr_r_edges: np.ndarray = np.logspace(-1, 1.8, 33),  # only used if precomputed cube unavailable
) -> dict:
    """Build HaloModel inputs from one or more halocat realisations.

    Strategy: try `loading-halocat-properties` precomputed HMF + xi_hh cubes
    first; fall back to on-the-fly histogram (HMF) and pycorr cross-pairs
    over mass bins (xi_hh) if the precomputed paths are missing for this
    (gravity, imodel) combination.

    Returns a dict ready to splat into HaloModel(...):
        {'logM': ..., 'dn_dlogM': ..., 'r': ..., 'xi_hh': ...}
    """
```

**Design points:**
- `populate_hod` takes a plain `halos` dict (no halocat-specific type), so it's unit-testable with synthetic input that doesn't require halocat installed.
- `annyun_ingredients_from_halocat` is a convenience. Users who want different ingredients bypass it and feed `HaloModel` directly. The populate function does not depend on the helper.

## 5. populate_hod algorithm

For each input halo `i` with mass `M_i`:

**Centrals:**
1. `p_c = hod.N_c(logM_i)` ∈ [0, 1]
2. Draw `N_c ∈ {0, 1}` from `Bernoulli(p_c)`
3. If `N_c == 1`: emit a central at `(x_i, y_i, z_i)`, `gtype=0`, `host_idx=i`

**Satellites:**
4. `λ_s = hod.N_s(logM_i)` — already includes Zheng's central-presence factor
5. Draw `N_s ~ Poisson(λ_s)`
6. If `N_s > 0`:
   - `(c_i, R_h_i) = profile.c_and_R([logM_i], z, cosmo)`
   - Draw `N_s` radii via NFW inverse-CDF → `r_j ∈ [0, R_h_i]`
   - Draw `N_s` isotropic directions: `μ = cos θ ~ U(-1, 1)`, `φ ~ U(0, 2π)`
   - `(Δx, Δy, Δz) = r·(√(1−μ²)·cosφ, √(1−μ²)·sinφ, μ)`
   - Add to halo center, periodic-wrap with `% box_size`
   - Emit each satellite with `gtype=1`, `host_idx=i`

**Vectorization.** All N_h halos processed together:
- `p_c` and `λ_s` are (N_h,) arrays — one call to `hod.N_c(logM_all)` and one to `hod.N_s(logM_all)`.
- `central_mask = rng.random(N_h) < p_c` — concat central positions.
- `N_s_per_halo = rng.poisson(λ_s)` — total satellites `N_sat_total = N_s_per_halo.sum()`.
- Flat host-index array via `np.repeat(np.arange(N_h), N_s_per_halo)`.
- NFW radius draws vectorized over all satellites at once.

**Output assembly.** Concatenate `[centrals; satellites]` for each output key. Order is not meaningful — pycorr doesn't care.

**Determinism.** All randomness goes through `rng` (default `np.random.default_rng()`); four draws per call (`uniform(p_c)`, `poisson(λ_s)`, `uniform(r-sampling)`, two `uniform`s for isotropic angles).

## 6. NFW inverse-CDF sampler

NFW CDF is exact:
```
F(r | c) = μ(r/r_s) / μ(c),     μ(x) = ln(1+x) − x/(1+x)
```

Given `u ~ U(0,1)`:
```
target = u · μ(c)
solve μ(x) = target for x ∈ [0, c]   via vectorized Newton:
    x ← x − (μ(x) − target) / μ'(x)
    μ'(x) = x / (1+x)²
initial guess: x₀ = c · u^(1/3)        # uniform-density limit
iterations: 5, with a relative tolerance check at the end (warn / bump
to 10 if any sample fails)
return r = x · R_h / c
```

Lives in `_nfw_sampler.py` so the math is unit-testable in isolation.

## 7. Consistency pipeline

A shared `run_consistency(...)` function powers the integration test, notebook, and CLI:

```python
def run_consistency(
    gravity="LCDM", redshift=0.25, imodel=0, iboxes=range(1, 11),
    hod=ZhengHOD(logMcut=12.7, logM1=13.8, alpha=1.0, sigma=0.3, kappa=1.0),
    profile=NFWProfile(c_model="duffy08", halo_def="200m"),
    logM_edges=np.linspace(11.5, 15.0, 26),
    r=np.logspace(-1, 1.8, 64),
    pycorr_r_edges=np.logspace(-1, 1.8, 33),
    seed=0,
) -> dict:
    """Returns: r, theory_xi_gg, mock_xi_gg (N_box, N_r), mock_mean,
    mock_sem (= std/√N_box), pass_mask (|mock_mean − theory| < 2·sem)."""
```

**Pipeline steps:**
1. **Ingredients (annyun side).** `ingr = annyun_ingredients_from_halocat(...)` averaged over `iboxes`.
2. **Theory.** `hm = HaloModel(cosmo=fiducial_cosmo, z=redshift, profile=profile, **ingr)`; `theory_xi_gg = hm.galaxy_clustering(hod).xi_gg`.
3. **Mock loop.** For each `ibox`:
   - Load halo catalogue via halocat.
   - Apply mass cut `logM ≥ logM_edges[0]` (same as HMF binning).
   - `rng = np.random.default_rng(seed + ibox)`.
   - `galaxies = populate_hod(halos, hod, profile, cosmo, z=redshift, box_size=1024.0, rng=rng)`.
   - Measure ξ_gg via `pycorr.TwoPointCorrelationFunction("s", (pycorr_r_edges,), data_positions1=[gx,gy,gz], boxsize=1024.0)`.
   - Interpolate (log-log linear) onto annyun's `r`; append a row.
4. **Aggregate.** `mock_xi_gg` shape `(N_box, N_r)`; `mock_mean = mean(axis=0)`, `mock_sem = std(axis=0, ddof=1) / sqrt(N_box)`.
5. **Test window `r ∈ [1, 30] Mpc/h`.** `pass_mask = |mock_mean − theory_xi_gg| < 2·mock_sem`. Integration test asserts `pass_mask.all()` (with relaxed `3σ` since it uses only 2 boxes).

**Where each deliverable lives:**
- **Notebook** (`examples/mock_vs_theory.ipynb`) — runs with `iboxes=range(1,11)`, plots (a) theory + mock_mean ± 1σ_mean band, (b) fractional residual `(mock_mean − theory)/theory` with σ_mean/theory error bars and ±10% reference lines, (c) prints fraction of `pass_mask=True` in the [1, 30] Mpc/h window.
- **Integration test** (`tests/test_populate_integration.py`) — 2 boxes, marked `@pytest.mark.slow`, skipped if halocat/pycorr absent, relaxed to 3σ. Runtime budget <2 min.
- **CLI** (`scripts/run_consistency.py`) — argparse wrapper; writes `result.npz` and a PNG.

## 8. Testing strategy

### Unit (`tests/test_populate.py`, no halocat/pycorr)
- `test_populate_empty_halos` — empty input → empty output, correct dtypes.
- `test_populate_centrals_only_high_M_limit` — single huge halo, `α=0`, `σ→0` → `N_c≈1`, satellites inside R_h.
- `test_populate_mean_N_c_matches_hod` — 10⁴ halos uniform in logM; per-bin `<gtype==0>` matches `hod.N_c(logM)` to 3σ Poisson.
- `test_populate_mean_N_s_matches_hod` — same setup; per-bin satellite mean matches `hod.N_s(logM)` to 3σ Poisson.
- `test_populate_isotropy` — single high-mass halo, 10⁵ satellites; mean direction ≈ 0; χ² on a coarse angular histogram within 5σ of isotropic.
- `test_populate_radial_profile_matches_nfw` — 10⁵ satellites; histogram of `r/R_h` matches analytic NFW PDF `4π x² u(x)` to χ² within 3σ.
- `test_populate_periodic_wrap` — halo at box edge with `R_h > box_size/4`; all positions in `[0, box_size)`.
- `test_populate_deterministic_with_seed` — same `rng=default_rng(42)` twice → identical output arrays.

### Unit for the sampler (`tests/test_nfw_sampler.py`)
- `test_inverse_cdf_endpoints` — `u=0 → r=0`; `u=1 → r=R_h` exactly.
- `test_inverse_cdf_distribution` — 10⁵ samples for c=5; χ² vs analytic NFW PDF within 3σ.
- `test_newton_converges_for_wide_c_range` — for c ∈ {1, 3, 10, 30, 100}, residual `|μ(x) − u·μ(c)|/μ(c) < 1e-10` after 8 iterations.

### Integration (`tests/test_populate_integration.py`)
- `@pytest.mark.slow`; uses `pytest.importorskip("halocat")` and `pytest.importorskip("pycorr")` at the top of the module to skip cleanly when either is unavailable.
- `iboxes=(1, 2)`, full `run_consistency`, asserts `pass_mask.all()` at 3σ tolerance.
- Runtime budget <2 min on a normal node.

**Skip guards.** Use `pytest.importorskip("halocat")` / `pytest.importorskip("pycorr")` so the unit suite stays runnable without those packages.

## 9. Risks and open items

1. **Fiducial cosmology** pulled via `halocat.cosmology.get_cosmology("LCDM", 0)` — no hardcoding.
2. **NFW sampler initial guess** `x₀ = c·u^(1/3)` works for `c ≲ 10` and `u ≲ 0.9`; at high `c` near `u=1` may need 10 iterations. `test_newton_converges_for_wide_c_range` catches it.
3. **pycorr output grid ≠ annyun's r.** Pipeline does log-log linear interpolation; `pycorr_r_edges` brackets the same range as `r` to avoid extrapolation.
4. **HMF / ξ_hh source.** `annyun_ingredients_from_halocat` prefers `loading-halocat-properties` precomputed cubes; falls back to on-the-fly measurement if unavailable for `imodel=0`. Fallback may take many minutes.
5. **Mass-cut consistency.** Populate-time cut must match HMF binning floor (`logM_edges[0]`). Enforced inside `run_consistency`.
6. **ξ_hh symmetrization.** Measured cubes may break HaloModel's 1e-3 asymmetry tolerance from shot noise. Helper does `(xi[i,j] + xi[j,i])/2` symmetrization upstream rather than relaxing the tolerance.

## 10. Dependencies

Core annyun: unchanged (numpy, scipy, astropy, mcfit).

New optional `[populate]` extra in `pyproject.toml`:
- `pycorr` — 2PCF measurement.
- `halocat` — halo catalogue loading. Installed in-place at `/cosma8/data/dp203/dc-ruan1/halocat/` (resolve via local pip install or PYTHONPATH).

All runs use the existing `cosemu` micromamba environment.

## 11. References

- `docs/superpowers/specs/2026-05-21-annyun-design.md` — v0.1 design (theory side)
- `/cosma8/data/dp203/dc-ruan1/halocat/skills_halocat/loading-halocat-catalogue/SKILL.md`
- `/cosma/home/durham/dc-ruan1/.claude/skills/measuring-2pcf-box/SKILL.md`
- `legacy/hmd/populate.py` — prior pandas-based populate implementation (reference only)
