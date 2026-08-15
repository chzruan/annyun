# Review follow-ups

Open items from the independent review of `annyun` at `d6cf956`. The other 20
findings were fixed in `b1521b3..4886323`; see `CHANGELOG.md` for what changed
and why. These eight were left, deliberately, and are recorded here so they are
not quietly dropped.

Two of them need a decision before any code is written. The rest are unblocked.

Baseline: `pytest` reports **247/248 passing**. The single failure,
`test_bundle_structure_coverage_and_provenance`, is listed under
[Housekeeping](#housekeeping) — it is a stale assertion, not a regression.

Verify anything here with:

```sh
micromamba run -n cosemu python -m pytest -q
```

---

## Needs a decision first

### P6 — `E(z)` is assumed, not asked for

**Where** `src/annyun/cosmology.py:10` (`_e_squared`), used by `_E2`,
`rho_crit_comoving`, `_delta_vir`, `halo_radius_from_omega_m`.

`_e_squared` hard-codes `Om0 (1+z)^3 + (1 - Om0)` while `halo_radius` accepts an
astropy cosmology that can compute `efunc(z)` exactly. For a cosmology with
`Tcmb0 != 0` or massive neutrinos the two disagree — silently, in every halo
radius and every `rho_crit`. `rho_mean_comoving` has the matching issue, since
astropy's `Om0` excludes neutrinos.

**The decision.** Two incompatible directions:

1. **Validate and refuse.** Raise in `HaloModel.__init__` (and anywhere a
   cosmology object enters) unless `Tcmb0 == 0` and `Onu0 == 0`. The package's
   h-unit conventions and hard-coded `RHO_CRIT_0` already assume simple flat
   LCDM, so this makes an existing assumption explicit rather than adding one.
   Keeps `halo_radius_from_omega_m` — which the emulator adapter needs — exactly
   consistent with the cosmology-object path.
2. **Use `cosmo.efunc(z)` and `cosmo.Om(0)`.** More general, but then the
   cosmology-object path and the `Omega_m`-only path stop agreeing, and
   `haloemu_bundle` only ever has a raw theta vector. Would need the two paths
   reconciled or documented as deliberately different.

Recommendation: **(1)**. It is a smaller change, it removes a silent
disagreement rather than papering over it, and it does not fork the two entry
points. But it will raise for any user currently passing a cosmology with a
non-zero CMB temperature, which is a user-visible break.

**Verify** — add a test asserting the rejected cosmology raises with a message
naming the offending attribute, and that a plain `FlatLambdaCDM(H0, Om0)` still
works.

---

### P7 — `_safe_inv` turns an undefined quantity into a plausible number

**Where** `src/annyun/kernels.py:20`, used by `xi_1h_cs`, `xi_1h_ss`,
`xi_2h_cc`, `xi_2h_cross` and the `normalized_*` methods in `pair_kernels.py`.

```python
def _safe_inv(x):
    """Return 1/x but 0 where x == 0."""
```

A satellite-free HOD therefore produces `xi_1h_ss = 0` rather than an error or
NaN. That is indistinguishable from a genuinely zero correlation, and it is the
only place in the package that resolves an undefined quantity to a
plausible-looking value instead of NaN — everywhere else (`moments_from_densities`,
`BinnedHaloModel.galaxy_clustering`) uses NaN for exactly this.

**The decision.** Returning NaN is consistent with the rest of the package but
changes output for central-only and satellite-free HODs, which are legitimate
configurations several tests exercise. Raising is stricter still and would break
them outright.

Recommendation: **return NaN**, and let the caller's `valid` mask handle it as
it already does elsewhere. Expect to update the central-only and satellite-only
tests, which currently assert exact zeros.

---

## Unblocked

### N5 — three silent edge clamps

**Where**
- `src/annyun/halo_model.py:124` — `P_hh_k = interp_along_last_logx(..., bounds_error=False)`
- `src/annyun/halo_model.py:358` and `:361` — `P_2cs` / `P_2ss` regrids in `galaxy_clustering`
- `src/annyun/halo_model.py:787` — `_regrid_k`, a bare `np.interp`

All four clamp to edge values outside the source range, producing a plausible
flat tail rather than an error. This is inconsistent with the rest of the
package, which is strict about extrapolation: tabulated providers refuse
mismatched grids, `_interpolate_log_radius` raises with an actionable message,
and `interp_along_last_logx` defaults to `bounds_error=True`.

The third site was not in the original review; it was found while writing this
list. Check for others with:

```sh
grep -rn "bounds_error=False\|np.interp(" src/annyun/
```

**Change** Warn (do not raise) when clamping actually occurs, naming the
requested and available ranges. Raising risks breaking configurations where the
user's `k` legitimately extends a little past mcfit's paired grid; a warning
surfaces it without forcing a grid change.

**Verify** A test that builds a model whose `k` extends past the paired grid and
asserts the warning fires, plus one asserting silence when it does not.

---

### N6 — streaming truncation is undiagnosed and its grid demand is undocumented

**Where** `src/annyun/streaming.py:299` (`y_max: float = 120.0`), `:378`
(`self._y = y_max * nodes`), `:67` (`_interpolate_log_radius`).

Two separate things:

1. **No truncation diagnostic.** The `y`-integral is truncated at ±120 Mpc/h.
   The `1` in `1 + xi(r)` must integrate to exactly unity for `xi_s` to relax to
   zero, so truncation error appears directly as a large-scale bias — and NIG
   tails are heavier than the Gaussian ones this default was presumably sized
   for. Nothing measures the residual.

   **Change** Return `velocity_per_distance * sum(y_weights * P)` for the
   pure-`1` term as a normalization diagnostic on
   `StreamingCorrelationResult` — it should be `1` to whatever the truncation
   allows, and the deviation is the bias.

2. **Undocumented `r`-span requirement.** `real_radius = sqrt(s_perp^2 + y^2)`
   reaches down to about 0.7 Mpc/h at `mu = 1` with the default `n_y = 256`, and
   out past 150. `_interpolate_log_radius` correctly raises if the moment grid
   does not cover that, but the requirement is stated only in the exception text.

   **Change** Document it in the `GalaxyStreamingModel` docstring next to
   `y_max` and `n_y`, since it constrains the `HaloModel` `r` grid chosen much
   earlier.

**Verify** The diagnostic should be ~1 for a wide `y_max` and visibly short for
a deliberately narrow one.

---

### F8 — streaming evaluates both `mu` hemispheres of an even function

**Where** `src/annyun/streaming.py:545` (`multipoles`), `:559`.

`multipoles` evaluates `correlation(s, nodes)` on Gauss-Legendre nodes across
`mu` in `[-1, 1]`, but `xi_s(s, mu) = xi_s(s, -mu)` for this plane-parallel
autocorrelation: under `(mu -> -mu, y -> -y)` the velocity and the LOS mean both
flip and the integral is invariant. Half the PDF evaluations are redundant.

For scale: `multipoles_binned` with 20 bins x 7 nodes, 48 `mu`, 256 `y` and 4
ordered channels is roughly 7M NIG evaluations, each involving a Bessel call.

**Change** Evaluate on `mu` in `[0, 1]` and mirror. Exact, and a straight 2x.

**Verify** Results must be bit-identical or near-identical to the current
implementation on a fixed configuration — assert against a stored reference
before and after, not just that the test still passes.

---

### F9 — the convolved benchmark does not characterise the production cost

**Where** `benchmarks/benchmark_velocity_moments.py:32` (`_GaussianProfile`),
`:77` (`xi_hh = np.zeros(...)`), `:80`, `:95`.

The convolved cases use a Gaussian toy profile (`width=0.08`, `R_h = 6 sigma`)
with `xi_hh = 0` everywhere. That profile is compact, smooth and trivially
resolved, and zero `xi_hh` means no exclusion boundary. So the benchmark
exercises neither the NFW cusp, nor the exclusion handling in
`_build_offset_pair_geometry`, nor the normalization gate that was the practical
barrier to entering the mode at all.

Measured during the review, at the same grid, it under-reported the real cost by
about 2.7x (0.83 s vs 2.28 s).

**Change** Add an NFW case with a realistic exclusion profile — `xi_hh = -1`
inside an exclusion radius — so the benchmark measures the configuration the
paper actually uses. Keep the Gaussian cases; they are the like-for-like history.

**Verify** The new case should run without tripping the normalization gate at a
sane `transform_r` (256 points over `1e-3` to `60` was sufficient post-fix).

---

### A3 — eager, monolithic `HaloModel` construction

**Where** `src/annyun/halo_model.py:63-165`, specifically the transforms at
`:119` and `:128`.

`__init__` performs every Hankel transform up front — `N_M^2` of them — even for
a caller that only wants `number_densities()`. Measured: 6 ms at `N_M=8`,
146 ms at `N_M=64`, scaling as `N_M^2`.

Partly mitigated already: the profiled halo-excess transforms are now cached on
the model (F5), so the *repeated* cost across HOD evaluations is gone. The
one-time construction cost is not.

**Change** Make `P_hh_transform_k`, `P_hh_k`, `lambda_ss_r` and
`lambda_ss_transform_r` lazily-computed cached properties. Non-breaking, and it
makes `number_densities()` free. Keep the grid validation eager — it should
still fail fast on bad input.

**Verify** `number_densities()` on a large-`N_M` model should not touch the
transforms; assert with a counter or by timing. Three assertions in
`tests/test_halo_model.py` (lines 34, 78, 96) read `hm.P_hh_k` directly and must
keep working through the property.

---

### A5 — `runtime_checkable` Protocols check names, not signatures

**Where** `src/annyun/velocity/contracts.py:67` (`HaloPairMomentProvider`),
`:200` (`GalaxyVelocityDispersionProvider`).

`isinstance(x, HaloPairMomentProvider)` passes for any object with an `evaluate`
attribute — that is all `runtime_checkable` can do. A provider with the wrong
signature clears the type gate and then fails deep inside integration with an
unrelated message, so the gates read as stronger than they are.

**Change** Keep the Protocol for typing. At the call sites in `halo_model.py`
and `binned.py`, catch `TypeError` from `evaluate(...)` and re-raise naming the
offending provider and the expected signature.

**Verify** A provider with a wrong-signature `evaluate` should raise a message
that names it, not a `TypeError` from three frames deeper.

---

## Housekeeping

### The one failing test

**Where** `tests/test_haloemu_bundle.py:85`

```python
assert inputs.coverage.r_min == pytest.approx(3.0)
```

`coverage.r_min` is `max(trust_r_min, xi_support[0])` clipped to the first
supported radial bin. The haloemu `xi_mm` support begins at 3.3175 Mpc/h, above
the 3.0 trust floor, so `r_min` is 3.317548 and the assertion fails.

The code is behaving correctly; the test hard-codes a number that depends on the
emulator artifact rather than deriving it. **Change** the assertion to compute
the expectation from the artifact — `max(trust_r_min, xi_support[0])` — so it
tracks the data instead of a snapshot of it.

This has been failing since before the review and is unrelated to any of it.

### Not a follow-up, but worth knowing

`PROJECT.md`'s remaining verification item — benchmarks, formatting and type
checks, examples, manuscript build — is partly done: the manuscript builds, the
examples run, and both benchmarks run.

Formatting and type checks cannot be run, because none are configured: there is
no `ruff`, `black`, `mypy` or `flake8` section in `pyproject.toml` and no
`.pre-commit-config.yaml`, `setup.cfg`, `tox.ini` or `.flake8`. That item needs
a tool chosen and configured before it can be ticked, which is a separate
decision from everything above.
