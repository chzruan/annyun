# Review follow-ups

Open items from the independent review of `annyun` at `d6cf956`. Of its 28
findings, 23 are fixed and 3 are documented rather than fixed — those need new
measurements or a scope decision, not an edit. `independent_review.md` is the
complete findings record; `CHANGELOG.md` records what changed in the code.

(An earlier version of this file said "twenty-two of the twenty-four". The
review has 28 findings; 24 was the length of its triage table, which omitted
four that were written up only in their own sections. The number left open was
correspondingly understated.)

**Two remain, and both need a decision before any code is written.** They are
user-visible behaviour changes, not defects with an obvious repair, so the
trade-off is written out here rather than chosen.

The six unblocked items previously listed here — the silent edge clamps, the
streaming truncation diagnostic, the `mu`-hemisphere symmetry, the
unrepresentative benchmark, eager construction, and the Protocol signature
gates — were implemented; see the "Resolved since" section at the end.

Baseline: `pytest` reports **254/255 passing**. The single failure,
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

## Resolved since

The six unblocked items are done. Recorded here so this file stays a complete
account of the review rather than only its remainder.

| ID | What was done |
| --- | --- |
| N5 | All four clamp sites warn when they actually clamp, naming the field and both ranges. A fourth site (`galaxy_clustering`'s `P_2cs`/`P_2ss`) was found while writing this list and is included. |
| N6 | `GalaxyStreamingModel.truncation_sensitivity` compares against a wider `y` range, scaling the quadrature order with it so the comparison measures truncation rather than resolution. The required `r`-grid span is documented next to `y_max`/`n_y`. |
| F8 | `multipoles` evaluates one `mu` hemisphere and mirrors it — an exact 2x, verified to 1e-16 against the full evaluation including for skewed moments with non-zero infall. |
| F9 | The benchmark gains NFW cases with an explicit exclusion wedge. At the same grid these cost 0.46 s against the Gaussian toy's 0.31 s. |
| A3 | The Hankel transform products are `cached_property`. Construction at `N_M=64` drops from ~146 ms to ~19 ms and `number_densities` never touches them; validation stays eager. |
| A5 | `require_provider_signature` binds `evaluate`'s signature (without calling it, so a genuine `TypeError` from a correct provider is not swallowed) at the point of the `isinstance` check. |

Two things worth knowing about how they went:

- The first attempt at N6 measured the wrong quantity. Checking that the PDF
  integrates to one conflates truncation with the physical `r`-dependence of
  the moments along the integration path — the integrand is a family of PDFs,
  not one, so its integral is not unity even untruncated. It reported 1.285
  where it should have reported ~0.
- The first working version then compared ranges at *fixed* `n_y`, which
  thinned the nodes under the sharply peaked integrand and made wider ranges
  look worse. Scaling the order with the range fixed it.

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
