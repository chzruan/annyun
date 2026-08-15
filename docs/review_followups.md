# Review follow-ups

Follow-ups from the independent review of `annyun` at `d6cf956`. Of its 28
findings, 25 are fixed and 3 are documented rather than fixed — those three
need new measurements or a scope decision, not an edit. `independent_review.md`
is the complete findings record; `CHANGELOG.md` records what changed in the
code.

**Nothing is left open.** This file is kept as the record of how the last two
were decided, since both were behaviour changes rather than defects with an
obvious repair.

(An earlier version of this file said "twenty-two of the twenty-four". The
review has 28 findings; 24 was the length of its triage table, which omitted
four that were written up only in their own sections. The number left open was
correspondingly understated.)

Baseline: `pytest` reports **260/262 passing**. Both failures are in
`test_haloemu_bundle.py`, neither is a regression, and both are listed under
[Housekeeping](#housekeeping).

Verify anything here with:

```sh
micromamba run -n cosemu python -m pytest -q
```

---

## Decisions taken

### P6 — `E(z)` is assumed, not asked for

**Chosen: validate and refuse**, over generalising to `cosmo.efunc(z)`.

The package's h-unit conventions and hard-coded `RHO_CRIT_0` already assume flat
matter + Lambda, so validating makes an existing assumption explicit rather than
adding a second one — and it keeps `halo_radius_from_omega_m`, which the
emulator adapter needs since it holds only a raw theta vector, consistent with
the cosmology-object path.

`cosmology.validate_flat_lcdm` compares the assumed `E(z)` against the object's
own `efunc` across `z = 0, 0.5, 1, 2, 5` rather than enumerating attributes, so
radiation, massive neutrinos, curvature and an evolving dark-energy equation of
state are all caught without having to be anticipated. A duck-typed cosmology
carrying only `Om0` is accepted; there is nothing to disagree with.

It runs where a cosmology enters the package — `HaloModel`, `BinnedHaloModel`,
`populate_hod` — rather than in the low-level functions, which `_lambda_ss`
calls often enough that a per-call `efunc` evaluation would cost real time.

**Cost:** breaking for anyone passing, say, `FlatLambdaCDM(H0, Om0,
Tcmb0=2.725)`. Their halo radii and critical densities were already wrong; now
they are told.

### P7 — `_safe_inv` turns an undefined quantity into a plausible number

**Chosen: return NaN**, as recommended.

The subtlety that made this more than a one-line change: leaving the total
written as `f_c**2 * xi_2h_cc + 2 f_c f_s (...) + f_s**2 (...)` would propagate
the NaN straight into `xi_gg`, because `0 * NaN` is NaN. A central-only sample
— a perfectly well-defined configuration — would have lost its total.

The components are undefined; the total is not, since each enters weighted by
the same vanishing density. `HaloModel._combine_components` applies the weight
before reading the value and skips zero-weight terms entirely.

**Cost:** breaking for anyone reading the per-component fields of a central-only
or satellite-free sample — `xi_1h_cs`, `xi_1h_ss`, `xi_2h_cs`, `xi_2h_ss` and
their `P` counterparts are NaN there rather than 0. `xi_gg` and `P_gg` are
unchanged. Two tests asserting the old zeros were updated.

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

### The other failing test

`test_bundle_to_annyun_to_liulu_nig_smoke[fRn1]` fails inside haloemu, not
annyun:

```
ValueError: high-mass continuation is limited to log10M<=14 for this gravity
  halobias/haloemu/properties/bias_cumulative/peak_emulator.py:135
```

The default `FINE_EDGES` reach `log10M = 14.2`, which the fRn1 emulator now
refuses. This appeared partway through the review work without any annyun
change — verified by running the same test at the preceding commit, where it
fails identically — so it is an emulator-side constraint that tightened.

Either cap `mass_edges` at 14.0 for fRn1 in the fixture, or take it up with
haloemu if the continuation is expected to cover the fine grid. The LCDM
parametrization of the same test still passes.

### Not a follow-up, but worth knowing

`PROJECT.md`'s remaining verification item — benchmarks, formatting and type
checks, examples, manuscript build — is partly done: the manuscript builds, the
examples run, and both benchmarks run.

Formatting and type checks cannot be run, because none are configured: there is
no `ruff`, `black`, `mypy` or `flake8` section in `pyproject.toml` and no
`.pre-commit-config.yaml`, `setup.cfg`, `tox.ini` or `.flake8`. That item needs
a tool chosen and configured before it can be ticked, which is a separate
decision from everything above.
