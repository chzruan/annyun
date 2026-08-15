# Independent review of `annyun`

A review of the whole package — architecture, physics correctness, numerics,
performance — performed against commit `d6cf956`, followed by the work that
acted on it. This is the complete findings record; `review_followups.md` holds
only what is still open, for a working session to pick up.

**28 findings: 25 fixed, 3 documented rather than fixed.** Fixes are in
`b1521b3..HEAD`; `CHANGELOG.md` records what
changed in the code. Tests went from 218 to 262. Two fail, neither from this
work: see [Housekeeping](#housekeeping).

Evidence classes used below:

- **reproduced** — code was run and the defect observed, before and after;
- **measured** — timings or numerical errors on this machine;
- **read** — a judgement from the source and its documented intent.

---

## The physics is correct

Every closed-form transformation was re-derived independently, from scratch,
rather than checked against its comments. All of them were right, and none was
modified by any of the work below:

- **Raw ↔ central moment conversions** through fourth order, both directions,
  exact inverses.
- **Gaussian residual dressing** — cumulant-correct at every order, including
  `c40 → c40_h + 6 s c20_h + 3 s²` and
  `c22 → c22_h + s (c20_h + c02_h) + s²`, and the vanishing `E[N_x N_y]`
  cross-term.
- **Axisymmetric raw-moment rotation** (`_rotate_axisymmetric_raw_moments`) —
  all six formulas, including the `½[q·m20 + (1+γ²)m02]` transverse average,
  the `½γ[q·m30 + (3γ²−1)m12]` mixed third moment, the ⅜ azimuthal factor in
  `m04`, and the `E[v_t1² v_t2²] = m04/3` planar-isotropy closure.
- **LOS projection** — with the correct vanishing of `c21`, `c03`, `c31`,
  `c13` under azimuthal symmetry.
- **NIG moment matching** — `ζ = 9/(3γ₂−4γ₁²)`, `ρ² = γ₁²/(3γ₂−4γ₁²)`, and the
  feasibility bound `γ₂ > (5/3)γ₁²`, which coincides exactly with `ρ² < 1`.
- **Streaming equation** — including the `velocity_per_distance` Jacobian that
  most implementations drop.
- **NFW** `u_r`/`u_k` normalization; Duffy+2008 coefficients for all three halo
  definitions.
- **Mock/theory moment convention** — `populate_hod` realizes
  `E[N_c N_s] = E[N_s]` and `E[N_s(N_s−1)] = E[N_s]²` *exactly*, and refuses to
  run when they are jointly infeasible. This is the single best decision in the
  package.

The architecture has one load-bearing idea worth protecting: a single
mass-resolved ordered-pair kernel feeds every observable, which is why
`D = n_g²(1 + ξ_gg)` holds to 2×10⁻¹⁰ on the host-centre path rather than being
asserted and hoped for.

---

## All findings

| ID | Finding | Sev | Status |
| --- | --- | --- | --- |
| **P1** | Bin-exchange symmetry gate silently disabled by a NaN | High | Fixed |
| **N1** | Profile-normalization gate does not converge with resolution | High | Fixed |
| **F3** | Convolved geometry is `O(N_M²N_r)` in Python | High | Fixed |
| **P3** | One-halo galaxy kinematics untestable by the current validation | High | Documented |
| **A1** | Physics algebra duplicated across two model paths | High | Fixed |
| **P4** | `host_center` + `fourier` mixes two profile conventions | Med | Warns |
| **P5** | "Closure by construction" holds to 1%, not exactly, in convolved modes | Med | Documented |
| **P6** | `E(z)` re-implemented instead of using the supplied cosmology | Med | Fixed |
| **N2** | Offset kernel validated but never renormalized | Med | Fixed |
| **N3** | `_lambda_ss` integrates through an integrable singularity | Med | Fixed |
| **N4** | NIG density loses precision in the near-Gaussian limit | Med | Fixed |
| **N5** | Silent edge clamps in an otherwise strict package | Med | Fixed |
| **F1** | mcfit transforms driven row-by-row from Python | Med | Fixed |
| **F5** | Profiled Hankel transform recomputed on every chunk iteration | Med | Fixed |
| **F6** | Whole-cube validation repeated per evaluation, twice per call | Med | Fixed |
| **F7** | `binned._lambda_ss`: 832-iteration Python loop | Med | Fixed |
| **A2** | `velocity_moments.py` spans five concerns | Med | Fixed |
| **P2** | HOD realizability enforced in the mock, not in the theory | Low | Fixed |
| **P7** | `_safe_inv` turns a zero number density into silent zeros | Low | Fixed |
| **N6** | Streaming `y`-truncation undiagnosed | Low | Fixed |
| **N7** | No mass-quadrature convergence diagnostic on the point-grid path | Low | Fixed |
| **F2** | Interpolation weights recomputed for every row | Low | Fixed |
| **F4** | `is_delta_mass` recomputed 414× where 6 suffice | Low | Fixed |
| **F8** | Streaming evaluates both μ hemispheres of an even function | Low | Fixed |
| **F9** | The convolved benchmark does not characterise the production cost | Low | Fixed |
| **A3** | Eager, monolithic `HaloModel` construction | Low | Fixed |
| **A4** | Coverage travels out-of-band, inside `assumptions` | Low | Fixed |
| **A5** | `runtime_checkable` Protocols check names, not signatures | Low | Fixed |

---

## 1. Architecture

### A1 — Physics algebra duplicated across two model paths

*High · read · **Fixed***

The eight residual-dressing formulas were written out twice, the Gaussian
one-halo algebra twice, and `haloemu_bundle` re-derived `cosmology.halo_radius`
with its own copy of `RHO_CRIT_0`. All three agreed; nothing enforced it, and
the binned copy carried a comment saying it "mirrors ... exactly".

**Resolved.** `dress_with_isotropic_residual` and
`isotropic_gaussian_pair_densities` are shared by the host-centre,
finite-profile and binned paths; `haloemu_bundle` calls
`cosmology.halo_radius_from_omega_m` (agreeing to 6×10⁻¹⁶ with the code it
replaced). A test asserts the binned and point-grid dressings produce identical
arrays — the invariant that comment stood for. Removing the duplication also
removed a real inefficiency: the host-centre dressing had been recomputed once
per moment, up to nine times over `(chunk, N_M, N_r)` arrays.

### A2 — One module spans five concerns; the private prefix marks no boundary

*Med · read · **Fixed***

`velocity_moments.py` (2,392 lines) held the data contracts, the moment
conversions, the one-halo integrator, the host-centre two-halo integrator and
the finite-profile quadrature — while four other modules imported its
underscore-private names, so the convention conveyed nothing.

**Resolved.** Split into `annyun.velocity` as `_algebra` (326) / `contracts`
(415) / `results` (745) / `integration` (335) / `geometry` (827), in dependency
order, with `velocity_moments.py` reduced to a 34-line compatibility surface.
One deferred import remains — `GalaxyVelocityMomentsResult.streaming_model` —
because it is a genuine direction inversion, a low-level result offering a
convenience constructor for a higher-level model; it is documented as such
rather than left looking accidental.

### A3 — Eager, monolithic construction

*Low · measured · **Fixed***

`HaloModel.__init__` performed every Hankel transform up front — `N_M²` of them
— even for a caller that only wanted `number_densities()`.

**Resolved.** The four transform products are `cached_property`. Grid and input
validation stays eager, so bad input still fails at construction rather than at
first observable.

```
construct (N_M=64)   146 ms  ->  19 ms
number_densities              ->  0.2 ms, never touches the transforms
first P_hh_k access           ->  84 ms, then cached
```

### A4 — Coverage travels out-of-band

*Low · read · **Fixed***

`BinnedHaloModel` smuggled its support mask through
`assumptions["r_valid"] = tuple(bool(v) for v in self.r_valid)`.

**Resolved.** `GalaxyVelocityMomentsResult` carries `support` and `source`
fields, read through `result.supported`. `assumptions` now holds provenance
only.

### A5 — `runtime_checkable` Protocols check names, not signatures

*Low · read · **Fixed***

`isinstance(x, HaloPairMomentProvider)` passes for any object with an
`evaluate` attribute, so a wrong-signature provider cleared the gate and failed
several frames deeper with an unrelated message.

**Resolved.** `require_provider_signature` binds `evaluate`'s signature at the
point of the `isinstance` check. It *binds without calling*, so a genuine
`TypeError` raised inside a correct provider is not swallowed and misreported —
which the simpler try/except this review originally suggested would have done.
Providers with no introspectable signature are accepted rather than rejected.

---

## 2. Physics correctness

### P1 — The bin-exchange symmetry gate is silently disabled by a single NaN

*High · reproduced · **Fixed***

`np.max` over a selection containing NaN returns NaN, and `NaN > tolerance` is
`False`, so no error was raised. Since `haloemu_bundle` declares wedge cells
EXCLUDED with `xi_hh := −1` while leaving their moments NaN, symmetry validation
of `m10`, `c20`, `c02` and the five higher moments **never ran on the
production adapter path**.

Reproduced with three `BinnedHaloPairTables`, identical gross asymmetry in each:

```
A  all-VALID, asymmetric m10          -> raised
B  same asymmetry + one NaN EXCLUDED  -> ACCEPTED   (gate silently disabled)
C  asymmetric c20 + one NaN EXCLUDED  -> ACCEPTED   (gate silently disabled)
```

**Resolved.** Non-finite cells are dropped from the comparison instead of
disabling it, so every finite cell is still checked; B and C now raise. The
audit this prompted found **one more live instance** of the identical trap — the
`cumulative_n` ↔ `n_bin` consistency check in `BinnedHaloInputs`, where a
provider returning NaN on an edge made the check pass silently. Every other
reduce-then-compare gate in the package was checked and is preceded by a
finiteness test.

### P2 — HOD realizability enforced in the mock, not in the theory

*Low · read · **Fixed***

`populate_hod` refused to run when `1 − exp(−N_s) > N_c`, because the default
moment convention is then unrealizable by any sampler. `HaloModel` applied no
such check and would predict moments for an occupation model the mock rejects.

**Resolved.** `HOD.check_realizable` lives with the moments that imply the
constraint, and `populate_hod` delegates to it; `HaloModel` and
`BinnedHaloModel` apply it whenever the default factorial moments are in force.
`uses_default_pair_moments` keeps the gate precise: an HOD supplying its own
`NcNs`/`NsNs_minus_1` is not bound by the constraint and is not checked, so the
satellite-only diagnostic — a legitimate, tested configuration a blanket check
would have broken — still works.

### P3 — The one-halo galaxy velocity model cannot be tested by the current validation

*High · read · **Documented, not fixed***

The one-halo term assumes satellite residual velocities are independent between
the two galaxies of a pair, isotropic Gaussian, and independent of radius within
the host. All three are false in N-body haloes, and this is the term that
dominates the Fingers-of-God.

The assumptions are declared in the code. The problem is that
`validate_degrace_hod_velocity_moments.py` populates the DEGRACE haloes with
`populate_hod`, which draws exactly this residual — independent, isotropic,
Gaussian, at a deliberately constant `sigma_vir`. **The mock and the theory
share the assumption under test.** That arm confirms the moment algebra but is
structurally incapable of detecting a wrong model of satellite kinematics.

The two-halo halo-centre moments come from real catalogues, so the halo sector
is a genuine comparison, as is `degrace_velocity_nig_validation.md`.

**Documented** in the paper's discussion of assumptions and in
`degrace_hod_velocity_validation.md`. Fixing rather than disclosing it needs
satellite kinematics measured from subhaloes or particles instead of from an HOD
mock built on the same prescription — new measurements, not an edit.

### P4 — `host_center` + `fourier` mixes two profile conventions

*Med · read · **Warns***

The pair weight is profile-convolved while the halo moments are read at `R = r`.
Below a halo radius that is not a small correction: exclusion makes `1 + ξ_hh`
vanish while the smeared weight does not, so moments get read from inside the
exclusion zone where they have no defined value.

**Resolved by warning, not by gating.** A `UserWarning` fires when the `r` grid
reaches below the largest halo radius, naming both scales and pointing at the
convolved modes; the combination is recorded in the result assumptions either
way. Gating it outright would break existing large-scale usage where the
approximation is perfectly good, so the choice is left to the caller — now an
informed one.

### P5 — "Closure by construction" is exact in three paths and approximate in two

*Med · read · **Documented***

Closure holds to `2e-10` on the host-centre path and `1e-12` in
`BinnedHaloModel`, which share one kernel with the real-space 2PCF. The
convolved reference modes rebuild the density by real-space quadrature while
`galaxy_clustering` keeps the Fourier route, and the repo's own test accepts
`rtol=8e-3`.

**Resolved.** The claim now appears only where it is true — stated in the
geometry module docstring, the `galaxy_velocity_moments` docstring, and the
changelog.

### P6 — `E(z)` is assumed, not asked for

*Med · read · **Fixed***

`cosmology._e_squared` hard-codes `Om0(1+z)³ + (1−Om0)` while `halo_radius`
accepts an astropy cosmology that can compute `efunc(z)` exactly. For a
cosmology with `Tcmb0 != 0` or massive neutrinos the two disagree silently, in
every halo radius and every `rho_crit`.

**Resolved by validating rather than generalising.** The package's h-unit
conventions and hard-coded `RHO_CRIT_0` already assume flat matter + Lambda, so
this makes an existing assumption explicit instead of adding a second, and it
keeps `halo_radius_from_omega_m` — which the emulator adapter needs, holding
only a raw theta vector — consistent with the cosmology-object path.

`validate_flat_lcdm` compares the assumed `E(z)` against the object's own
`efunc` across `z = 0, 0.5, 1, 2, 5` rather than enumerating attributes, so
radiation, massive neutrinos, curvature and an evolving dark-energy equation of
state are caught without being anticipated. It runs where a cosmology enters
the package, not in the low-level functions, which `_lambda_ss` calls often
enough for a per-call `efunc` to cost real time.

**Breaking** for anyone passing e.g. `FlatLambdaCDM(H0, Om0, Tcmb0=2.725)`,
whose halo radii were already wrong without saying so.

### P7 — `_safe_inv` turns an undefined quantity into a plausible number

*Low · read · **Fixed***

`kernels._safe_inv` returned `0` for `1/0`, so a satellite-free HOD produced
`xi_1h_ss = 0` rather than NaN — indistinguishable from a genuinely zero
correlation, and the only place in the package that resolved an undefined
quantity to a plausible-looking value.

**Resolved: it returns NaN.** The change was not the one-liner it looks like.
Leaving the total written as
`f_c² xi_2h_cc + 2 f_c f_s (…) + f_s² (…)` would have propagated the NaN into
`xi_gg` itself, because `0 * NaN` is NaN — so a central-only sample, a
perfectly well-defined configuration, would have lost its total. The components
are undefined; the total is not, since each enters weighted by the same
vanishing density. `_combine_components` applies the weight before reading the
value and skips zero-weight terms.

**Breaking** for anyone reading the per-component fields of a central-only or
satellite-free sample: those are NaN there rather than 0. `xi_gg` and `P_gg`
are unchanged. Two tests asserting the old zeros were updated.

---

## 3. Numerical issues

### N1 — The profile-normalization gate does not converge with resolution

*High · reproduced · **Fixed***

The gate advised "extend or refine `transform_r`", and refining made the error
*worse*:

```
transform_r size   256 -> resolved volume integral 0.99453717  FAIL
                   512 -> 0.98752229  FAIL   <- worse
                  1024 -> 0.99344274  FAIL
                  2048 -> pass
```

That is an edge effect, not under-resolution: the trapezoid truncated at the
last node below `R_h`, leaving an O(h) error set by where nodes happened to
fall. A user following the message would refine, see it get worse, and have no
way to interpret that.

**Resolved.** A shared `close_compact_support` appends the support edge as a
quadrature node carrying a linearly extrapolated, non-negative integrand. It is
used by *both* the gate and the pair quadrature — fixing only the gate would
have made it pass while leaving the same truncation in `D`. All four resolutions
now pass, and the mode is enterable at 256 points instead of needing 2048.

On a uniform sphere (the hardest case, integrand jumping from `3/R` to 0) the
error falls from `1.0e-1` to `4.8e-4` at 128 points, converging at ~4× per
doubling instead of ~1.3×.

**This changes results, by design.** Measured with NFW profiles: convolved
`cs`/`sc` pair densities move by up to 0.9% at 512 points and still 0.27% at
2048 — the size tracked node placement rather than resolution, which is exactly
the bias removed. The `ss` channel is unaffected (2×10⁻⁶, its cross-kernel
vanishing smoothly at `R₁+R₂`), normalized moments barely move, and
`host_center` and `BinnedHaloModel` are untouched — verified by call graph.

### N2 — The offset kernel is validated but never renormalized

*Med · read · **Fixed***

A kernel whose resolved integral was 0.996 passed the `5e-3` gate and was used
as-is, putting that 0.4% directly into `D` and every moment.

**Resolved.** Kernels are divided by their own resolved volume integral. The
tolerance stays a hard bound on how far off the quadrature may be; within it the
residual is corrected rather than carried. The correction is reported through
`assumptions['offset_kernel_normalization_correction']`, and a test asserts the
kernels in use integrate to 1 within `1e-13`.

### N3 — `_lambda_ss` integrates through an integrable singularity

*Med · read · **Fixed — the proposed fix was not sufficient***

`u(|x − r|)` diverges as `1/d` whenever a shell radius approaches the
separation, and Gauss-Legendre converges slowly through that.

The change of variables to the separation `d` removed the singularity as
expected, but left `4e-3` error at the default 48 nodes. Isolating the two
quadratures showed the `d` integral was *already converged* and all the residual
came from a second effect the review had not identified — kinks in the
`s`-integrand where the `d`-limits switch branch:

```
  n_s   n_d    max rel err
   48    48    4.215e-03
   48   192    4.215e-03      <- refining d changes nothing
  192    48    4.304e-05      <- refining s is the whole story
```

**Resolved.** Splitting `s` at those breakpoints makes the quadrature exact for
a piecewise-polynomial profile. Against the analytic sphere-lens volume:

```
n_q      mu-space (before)    d-space + panels (after)
 12          1.407e-01               9.864e-16
 48          3.291e-02               2.131e-15
```

NFW converges to machine precision by `n_q = 24`. Support is now exactly zero
beyond `2 R_h` rather than small.

### N4 — The NIG density loses precision in the near-Gaussian limit

*Med · read · **Fixed, differently from the recommendation***

This review proposed a ζ-based Gaussian cutoff. That would have introduced an
approximation where none is needed: the exponent `δγ + β·d − αR` is
algebraically a square over a sum of positive terms, which cancels nothing and
holds at any ζ.

The investigation also surfaced a harder failure the review had missed:
`scipy.special.kve` returns **NaN above an argument of ≈1.1×10⁹**, and the NIG
argument is of order ζ — so `nig_pdf` did not merely lose precision on
near-Gaussian bins, it **raised outright**. Those bins are not an edge case;
they are what large separations look like. The large-argument expansion, exact
to double precision above `1e6`, is used there.

```
gamma2    zeta       |NIG - Gaussian| / max(Gaussian)
 1e-7    3.0e+07              1.25e-08
 1e-9    3.0e+09              1.25e-10    <- previously raised
1e-11    3.0e+11              2.17e-16
```

Clean γ₂/8 scaling down to the double-precision floor, with no numerical floor
underneath it, and agreement with `scipy.stats.norminvgauss` to ~10⁻¹⁵.

### N5 — Silent edge clamps in an otherwise strict package

*Med · read · **Fixed***

`interp_along_last_logx(bounds_error=False)` and `HaloModel._regrid_k` clamped
to edge values outside the source range, producing a plausible flat tail rather
than an error — inconsistent with how carefully the rest of the package refuses
to guess.

**Resolved.** All of them warn when they actually clamp, naming the field and
both ranges. Warning rather than raising keeps configurations working where the
user's `k` legitimately runs a little past mcfit's paired grid.

**There were four sites, not two.** Writing up the follow-up list turned up a
third and fourth in `galaxy_clustering`, where `P_2cs` and `P_2ss` are
regridded.

### N6 — Streaming truncation undiagnosed; grid demand undocumented

*Low · read · **Fixed — but not the way this review specified***

The `y`-integral is truncated at ±120 Mpc/h. The `1` in `1 + ξ` only cancels if
the quadrature captures essentially all of the PDF, so truncation appears
directly as a large-scale bias — and NIG tails are heavier than the Gaussian
ones the default was sized for.

**The diagnostic this review prescribed measures the wrong quantity.** It said
to check that `λ ∫ P dy` comes out to one. It does not, and not because of
truncation: the moments vary with `r` along the integration path, so the
integrand is a *family* of PDFs rather than one, and its integral is not unity
even untruncated. Implemented as specified it reported 1.285 where it should
have reported ~0.

The replacement then failed a second time, more subtly. Comparing two ranges at
fixed `n_y` thins the Gauss-Legendre nodes under a sharply peaked integrand, so
the *wider* model was the less accurate one and the diagnostic grew with
`y_max`:

```
y_max    max |d xi|   (order fixed)   (order scaled)
   10                                    1.047e+00
   20                                    1.004e+00
   40       3.701e-02                    3.134e-05
   80       4.360e-01                    1.015e-04
```

**Resolved.** `GalaxyStreamingModel.truncation_sensitivity` compares against a
wider `y` range, scaling the quadrature order with it so the comparison isolates
truncation. It separates a badly truncated range (order one) from a sufficient
one (~1e-4) cleanly, and like the package's other coarsening diagnostics makes
no convergence claim. The required `r`-grid span is documented beside `y_max`
and `n_y` rather than only in an exception.

### N7 — No mass-quadrature convergence diagnostic on the point-grid path

*Low · read · **Fixed***

All mass integrals are trapezoidal in `log10 M` over a steeply falling HMF times
a steeply rising HOD. `BinnedHaloModel` had `coarsening_sensitivity`;
`HaloModel` had nothing. The existence of `run_consistency_jensen` suggested this
had already cost something.

**Resolved.** `HaloModel.mass_resolution_sensitivity` re-evaluates on every
other supplied mass node, keeping both endpoints, so no input is re-interpolated
and the difference is a pure resolution effect. `convergence_claim` is always
`False`.

---

## 4. Performance

Convolved evaluations are **2.6× faster**; the transform-layer fixes are
bit-identical to what they replace, verified rather than assumed.

### F3 — Convolved geometry is an `O(N_M²N_r)` Python loop

*High · measured · **Fixed***

Four nested loops, with each mass pair a separate Python-level call.

**Resolved.** The mass-pair-independent geometry — separations, rotation
cosines, and the interpolation bracket — is built once per radial chunk and
offset kernel. `cs`/`sc` offsets depend on one mass only, so their geometry is
shared across every partner mass; `ss` is not shared, which keeps the cache
bounded at `N_M` entries rather than `N_M²`. All fields of a pair share one
stacked gather.

| Configuration | N_M | N_r | Before | After |
| --- | ---: | ---: | ---: | ---: |
| convolved, 2nd order | 4 | 8 | 0.49 s | 0.10 s |
| convolved, 2nd order | 6 | 12 | 0.83 s | 0.31 s |
| convolved, 4th order | 4 | 8 | 0.49 s | 0.19 s |
| host_center, 2nd order | 16 | 64 | 0.018 s | 0.017 s |

Profiling drove this rather than intuition: the first attempt at stacking helped
the toy case and *hurt* the large-grid NFW case, because broadcasting the
validity mask across the field axis cost more than it saved. Dropping that mask
— every field is multiplied by a pair factor already zero there — recovered it.
The large-grid NFW case (2.37 → 2.0 s) gains least; it is memory-bound on the
y-lattice, which is inherent to the user's `transform_r`.

### F1 — mcfit transforms driven row-by-row from Python

*Med · measured · **Fixed***

```
2048 rows x 128 points:  loop 70.5 ms -> batched 15.3 ms
max|difference| = 0.0    (bit-identical)
```

Transform objects are also cached per grid rather than rebuilt —
`paired_k_from_r` runs once per regrid, which is once per component per
evaluation.

### F2 — Interpolation weights recomputed for every row

*Low · measured · **Fixed***

One bracketing search and one set of weights for all rows, 2–6×. The first
version used a lerp form that differed from `np.interp` by one ULP and broke an
exact-equality test; matching `np.interp`'s own arithmetic
(`fp[i] + slope·(x − xp[i])`, clamped outside the source range) makes it
bit-identical, verified across grid sizes and out-of-range cases.

### F4 — `is_delta_mass` recomputed 414× where 6 suffice

*Low · measured · **Fixed***

A delta mask computed once in `__post_init__` replaces an `np.allclose` over
every k mode inside the innermost geometry loop.

### F5 — Profiled Hankel transform recomputed on every chunk iteration

*Med · read · **Fixed***

Cached on the `HaloModel` rather than on the per-evaluation kernel, since the
transform depends only on `P_hh` and the profiles — both fixed for the model's
lifetime. It now survives across HOD evaluations, which is the case that matters
for a sampler.

### F6 — Whole-cube validation repeated per evaluation, twice per call

*Med · read · **Fixed***

A `_ValidatedHaloPairMoments` marker lets the integrators skip a re-scan of
eight `(M1, M2, r)` cubes that `HaloModel` already performed, while leaving
direct callers fully checked. The 55 finiteness scans across the package moved
from `np.any(~np.isfinite(x))` to `not np.all(np.isfinite(x))`, halving the
temporaries.

### F7 — `binned._lambda_ss`: 832-iteration Python loop

*Med · read · **Fixed***

The dominant cost was not the loop but evaluating the profile at separations
where the convolution is exactly zero. Masking to `r < 2 R_h` removes it: a
realistic binned setup (832 nodes, N_r=60) runs in 0.01 s, and is now more
accurate as well as faster.

### F8 — Streaming evaluates both μ hemispheres of an even function

*Low · read · **Fixed — an exact 2×***

`multipoles` evaluates the non-negative `mu` nodes and mirrors them. The
symmetry was *verified before being relied on*: including for skewed moments
(`gamma1 = 0.6`, `gamma2 = 1.4`) with non-zero mean infall, where it is least
obvious, `xi_s(mu)` and `xi_s(-mu)` agree to `3e-16`. The mirrored multipoles
match the full evaluation to `1e-16`. Tests cover the skewed case and an odd
`n_mu`, which puts a node exactly at `mu = 0`.

### F9 — The convolved benchmark does not characterise the production cost

*Low · measured · **Fixed***

The benchmark used a Gaussian toy profile with `xi_hh = 0` — compact, smooth,
trivially resolved, and with no exclusion boundary — so it exercised neither the
NFW cusp, nor the exclusion handling, nor the normalization gate that actually
gates entering the mode.

**Resolved.** NFW cases with an explicit exclusion wedge were added alongside
the Gaussian ones, which are kept as the like-for-like history. At the same grid
the NFW case costs 0.46 s against the toy's 0.31 s, and the fourth-order NFW
case 1.01 s.

---

## Found while fixing

Five defects this review did not identify, surfaced by working on the ones it
did — plus two places where its own prescription was wrong. They are the
argument for treating a review as a starting point rather than a checklist.

1. **`scipy.special.kve` returns NaN, so `nig_pdf` raised.** Found while fixing
   **N4**. Above an argument of ≈1.1×10⁹ `kve` returns NaN, and the NIG
   argument is of order ζ, so any sufficiently near-Gaussian LOS bin made the
   density evaluation fail outright — a hard error in a likelihood, not a
   precision loss. The review had characterised this purely as conditioning.
2. **A second instance of the NaN-poisoned gate.** The audit prompted by
   **P1** found the same failure mode live in the `cumulative_n` ↔ `n_bin`
   consistency check, which the review had reported as safe.
3. **A broken intermediate commit, caught only by per-commit testing.** A
   *function-local* import retarget in `populate.py` was committed four commits
   before the package it referenced existed. `import annyun` succeeded, so an
   import check passed; only running the suite at that commit exposed it, as
   four `test_populate` failures. History was rewritten to move the line, with
   the final tree verified byte-identical.
4. **Two more silent clamp sites than reported.** **N5** named two;
   `galaxy_clustering`'s `P_2cs`/`P_2ss` do the same thing.
5. **A latent divide-by-zero in `NFWProfile.u_r`.** `np.where(mask, 1.0/denom,
   0.0)` computes `1/0` at `r = 0` and discards it. Harmless until the new
   quadrature started sampling the origin often.

And two places the review itself was wrong:

- ****N6**'s prescribed diagnostic measures the wrong quantity** — see above.
  A plausible-looking diagnostic that measures the wrong thing is harder to
  notice than a missing one.
- ****A5**'s suggested try/except would swallow genuine errors** from inside
  a correct provider. Binding the signature without calling it does not.

---

## Housekeeping

### Failing tests

`tests/test_haloemu_bundle.py:85` asserts `inputs.coverage.r_min ==
pytest.approx(3.0)`, but `coverage.r_min` is
`max(trust_r_min, xi_support[0])` and the haloemu `xi_mm` support begins at
3.3175 Mpc/h. The code is right; the test hard-codes an artifact-dependent
number instead of deriving it. Failing since before the review, and unrelated to
it.

`test_bundle_to_annyun_to_liulu_nig_smoke[fRn1]` fails inside haloemu —
`high-mass continuation is limited to log10M<=14 for this gravity` — because
the default mass edges reach 14.2. It appeared partway through this work with
no annyun change involved, verified by running it at the preceding commit where
it fails identically. Both fixes are recorded in `review_followups.md`.

### Formatting and type checks

`PROJECT.md` lists these as outstanding verification. They cannot be run,
because none are configured: no `ruff`, `black`, `mypy` or `flake8` section in
`pyproject.toml`, and no `.pre-commit-config.yaml`, `setup.cfg`, `tox.ini` or
`.flake8`. Choosing and configuring a tool is a separate decision.

---

## How this was verified

The full suite was run at **every commit**, not only at the tip — 223 → 240 →
262 tests as each brings its own, with only `test_haloemu_bundle` failures
throughout, none of them from this work. That is what caught the broken
intermediate commit above; an import check alone did not.

Findings marked *reproduced* or *measured* were confirmed by running code in the
`cosemu` environment before and after the change. The manuscript builds, the
examples run, and both benchmarks run.

Fix commits, oldest first:

```
b1521b3 hod: check the default moment convention is realizable
bf6e745 cosmology: one spherical-overdensity radius for the package
e059f27 profiles: evaluate the NFW reciprocal only inside the support
9928fb2 ft: batch mcfit transforms and share interpolation weights
de9e20a velocity: split the module, fix the quadratures, and share the algebra
2aae46c velocity_pdf: remove the NIG cancellation and the kve NaN
4886323 docs: qualify the closure claim and state the untested residual model
3d926dd docs: record the review findings left open
7c274e4 velocity/streaming: close the six unblocked review findings
207bfe2 docs: correct the review finding count
```
