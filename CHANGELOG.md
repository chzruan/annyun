# Changelog

## Unreleased

### Added

- `HaloDispersionVelocityBias` (`annyun.velocity`): a velocity scheme for
  mock galaxies in which every halo gets one internal velocity dispersion
  `sigma_h`, drawn from a lognormal distribution about a median that depends
  on halo mass, and its galaxies move about the halo's bulk velocity with
  `alpha_c * sigma_h` (central) and `alpha_s * sigma_h` (satellites) per
  component. The median and the scatter are functions supplied by the caller;
  `alpha_c` and `alpha_s` are free, numbers or functions of mass, with the
  defaults 0.14 and 0.9. `populate_hod` uses it through its `sample` method:
  the draw comes after every position, so the galaxies' positions do not
  depend on the velocity scheme, and the result carries `sigma_h` of each
  galaxy's host. For a model, `evaluate` gives the residual variances
  averaged over the haloes of a mass, and `fourth_moment_ratio` the factor
  `<sigma_h^4> / <sigma_h^2>^2` that the scatter puts on fourth moments;
  annyun's own halo models do not apply that factor (2026-12-06).

- Options of that scheme, all off by default (2026-12-06). `HaloDispersionVelocityBias(radial_shape="jeans")`: a
  satellite's dispersion is `alpha_s * sigma_h` times the Jeans shape of its halo at its place (`annyun.jeans`,
  isotropic orbits, unit mean square over the halo's satellites); `populate_hod` applies it per satellite without
  drawing a random number, so positions, the centrals' velocities and the random sequence are unchanged.
  `NFWProfile(concentration_bias=eta)`: satellites on an NFW profile of concentration `eta` times the halo's;
  `c_and_R` returns the satellites' concentration and `host_c_and_R` the halo's own. `annyun.jeans` takes one
  concentration per radius.

- After a review of these additions (2026-12-07): `annyun.jeans` uses its closed form only up to 50 scale radii and
  the tabulated integral beyond (the closed form lost its digits far outside the halo: 0.75 per cent high at 100
  halo radii for a concentration of 10, wrong by a large factor at 1000; satellites, inside the halo radius, were
  never affected); `HaloModel` and the binned model refuse a velocity scheme with a radial shape, which their one
  variance per mass cannot describe; `populate_hod` refuses satellite concentrations below one, where the radius
  sampler does not always converge; a test with stored numbers fixes the random sequence of the base scheme.

- The halo models take the radial shape of the satellites' dispersion (2026-12-28), which they refused until now:
  `HaloModel.galaxy_velocity_moments` with a provider that has `radial_shape="jeans"`
  (`HaloDispersionVelocityBias`), and `BinnedHaloModel` with such a provider or with the new
  `PerBinVelocityDispersions(..., radial_shape="jeans")`. New module `annyun.radial_shape`. One-halo pairs, second
  and fourth moments, radial and transverse: a central-satellite pair has the satellite's variance at the pair
  separation, a satellite pair the profile's convolutions weighted with the shape and its square, integrated
  directly halo by halo. Two-halo pairs, every geometry: first to third moments unchanged (each satellite keeps the
  variance averaged over its halo); the fourth moments gain the factor `<S^4>` on the satellite's own fourth
  moment (`jeans_shape_fourth_moment`, 1.011 to 1.084 for concentrations 4 to 15), which Paper II had left out.
  Pair densities are unchanged, and without a shape every result is bit for bit the one of before (3016 arrays of
  both models compared with commit `2f0cfea`). Refused: shapes other than `"jeans"`, profiles other than
  `NFWProfile`. Not covered: in the finite-profile geometries the two-halo moments use the halo-mean variance also
  for pairs near a halo radius; `fourth_moment_ratio` (scatter of the halo dispersion) is still not applied.
  `HaloModel.galaxy_velocity_moments` gained `shape_quadrature_points`; `dress_with_isotropic_residual` and the
  two-halo functions an optional fourth-moment excess. Tested against mock galaxies of `populate_hod` with the same
  scheme (`tests/test_radial_shape.py`, `benchmarks/validate_radial_shape.py`): one-halo central-satellite and
  satellite-satellite second and fourth moments agree in 12 separation bins (chi2/n 0.4 to 2.6, mean 1.16) and to
  0.20 per cent or better for all pairs (errors 0.08 to 0.22 per cent), with the shape for satellite concentrations
  of 1 and 0.5 times the halo's and without it (`S = 1`), while the model of the other kind is excluded
  (chi2/n above 580); two-halo fourth moments agree to 0.17 per cent with the factor `<S^4>` and are 1.3 to 2.6 per
  cent off (13 to 32 standard deviations) without it.

- After a review of the radial shape in the halo models by three independent reviewers (2026-12-28), which found
  no wrong number in the results quoted above and reproduced them. Fixed: the models raised "radius outside the
  range of the Jeans integral" for about one value in eight of `NFWProfile(concentration_bias=...)` (0.36, 0.72,
  0.91, 1.27, ...; a rounding in the table of the shape, now built at its own radii; no failure over 1,996 values
  from 0.05 to 20). The satellite-pair integrals gained a panel at the scale radius: 48 points now give 1e-6 for
  satellite concentrations up to 30 at every separation from `1e-5` halo radii (before: 2e-4 at 15 and 8e-4 at 30
  for separations below a thousandth of the halo radius; unchanged to 1e-6 elsewhere), and satellite concentrations
  above 100, where they lose accuracy, are refused. An `NFWProfile` subclass that replaces `u_r` or `u_k` is
  refused with a shape (`annyun.radial_shape.nfw_concentration_ratio`); `HaloModel` computes the shape from the
  radii and concentrations it was built with, not from the profile object at the time of the call; an empty
  separation array is an error; the cache of shape moments is safe to use from several threads. Results with a
  shape now say so: `residual_model` is `"independent_isotropic_gaussian_at_fixed_place"`
  (`annyun.velocity.PLACE_DEPENDENT_RESIDUAL_MODEL`), `two_halo_satellite_variance` is `"halo_mean"` when only
  second-order halo moments were given, and `liulu_ingredients().conventions` carries `satellite_radial_shape`.
  Documentation corrected: the two-halo moments take a satellite's place as independent of the other halo in every
  geometry, `host_center` included, which is exact for haloes placed at random only (toy estimate of the size near
  the exclusion scale added); what Paper II found low was the model's response to the shape; the set-up of the
  validation and the range of the stated accuracy are given. Tests: 13 more, covering what the review's deliberate
  code changes showed untested (which member of a central-satellite pair gets the fourth-moment excess, satellites
  of their own concentration in the binned model, how the satellite-pair convolutions are put together, the cache
  key, the routes without fourth moments and with cell-constant occupations); the mock comparisons use 200,000
  haloes and limits set from 80 mocks of other seeds.
  After these fixes, results without a shape are still bit for bit those of commit `2f0cfea` (55,895 arrays), and
  results with a shape differ from those before the review by at most 4e-7 (satellite pairs in one halo; 3e-15
  elsewhere).

### Changed

- `BinnedHaloModel(unsupported_cells=...)` now defaults to
  `"drop-with-budget"` (was `"mask-r"`). Under the old default one bin pair
  without a value blanked the whole radial bin, so a galaxy statistic
  stopped at the largest of the bin pairs' smallest separations instead of
  the smallest (found in the galaxy tests of the halobias repository,
  2026-11-24/25). `"mask-r"` remains available. Read
  `error_budget().dropped_pair_fraction` for what was dropped. Under
  `"drop-with-budget"` a radial bin in which every cell is lost is now
  reported unsupported (it used to come back supported with zero pairs).

### Removed

- The reference Haloemu adapter `annyun.haloemu_bundle`
  (`build_binned_inputs_from_haloemu`, `HaloemuCumulativeMassFunction`), its
  test `tests/test_haloemu_bundle.py` and the `building-binned-halo-inputs`
  skill (2026-12-04). Annyun must not depend on Haloemu: Haloemu's repository
  (halobias) imports Annyun. The adapter was optional, had no caller, and no
  longer worked (it imports `haloemu.properties.vel_fine_measure`, which
  Haloemu has dropped). Whoever builds `BinnedHaloInputs` (Freyja, or code in
  halobias) owns the adapter; the last version is
  `git show aae0d0a:src/annyun/haloemu_bundle.py`.
- Everything tied to the DEGRACE simulations moved to the halobias repository,
  `analysis/annyun_degrace_validation_20261204_v1/` (2026-12-04): the halocat
  and pycorr glue `annyun._consistency` (`annyun_ingredients_from_halocat`,
  `run_consistency`, `run_consistency_jensen`; now
  `scripts/annyun_consistency.py` there), all twelve files of `scripts/`, the
  tests that need halocat (`test_consistency_ingredients.py`,
  `test_populate_integration.py`, `test_degrace_hod_velocity_validation.py`,
  `test_degrace_velocity_validation.py`), the notebooks
  `mock_vs_theory.ipynb` and `xi_gg_haloemu_vs_simulation.ipynb` with
  `_make_mock_nb.py`, the three DEGRACE write-ups in `docs/`, `validation/`
  and the untracked `results/`. annyun is a general halo-model code and now
  depends on neither halocat, Haloemu nor pycorr: the optional `populate`
  dependencies and the `slow` test marker are gone. The last annyun version
  with these files is `a6138d6`.

### Added

- `BinnedHaloModel(profile_geometry="convolved_fourth_order")`: finite
  satellite-offset geometry for the binned two-halo `cs`, `sc` and `ss`
  velocity moments.  The legacy `"host_center"` contraction (still the
  default) reads every cell's pair factor and moments at the galaxy
  separation; the new mode reads them at the host separation `|r - y|`
  over the bin's occupation-averaged satellite-profile offset kernel and
  rotates the rank-1..4 moment tensors from the host-pair axis into the
  galaxy-separation frame (`annyun.velocity.convolved_binned_two_halo_channel`,
  the binned analogue of the point-grid `convolved_fourth_order` mode, on
  the same offset geometry and rotation algebra).  `cc` and the one-halo
  term are unchanged; `sc` is the exact mirror of `cs`.  Motivation: on the
  DEGRACE max-14.5 HOD catalogues the host-centre contraction matches the
  two-halo satellite-channel moments binned by host separation to 0.5 per
  cent but under-predicts the ones binned by galaxy separation by
  `c02` +4/+1.3/+0.3 per cent and `c04` +26/+9/+4 per cent at 2-3.5/3.5-5/5-10
  Mpc/h, exactly the Stage-B deficits of the halo streaming model there;
  the finite-offset convolution of the measured host-centred statistics
  reproduces the galaxy-separation statistics within the 10-box noise.
  `BinnedHaloModel.satellite_offset_kernels()` exposes the kernels so a
  caller convolving the pair density on its own uses identical ones.
  Output nodes with `r + 2 R_h,max` beyond the tabulated range keep the
  host-centre values and are counted in the result assumptions.

- Factorised evaluation of the binned satellite-offset convolution
  (`annyun.velocity._binned_offset_operator`; `BinnedHaloModel(
  geometry_method="operator")` and `convolved_binned_two_halo_channel(
  method="operator")`, both the default).  On every source interval the
  piecewise-linear interpolants make each lattice product `F(R) m_k(R)` a
  polynomial of degree <= 5 in the local coordinate, and the rotation
  coefficients are polynomials in `gamma`, so the `mu` quadrature and the
  interpolation collapse into one sparse operator that depends on the
  `r` and offset grids only (28 weight arrays sharing one index structure,
  ~1e6 nonzeros at production resolution, ~240 MB, cached across models
  and cosmologies sharing the grids).  Per evaluation only the kernel
  weights (one trapezoid vector per kernel) and the per-cell polynomial
  coefficients are formed; the isotropic residual, which commutes with the
  rotation, is applied after the integral.  Same lattice points, same
  weights, same products, reassociated sums: agrees with the reference
  `"lattice"` evaluation (kept, for verification) to roundoff (<= 2e-15 in
  D and J on synthetic tables, <= 1.5e-12 in the production central
  moments), at ~2-3 s per channel instead of minutes at production
  resolution.  The result assumptions record which evaluation produced
  them (`offset_evaluation`).

- A typed binned Haloemu -> Annyun contract (`annyun.binned`): explicit mass
  edges, per-bin abundance, bin-pair `xi_hh` and all eight conditional
  velocity moments, per-cell VALID/EXCLUDED/MISSING/TRIMMED statuses, units,
  coverage, and provenance (`BinnedHaloInputs` and friends).
- `BinnedHaloModel`: HOD application on binned inputs with an exact
  cumulative-HMF occupation route (no bin-centre Jensen error), a tagged
  cell-constant fallback, galaxy `n_g`/`xi_gg`/velocity moments from one
  shared binned pair kernel (closure `D = n_g**2 (1 + xi_gg)` by
  construction), a real-space (ring-free, compact-support) one-halo
  satellite convolution, Gruess-type within-cell error budgets, explicit
  unsupported-cell policies, and a coarsening-sensitivity diagnostic that
  makes no convergence claim.
- `LiuluGalaxyIngredients`: plain-array real-space galaxy ingredients for
  the Liulu streaming model, bypassing Annyun's own streaming code.
- A reference Haloemu registry adapter (`annyun.haloemu_bundle`) with
  status classification of emulator NaNs, native-c12 route verification for
  LCDM and fRn1 with loud degraded fallbacks, design-box checking, and
  manifest provenance capture.  Production boundary adapters remain owned
  by Freyja.
- Acceptance tests: machine-precision agreement with Haloemu's `vel_binned`
  aggregation under a unit HOD (synthetic and live), closure, ordered-pair /
  symmetry / units / infall-sign parity, cell policies with coverage
  reports, support preflights, c12 routing, coarsening sensitivity, and a
  Haloemu -> Annyun -> Liulu NIG smoke test for both gravities.

- Galaxy pairwise velocity moments sharing the real-space 2PCF's HMF, HOD,
  satellite-profile, halo-exclusion, ordered-pair, and mass-integration
  kernels.
- Tabulated and callable halo moment providers through `m10`, `c20`, `c02`,
  with an optional complete `c30`, `c12`, `c40`, `c22`, `c04` set.
- Tabulated, callable, direct, and Gaussian velocity-bias residual-variance
  inputs for central and satellite galaxies.
- Ordered `cc`, `cs`, `sc`, and `ss` one-/two-halo results, raw moment
  densities, robust raw-density combination, zero-pair masks, LOS projection,
  and finite satellite-profile geometry through fourth order.
- A `convolved_fourth_order` geometry mode with analytic azimuth-averaged
  rank-three/rank-four raw tensor rotations, using the same cached offset
  kernels and quadrature as `convolved_second_order`.
- A runnable NumPy/callable example, scientific conventions guide, reference
  equations, and reproducible host-centre/exact-geometry benchmark.
- Analytic four-moment normal-inverse-Gaussian parameter matching and a native
  channel-aware plane-parallel streaming model, including unbinned and
  estimator-consistent binned redshift-space multipoles. NIG is the recommended
  default following the companion `liulu` validation; Gaussian and exact
  zero-velocity diagnostics remain available.
- A reproducible `halocat`-backed, ten-box DEGRACE halo-velocity validation
  with raw tensor stacking, leave-one-box-out LOS projection, direct velocity
  histograms, NIG/Gaussian log scoring, per-box caches, and two-seed convergence
  results.
- Optional velocity assignment in `populate_hod`, using the same central and
  satellite residual-variance providers as the analytical velocity model.
- A ten-box DEGRACE HOD-galaxy closure workflow with cached populated
  catalogues, exact ordered one-halo enumeration, sampled cross-host moments
  through fourth order, empirical `1 + xi_hh` inputs, pair-density closure,
  and delete-one-box uncertainty propagation.
- Reproducible measured-versus-analytical DEGRACE figures for all-galaxy
  moments through fourth order and ordered-channel second-order moments.

### Changed

- `GalaxyVelocityMomentsResult` now forwards the primary all-pair density and
  central moments directly while retaining the detailed `total` and channel
  objects.
- Second-order-only results can project LOS mean and variance; unavailable LOS
  third/fourth moments are explicitly `None`.
- Roundoff-level negative pair factors at exclusion boundaries now emit a
  diagnostic when set to zero; tolerated negative variance values remain
  unclipped and materially negative values still raise.
- `HOD` gains `check_realizable` and `uses_default_pair_moments`. The default
  factorial moments are jointly realizable only where
  `1 - exp(-N_s) <= N_c`; `populate_hod` already enforced this, and
  `HaloModel` and `BinnedHaloModel` now apply the same check whenever those
  defaults are in force, so the theory no longer predicts for occupation
  models the sampler rejects. An HOD supplying its own `NcNs` /
  `NsNs_minus_1` is not bound by the constraint and is not checked.
- `convolved_second_order` and `convolved_fourth_order` pair densities move by
  up to ~1% in the `cs`/`sc` channels from the compact-support closure below
  (measured with NFW profiles). The `ss` channel, all normalized moments,
  `host_center`, and `BinnedHaloModel` are unchanged.

- The velocity sector moved from the single `annyun.velocity_moments` module
  into the `annyun.velocity` package, split as `_algebra` / `contracts` /
  `results` / `integration` / `geometry` in that dependency order, so the
  layer boundaries are real rather than marked by an underscore that four
  modules imported across anyway. `annyun.velocity_moments` remains as a
  compatibility surface. The one deferred import that remains is
  `GalaxyVelocityMomentsResult.streaming_model`, which is a genuine direction
  inversion and is now documented as such.
- `GalaxyVelocityMomentsResult` carries `support` and `source` fields.
  `BinnedHaloModel` reports its radial coverage through `support` (read it as
  `result.supported`) instead of packing `r_valid` into `assumptions`, which
  holds provenance rather than data the caller needs.
- `HaloModel.mass_resolution_sensitivity` re-evaluates clustering on every
  other supplied mass node and reports the shift — the point-grid analogue of
  `BinnedHaloModel.coarsening_sensitivity`, and equally not a convergence
  claim. Nothing else on that path said how well the trapezoidal `log10 M`
  quadrature was resolved.
- `profile_geometry='host_center'` with `two_halo_profile='fourier'` now warns
  when the `r` grid reaches below the largest halo radius: it convolves the
  pair weight but reads halo moments at `R = r`, and inside a halo radius that
  mixes two conventions, including reading moments from inside the exclusion
  zone. The combination is recorded in the result assumptions either way.
- The pair-density closure claim is qualified where it is not exact. It holds
  identically on the host-centre path and in `BinnedHaloModel`, which share one
  pair kernel with the real-space 2PCF; the convolved reference modes rebuild
  the density by real-space quadrature and agree with `galaxy_clustering` only
  to about a percent.
- The residual dressing exists once. `dress_with_isotropic_residual` and
  `isotropic_gaussian_pair_densities` are shared by the host-centre,
  finite-profile and binned paths, replacing three hand-written copies of the
  same eight formulas; `haloemu_bundle` uses `cosmology.halo_radius_from_omega_m`
  instead of re-deriving R200c and re-hard-coding the critical density.
- The DEGRACE HOD-galaxy validation is now explicit, in the paper and in
  `docs/degrace_hod_velocity_validation.md`, that it cannot test the residual
  velocity model: the mock is populated with the same zero-mean isotropic
  Gaussian residual the theory assumes, so it validates the moment algebra
  given that model, not the galaxy–halo velocity connection.

- The four places that clamped silently outside their source range now say so.
  `interp_along_last_logx(bounds_error=False)` warns when it actually clamps,
  naming the field and both ranges, and `HaloModel._regrid_k` warns when the
  requested `k` extends past mcfit's paired grid. A flat tail that looks like a
  result is the one thing the rest of the package refuses to produce.
- `GalaxyStreamingModel.truncation_sensitivity` re-evaluates with a wider `y`
  range and reports the shift in `xi_s`. The `1` in `1 + xi` only cancels once
  the quadrature captures essentially all of the line-of-sight PDF, and NIG
  tails are heavier than the Gaussian ones the `y_max=120` default was sized
  for. The quadrature order scales with the range, so the comparison measures
  truncation rather than resolution. Like the other coarsening diagnostics it
  makes no convergence claim. The `r`-grid span the streaming quadrature
  demands is now documented next to `y_max` and `n_y` rather than only in an
  exception.
- A cosmology whose `E(z)` does not match the flat matter + Lambda form this
  package assumes is now refused at the point it enters (`HaloModel`,
  `BinnedHaloModel`, `populate_hod`) rather than used silently. Instead of
  enumerating the ways a cosmology can differ, `cosmology.validate_flat_lcdm`
  compares the assumed `E(z)` against the object's own `efunc` over a spread of
  redshifts, so radiation, massive neutrinos, curvature and a non-trivial
  dark-energy equation of state are all caught without being anticipated. A
  cosmology carrying only `Om0` is accepted -- there is nothing to disagree
  with. **Breaking** for anyone passing, say, `FlatLambdaCDM(H0, Om0,
  Tcmb0=2.725)`, whose halo radii and critical densities were previously wrong
  without saying so.
- `kernels._safe_inv` returns NaN rather than 0 where the tracer density
  vanishes. A component normalized by a vanishing density is undefined, and
  reporting `0/0` as zero is indistinguishable from a real null correlation --
  the only place in the package that resolved an undefined quantity to a
  plausible-looking number. **Breaking** for anyone reading the per-component
  fields of a central-only or satellite-free sample: `xi_1h_cs`, `xi_1h_ss`,
  `xi_2h_cs`, `xi_2h_ss` and their `P` counterparts are now NaN there. The
  totals `xi_gg` and `P_gg` are unchanged, because each component enters
  weighted by the same vanishing density and that weight is now applied before
  the value is read.
- Providers whose `evaluate` has the wrong signature are named. A
  `runtime_checkable` Protocol only checks that the method exists, so such a
  provider used to clear `isinstance` and fail several frames deeper with an
  unrelated message; the signature is now bound (not called) at the point of
  the type check.

### Performance

- `HaloModel` computes its Hankel transform products on first use rather than
  in `__init__`. They are `N_M**2` transforms and dominate construction, while
  `number_densities` and the HOD-only paths never read them: construction at
  `N_M=64` drops from ~146 ms to ~19 ms. Grid and input validation stays eager,
  so bad input still fails at construction.
- `multipoles` evaluates one `mu` hemisphere and mirrors it. `xi_s` is even in
  `mu` for this plane-parallel autocorrelation, so half the PDF evaluations
  were redundant — an exact 2x, verified against the full evaluation to 1e-16
  including for skewed moments with non-zero mean infall.
- mcfit transforms take the whole `(N_M, N_M, N_r)` cube in one call instead of
  `N_M**2` python-level calls, and the transform objects are cached per grid.
  Bit-identical, ~4.6x on the transform itself.
- `interp_along_last_logx` computes the bracketing search and weights once for
  all rows rather than calling `np.interp` per row. Bit-identical (it uses
  `np.interp`'s own arithmetic), 2-6x.
- The finite-profile geometry — separations, rotation cosines, and the
  interpolation bracket — is built once per radial chunk and offset kernel
  instead of once per mass pair per field. `cs`/`sc` offsets depend on one mass
  only, so their geometry is shared across every partner mass; all fields of a
  pair share one gather. Convolved evaluations are ~2.6x faster.
- The satellite delta-profile test is a precomputed mask rather than an
  `np.allclose` over every k mode inside the innermost loop.
- Profiled halo-excess transforms are cached on the `HaloModel`, so they
  survive across HOD evaluations instead of being rebuilt for each call.
- Host-centre residual dressing is computed once per mass chunk rather than
  once per moment, and the duplicated whole-cube halo-moment validation between
  `HaloModel` and the integrators is skipped.
- `BinnedHaloModel._lambda_ss` skips separations beyond `2 R_h`, where the
  convolution vanishes exactly, instead of evaluating the profile there.
- `benchmarks/benchmark_velocity_moments.py` gains NFW cases with an explicit
  exclusion wedge. The Gaussian toy profile with `xi_hh = 0` measures neither
  the cusp, the exclusion handling, nor the profile-normalization gate — which
  is what actually gates entering the convolved modes — and under-reported the
  cost of the configuration the paper uses.

### Fixed

- `BinnedHaloPairTables` no longer skips its bin-exchange symmetry check when a
  table carries NaN outside `VALID` cells. `np.max` over a selection
  containing NaN returns NaN and `NaN > tolerance` is `False`, so one NaN
  disabled the check for the whole table — including for the pattern
  `haloemu_bundle` produces, where wedge cells declare `xi_hh = -1` and leave
  their moments NaN. Non-finite cells are now dropped from the comparison
  instead of disabling it.
- `BinnedHaloInputs` rejects a `cumulative_n` that returns non-finite values on
  the mass-bin edges, which previously made the `n_bin` consistency check pass
  silently through the same NaN comparison.
- Offset kernels are divided by their own resolved volume integral rather than
  only checked against a tolerance. A kernel resolving to 0.996 previously
  carried that 0.4% straight into the pair density and every moment built on
  it; the correction applied is reported through
  `assumptions['offset_kernel_normalization_correction']`.
- `BinnedHaloModel._lambda_ss` takes its polar integral in the pair separation
  rather than in `mu`. The integrand `u(|x - r|)` diverges as `1/d` whenever a
  shell radius approaches the separation, and Gauss-Legendre converges slowly
  through that integrable singularity; in `d`, split at the kinks where the
  limits switch branch, the same quadrature is exact for a piecewise-polynomial
  profile. A uniform sphere now reproduces the analytic sphere-lens volume to
  machine precision at 16 nodes, against 3% error at 48 nodes before.
- The NIG log-density no longer subtracts two terms of order
  `zeta = 9 / (3*gamma2 - 4*gamma1**2)` to get an O(1) result, which lost
  precision exactly as the moments approached Gaussian. The difference is
  written as a square over a sum of positive terms, which is exact at any
  `zeta`. Separately, `scipy.special.kve` returns NaN above an argument of
  ~1.1e9 — reached by any near-Gaussian bin — so the large-argument expansion,
  exact to double precision above 1e6, is used there. `nig_pdf` previously
  raised outright on those bins.
- `NFWProfile.u_r` no longer divides by zero at `r = 0` and discards the
  result; the reciprocal is evaluated only inside the support.
- The finite-profile offset quadrature closes its final partial cell at the
  compact-support edge. Truncating at the last node below the support radius
  left an O(h) error set by node placement, so refining `transform_r` did not
  reliably reduce it — a 512-point grid could be worse than a 256-point one,
  and the normalization gate's own advice to refine could therefore fail. The
  gate and the pair quadrature now share one rule
  (`profile_geometry.close_compact_support`), so the kernel that is validated
  is the kernel that is integrated. A compact support extending past the
  offset grid now raises a specific error instead of being truncated.

### Performance

- Host-centre actual-pair chunks reuse their newly allocated `1 + xi_hh`
  buffer for HMF/HOD weighting.
- Finite-profile integration streams moment tensors and mass rows, removing
  simultaneous numerator tensors and `N_M x N_M x radius_chunk` result cubes.

### Scientific limitations

- Fourth-order finite-profile rotation assumes spherical profiles and
  transverse-plane isotropy, including
  `E[v_t1**2 v_t2**2] = m04 / 3`.
- The baseline residual model is zero-mean, isotropic, Gaussian, and
  independent of halo velocity and other residuals.
