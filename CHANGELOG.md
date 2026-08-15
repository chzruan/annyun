# Changelog

## Unreleased

### Added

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
