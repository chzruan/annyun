# Binned Haloemu → Annyun interface (`annyun.binned`)

This document specifies the typed contract by which Annyun consumes
mass-binned Haloemu halo statistics and applies an arbitrary HOD, and the
guarantees the implementation makes.  Bin averages are **never** implicitly
assigned to bin centres; the point-grid `HaloModel` remains a separate
diagnostic path fed only by point-sampled measurements.

## Ownership boundaries

- **Haloemu** (halobias) emulates halo statistics. This contract was first
  fed by its bin-pair `xi_hh` and its eight conditional pairwise velocity
  moments on `FINE_EDGES` (`vel_binned`); halobias removed both on
  2026-11-12. Since then the cumulative `n(>log10 M)` comes from `hmf` and
  the bin-pair `xi_hh` from `xi_hh_massbin` (the conversion of the
  threshold emulator `xi_hh_nbar_pt` to mass bins, since 2026-11-13); no
  emulator serves binned pairwise velocity moments, so they come from
  measurements or from a checkout of halobias `v0.2.0`.
- **Annyun** validates `BinnedHaloInputs`, applies HODs / profiles /
  residual dispersions, reduces the mass dimension, and emits
  `LiuluGalaxyIngredients` plus an explicit error budget.
- **Liulu** owns the r–t → LOS projection, velocity PDFs, and redshift-space
  clustering.  Annyun's own `streaming`/`velocity_pdf` modules are not used
  on this path (enforced by test).
- **Freyja** owns production boundary adapters and provenance enforcement.
  Annyun does not import Haloemu: its reference adapter
  (`annyun.haloemu_bundle`) was removed on 2026-12-04, because Haloemu's
  repository (halobias) itself depends on Annyun.

## Data structures (shapes, units)

`BinnedHaloInputs` carries:

| field | shape | units / convention |
|---|---|---|
| `binning.edges` | `(B+1,)` | `log10(M / (Msun/h))`; Haloemu: MG-GLAM `Mtot` (declared via `mass_convention`; **not** an SO mass) |
| `n_bin` | `(B,)` | `(Mpc/h)^-3` |
| `tables.r`, `tables.r_edges` | `(N_r,)`, `(N_r+1,)` | Mpc/h; `r_convention` declared |
| `tables.xi_hh` | `(B,B,N_r)` | symmetric bin-pair correlation |
| `tables.m10 … c04` | `(B,B,N_r)` | `(km/s)^n`; pair-weighted cell averages incl. `1+xi`; centrals about the cell's own pair-weighted mean; `dv = v2 - v1`, infall `m10 < 0`; `c02/c04/c22` per signed transverse component; higher five all-or-none |
| `tables.status` | `(B,B,N_r)` | `CellStatus`: VALID / EXCLUDED / MISSING / TRIMMED |
| `cumulative_n` | callable | `n(>log10 M)`; edge differences must reproduce `n_bin` |
| `coverage` | — | `logM_min/max`, `r_min/max`, gravity, redshift, flags |
| `provenance` | mapping | emulator entries (sha256), theta, `c12_route`, design-box check |

`velocity_unit` must be `"km/s"` (hard error otherwise).

## Exactness contract

Exact up to 1-D quadrature (no cell-constant assumption), given
`cumulative_n`:

- `n_bin` (edge differences), `n_c`, `n_s`, `n_g`;
- abundance-weighted bin-mean occupations `W̄_X,b` and occupation-weighted
  residual dispersions (`occupation_weighting="cumulative-quadrature"`);
- the **entire one-halo term** (continuous-mass route; the satellite
  self-convolution `lambda_ss` is computed by direct real-space quadrature,
  giving exact compact support and a non-negative kernel — deliberately
  different from `HaloModel`'s Fourier route, which rings on coarse
  trust-floor radial grids);
- fine → coarse aggregation at raw-density level (`coarsening_sensitivity`);
- the closure `D = n_g**2 * (1 + xi_gg)`, which holds identically because
  `xi_gg` and the velocity moments come from the same binned pair kernel.

The **single irreducible approximation** is the within-cell factorization of
the two-halo sums: replacing `⟨W_X W_Y (1+xi) m⟩_cell` by
`W̄_X W̄_Y (1+xi̅) m̅`.  Its error is a within-cell covariance between the
occupation product and the mass dependence of the tables.
`BinnedHaloModel.error_budget()` exposes a per-`(r, channel)` Grüss bound
`|Cov| ≤ osc(W_X W_Y)·osc(xi)/4`, with the occupation oscillation computed
exactly from the HOD and the table oscillation **estimated from
adjacent-cell differences** — the bound is rigorous only under that stated
assumption.  `occupation_weighting="cell-constant"` additionally assumes
cell-constant occupations and tags every result accordingly.

`coarsening_sensitivity(coarse_edges)` compares bin resolutions after
*exact* aggregation.  It is a sensitivity diagnostic only:
`convergence_claim` is always `False`, and 13-bin vs coarser agreement must
not be quoted as convergence.

## Two-halo satellite geometry (`profile_geometry`)

The binned two-halo sums weight every mass cell with `W̄_X W̄_Y (1 + xi_ab)`
and its residual-dressed raw moments.  In the default `"host_center"` mode
both are read at the galaxy separation `r`, as if every galaxy sat at its
host centre — correct for `cc`, and for the satellite channels only to
order `(R_h / r)^2`.  With `profile_geometry="convolved_fourth_order"` the
satellite channels are evaluated with the finite offsets: for a `cs` pair
at galaxy separation `r` the host pair sits at `R = r - d`, so each cell's
pair factor and raw moments are read at `|r - y|` and integrated over the
bin's occupation-averaged (`dn/dlog10M · N_s`) satellite-profile offset
kernel `K_b(y)` (`ss` uses the self-convolution `K_a * K_b`), and the
axisymmetric moment tensors are rotated from the `R̂` frame into the `r̂`
frame (`v_r = γ v_R + sqrt(1-γ²) v_T`, azimuth averaged; the same algebra as
the point-grid `convolved_fourth_order` mode, `annyun.velocity.geometry`).
This is `annyun.velocity.convolved_binned_two_halo_channel`.  Properties:

- the convolved pair density and the moment densities share one (joint)
  support — the pair factor is zero on non-VALID cells — so the channel
  moments remain `J / D` over the contributing host pairs;
- `cc` and the one-halo term are untouched; `sc` mirrors `cs` exactly;
- the velocity-space traces `m20 + 2 m02` and `m40 + 4 m22 + 8/3 m04` are
  rotation invariants (tested); the rotation moves radial into transverse
  variance where `γ < 1`, which is why the host-centre `c02`, `c22`, `c04`
  of the satellite channels are low at a few `R_h`;
- output nodes with `r + 2 R_h,max > r[-1]` cannot be convolved on the
  tabulated range and keep the host-centre values (reported as
  `host_center_tail_nodes`); extend the tables past the science range by
  `2 R_h,max` to avoid it;
- the kernels are tabulated on `offset_grid` (default `(1e-5, 1e3, 2048)`
  Mpc/h) and must integrate to unity within
  `geometry_normalization_tolerance`; `satellite_offset_kernels()` exposes
  them so that a caller convolving the pair density separately (Freyja's
  xi-only density route) uses identical kernels;
- `geometry_method="operator"` (default) evaluates the convolution through
  a grid-only sparse quadrature operator (`annyun.velocity.
  _binned_offset_operator`): the interpolation in `log R` and the `mu`
  quadrature are factored out of the per-cell work as polynomial weights
  on the source intervals, the rotation is applied after the `mu` sum and
  the residual after the integral, so a production evaluation of `cs` and
  `ss` takes seconds; the operator (~240 MB at production resolution) is
  cached in the process across models, HOD rows and cosmologies that share
  the `r` and offset grids (`geometry_operator_cache`;
  `annyun.velocity.clear_offset_quadrature_operator_cache()`).
  `geometry_method="lattice"` is the reference evaluation on the full
  `(r, y, mu)` lattice, identical to roundoff and two to three orders of
  magnitude slower; keep it for verification.  What depends on the HOD in
  this geometry: the channel weights, the per-bin kernels (occupation
  averaging within each bin over the 64-node quadrature) and the joint
  support; the operator and the per-cell polynomial coefficients do not.

## Failure policies

- **NaN is never a value**: NaN inside a VALID cell → `ValueError` at
  construction.  NaN is representable only where `status != VALID`.  NaNs
  are never converted to zero pairs.
- **EXCLUDED** is an explicit physical declaration: `|1 + xi_hh| ≤
  exclusion_tolerance` is required; the cell contributes exactly zero pairs
  and its moments are never read.
- **MISSING / TRIMMED** (`unsupported_cells`): `"drop-with-budget"` (default
  since 2026-11-25) drops the cells and charges an explicit upper bound to
  `error_budget().dropped_pair_fraction`, so that no radial bin is lost
  because one bin pair has no value there; `"mask-r"` (the default until
  then) marks affected radial bins unsupported (`r_valid`, echoed in result
  assumptions and `LiuluGalaxyIngredients.valid`); `"raise"` fails with
  counts.
- **Summing over mass bins.** Each pair of mass bins has its own smallest
  separation (for example 0.5 Mpc/h for light bins and 2.5 Mpc/h for massive
  ones). The galaxy statistic must reach the smallest of them: a bin pair
  inside its minimum separation holds no pairs. Adapters should declare
  those cells `EXCLUDED`; whatever is left without a value is dropped under
  the default policy and counted in the budget.
- **Preflights**: HOD occupancy at the lower mass edge above
  `support_occupancy_tolerance` → error (opt out explicitly with `np.inf`
  for deliberately support-bounded samples such as the unit HOD); an empty
  supported radial range → error; `cumulative_n`/`n_bin` inconsistency →
  error; satellites without a profile+cosmo → error.

## Building the inputs

Annyun no longer ships a Haloemu adapter: the caller (Freyja, or code in
halobias) builds `BinnedHaloInputs` itself.  The rules the removed adapter
used (mass edges on Haloemu `FINE_EDGES`; radial slabs below 3 Mpc/h or
outside the `xi_mm` support TRIMMED; emulator NaN cells below the
exclusion-wedge scale `1.5·(R200c(M1)+R200c(M2))` EXCLUDED, other NaN cells
MISSING; native `c12` route required) can be read in its last version:
`git show aae0d0a:src/annyun/haloemu_bundle.py`.

## Usage

```python
from annyun import (BinnedHaloModel, ZhengHOD, NFWProfile,
                    PerBinVelocityDispersions)

inputs = ...   # a BinnedHaloInputs built by the caller's adapter
model = BinnedHaloModel(
    inputs, ZhengHOD(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.2),
    cosmo=cosmo, profile=NFWProfile(),
    dispersions=PerBinVelocityDispersions(sigma_c_sq=..., sigma_s_sq=...))
ingredients = model.liulu_ingredients()   # -> Liulu TabulatedMoments/NIGPDF
budget = model.error_budget()
```

## Satellite dispersion that depends on radius

`PerBinVelocityDispersions(sigma_c_sq=..., sigma_s_sq=..., radial_shape="jeans")`
keeps one variance per bin and adds the Jeans shape of the satellites'
dispersion inside each halo: a satellite's variance is `sigma_s_sq[b]` times
`S^2(|x| / R_h)`, of unit mean over a halo's satellites, so `sigma_s_sq[b]`
stays the variance averaged over the satellites. A provider with
`radial_shape="jeans"` (`HaloDispersionVelocityBias`) is taken the same way.
The scheme is that of `populate_hod`; the physics, what is covered and the
validation are in [`galaxy_velocity_moments.md`](galaxy_velocity_moments.md),
section "Satellite dispersion that depends on radius". In this model:

- one-halo term: the pair's variance and its square are averaged over the
  pairs at each separation for every mass node, with that node's own halo
  radius and concentration (not the bin's), in the second and fourth moments;
  the convolutions use `one_halo_quadrature_points` points per panel;
- two-halo term, both `profile_geometry` modes and both `geometry_method`s:
  first to third moments unchanged; the fourth moments gain per bin
  `sigma_s_sq[b]^2 (<S^4>_b - 1)` for each satellite of the pair, with
  `<S^4>_b` averaged over the bin's mass nodes with abundance times satellite
  occupation. The spread inside a bin is not represented: neither that of
  `sigma_s^4` about `sigma_s_sq[b]^2` (left out of the binned fourth moments
  with or without a shape; for bins of 0.2, 0.4 and 0.8 dex between
  `10^13.5` and `10^14.5 Msun/h` it is about 0.3, 1.3 and 4 times the shape's
  excess when the dispersion grows as the cube root of the mass) nor its
  correlation with `<S^4>` (the excess used is 0.995, 0.98 and 0.94 of the
  exact one for those widths);
- pair densities, `xi_gg` and the coverage and error-budget reports do not
  change; the result assumptions gain `satellite_radial_shape`;
- needs `profile=NFWProfile(...)` with the NFW density; another profile, a
  subclass that replaces `u_r` or `u_k`, or another shape name is an error.
  The satellites' concentration is `concentration_bias` times the halo's;
- `liulu_ingredients().conventions` gains `satellite_radial_shape`.

The shape moments depend on the mass nodes, the separations, the profile and
the cosmology, not on the HOD or the variances: the last eight sets are kept
(by value), so a model rebuilt for each parameter vector with the same haloes
pays for them once (about 1.8 s for 20 bins of 64 nodes and 40
separations).

## Validation status

Automated (see `tests/test_binned_halo_model.py`): unit-HOD reduction
reproduces the reference pair-weighted aggregation to machine precision;
closure at 1e-12; ordered channels, symmetry, units, and `m10 < 0` parity;
all cell policies with coverage reports; support preflights.  The radial
shape of the satellites' dispersion is tested against mock galaxies in
`tests/test_radial_shape.py` (one-halo second and fourth moments with a
provider and with per-bin variances; two-halo fourth moments in every
geometry path against the algebra).  The checks
that needed live Haloemu (the `vel_binned` single-bin aggregation, native
`c12` on both gravities with loud degraded fallbacks, and the Haloemu →
Annyun → Liulu NIG smoke tests for LCDM and fRn1) were removed with the
adapter on 2026-12-04; they belong with whichever code builds the inputs.

**Remaining scientific validation** (not run automatically): DEGRACE
catalogue closure — measure binned `xi_hh` + PairVel moments on
`FINE_EDGES` from the DEGRACE boxes, feed `BinnedHaloModel`, and compare
against HOD-populated mocks (the existing ten-box machinery); verify the
Grüss budget dominates the measured within-cell error; quantify the
emulated-vs-measured input substitution; and the redshift-space comparison
through Liulu on identical bins.
