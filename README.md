<p align="center">
  <img src="docs/annyun_logo.png" alt="annyun logo" width="220">
</p>

# annyun

Halo model + HOD for real-space galaxy clustering, pairwise galaxy velocity
moments, and NIG streaming to the redshift-space 2PCF. Users supply the HMF,
halo–halo 2PCF, halo velocity moments, profiles, and galaxy velocity
dispersions; annyun performs the HOD-weighted mass integrals and returns
explicit one-/two-halo and central/satellite decompositions.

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
r = np.logspace(-1, 2.3, 256)   # to ~200 Mpc/h: the streaming model below needs r beyond y_max = 120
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

Pairwise velocity moments use the same `HaloModel`, grids, HOD moments,
profiles, exclusion, and quadrature:

```python
from annyun import TabulatedHaloPairMoments

# Canonical layout is (M1, M2, r), matching xi_hh.
halo_velocity = TabulatedHaloPairMoments(
    r=r,
    logM=logM,
    m10=m10_h,
    c20=c20_h,
    c02=c02_h,
    # Optional as one complete set, for LOS-PDF reconstruction:
    c30=c30_h,
    c12=c12_h,
    c40=c40_h,
    c22=c22_h,
    c04=c04_h,
)

velocity = hm.galaxy_velocity_moments(
    hod,
    halo_velocity,
    sigma_c_sq=sigma_c_sq,  # shape (N_M,), one-dimensional variance
    sigma_s_sq=sigma_s_sq,  # shape (N_M,), no virial relation is assumed
    profile_geometry="host_center",
)

# Native all-pair surface (the detailed object remains at velocity.total).
velocity.m10, velocity.c20, velocity.c02
velocity.c30, velocity.c12
velocity.c40, velocity.c22, velocity.c04
velocity.total.m20, velocity.total.m02
velocity.total.D, velocity.total.J10, velocity.total.J20, velocity.total.J02
velocity.total.J30, velocity.total.J12, velocity.total.J40
velocity.two_halo.cs.pair_density, velocity.two_halo.cs.valid
velocity.one_halo.cs, velocity.two_halo.sc
velocity.combined_cs_sc()  # ordered cs + sc, each included once
velocity.total_one_halo(), velocity.total_two_halo(), velocity.all_pairs()

# Non-scalar mu_los uses an outer convention: mu_los.shape + r.shape.
los = velocity.project_los(np.array([0.0, 0.5, 1.0]), standardized=True)
los.mean, los.c2, los.c3, los.c4

# Recommended four-moment redshift-space closure.
streaming = velocity.streaming_model(
    velocity_per_distance=a * H_z / h,  # km/s/(Mpc/h) for km/s moments
    pdf_model="nig",
    y_max=120.0,
    n_y=512,
)
xi_s_mu = streaming.xi_s_smu(s, mu)
xi_ell = streaming.multipoles_binned(s_edges, ell_max=4)
```

The direct ten-box DEGRACE halo-velocity validation and the independent
HOD-populated galaxy mock versus analytical velocity-moment closure are
documented in the halobias repository, in
`analysis/annyun_degrace_validation_20261204_v1/docs/`
(`degrace_velocity_nig_validation.md` and
`degrace_hod_velocity_validation.md`; moved there from annyun on 2026-12-04).
For `LCDM`, `z=0.25`, and fiducial boxes 1--10, essentially every well-sampled
four-moment cell admits a finite NIG and NIG improves held-out log score most
strongly at 15--60 Mpc/h.

`CallableHaloPairMoments`, `CallableGalaxyVelocityDispersions`, and tabulated
dispersion adapters are also available. Tabulated adapters require compatible
grids and never extrapolate. Normalized moments are `NaN` wherever the exposed
pair density `D` is zero; use the corresponding `valid` mask. Halo moment
tables for an auto sample are checked for symmetry under `M1 <-> M2`.
The higher halo fields are optional as a complete group. A provider containing
only `m10`, `c20`, and `c02` keeps the existing second-order calculation and
leaves higher result fields as `None`. LOS mean and variance remain available;
LOS `c3`, `c4`, and standardized outputs are then `None`.
`central_to_raw_moments` and `raw_to_central_moments` expose the same
recentering formulas used internally.

`GaussianVelocityBias(sigma_vir, alpha_c, alpha_s)` is the supplied baseline
velocity-bias provider. `sigma_vir` is a user-provided one-dimensional standard
deviation; the adapter returns `(alpha_c * sigma_vir)**2` and
`(alpha_s * sigma_vir)**2` and never derives a virial relation internally.
`HaloDispersionVelocityBias(..., radial_shape="jeans")` makes a satellite's
dispersion follow the Jeans shape of its halo; `HaloModel` and
`BinnedHaloModel` (also through
`PerBinVelocityDispersions(..., radial_shape="jeans")`) then predict the
one-halo second and fourth moments from the satellites' places and add the
factor `<S^4>` to the two-halo fourth moments: see
`docs/galaxy_velocity_moments.md`.
The default `host_center` geometry evaluates halo moments at `R = r` and
`R_hat = r_hat`: satellite profiles follow the `HaloModel.two_halo_profile`
pair-weight convention but do not rotate the velocity orientation. The
optional reference mode performs the finite-offset integral:

```python
# Construct hm with two_halo_profile="fourier", an extended transform_r, and
# transform_xi_hh on that grid. Tabulated exact-mode halo moments must use the
# same hm.transform_r grid; callable providers are evaluated there directly.
exact_velocity = hm.galaxy_velocity_moments(
    hod,
    halo_velocity_on_transform_r,
    sigma_c_sq=sigma_c_sq,
    sigma_s_sq=sigma_s_sq,
    profile_geometry="convolved_fourth_order",
    geometry_mu_order=16,
    geometry_radius_chunk_size=4,
)
```

Both convolved modes use the existing normalized real/Fourier satellite
profiles, cache cross-mass `ss` offset kernels, integrate the azimuth
analytically, use Gauss-Legendre quadrature in offset angle, and use
`transform_r` for the radial offset quadrature. `convolved_second_order`
retains the second-order-only contract. `convolved_fourth_order` requires the
complete higher halo set and rotates raw rank-three and rank-four tensors,
including the transverse-plane identity
`E[v_t1**2 v_t2**2] = m04 / 3`. Neither mode extrapolates halo inputs:
`transform_r` must cover all required `R = |r - y|`. The host-centre mode
remains the default.

For `N_M` masses, `N_r` output radii, `N_y=len(transform_r)`, and angular order
`N_mu`, the reference mode scales as
`O(N_M^2 N_r N_y N_mu)` per finite-profile channel. Radius chunking limits
working memory to approximately
`O(N_M N_r_chunk + N_field N_r_chunk N_y N_mu)`; the lazy symmetric
cross-profile cache can grow to `O(N_M^2 N_y)`. Fourth order evaluates five
additional raw fields and is correspondingly slower.

One-halo velocity moments use the same mass-resolved `NcNs * u_s` and
`NsNs_minus_1 * lambda_ss` kernels as `galaxy_clustering`. For an auto sample,
`cs` and `sc` are stored separately but have equal one-halo weights; summing
them once each reproduces the clustering factor of two. All channel and halo
totals add every available raw density (`D`, `J10`, ..., `J04`) before
normalization, so the reported central moments contain all between-mass and
between-channel recentering terms. In particular, `c20` includes variance
between zero-mean one-halo pairs and infalling two-halo pairs. One-halo fourth
moments integrate the mass-dependent pair variance squared inside the shared
profile kernel. The public `combine_moment_densities` utility applies the same
rule to arbitrary compatible results.

See `examples/demo.ipynb` for a self-contained end-to-end example using toy ingredients (no external data needed).
For a runnable user-array velocity example, see
`examples/velocity_moments_numpy.py`. The complete conventions, API, memory
model, benchmarks, and grid guidance are in
`docs/galaxy_velocity_moments.md`; detailed equations and validation identities
remain in `docs/galaxy_velocity_moments_spec.md`.
The native plane-parallel streaming model uses those raw pair densities and
moments directly. Its recommended four-moment closure is NIG (rather than
skew-t, following the companion `liulu` validation); see
`docs/galaxy_streaming_model.md`.
The comparisons with the DEGRACE simulations (HOD mock `xi_gg` measured with
pycorr against the annyun prediction, and the halocat loaders formerly
exported as `annyun_ingredients_from_halocat`) moved to the halobias
repository on 2026-12-04: `analysis/annyun_degrace_validation_20261204_v1/`.
annyun itself depends on neither halocat, Haloemu nor pycorr.
`populate_hod` can draw mock galaxy catalogues from halo catalogues.

## Binned halo inputs

`BinnedHaloModel` applies an HOD to halo statistics given as mass-bin averages
rather than on a mass grid (`BinnedHaloInputs`): the abundance of each mass
bin, optionally the cumulative mass function n(>M) for exact occupation
weighting, and `xi_hh` plus the pairwise velocity moments (`m10`, `c20`,
`c02`, optionally `c30` to `c04`) for each pair of mass bins. It returns
`n_c`, `n_s`, `n_g`, `xi_gg(r)` and the galaxy pairwise velocity moments
(`number_densities`, `galaxy_clustering`, `galaxy_velocity_moments`), the
inputs of Liulu's streaming model (`liulu_ingredients`), an error budget for
averaging within the mass bins and for cells without values
(`error_budget`), and a test with coarser bins (`coarsening_sensitivity`).
Cells without values are dropped by default and the dropped pair fraction is
reported (`unsupported_cells="drop-with-budget"`). With
`profile_geometry="convolved_fourth_order"` the two-halo satellite velocity
moments are averaged over the satellite positions inside their haloes. The
input contract, the cell statuses and the validation are described in
[`docs/binned_haloemu_interface.md`](docs/binned_haloemu_interface.md).

## Concepts

- One `HaloModel` instance is bound to **one redshift, one cosmology, one logM grid**.
- HOD is **plugged in at call time** so a HOD parameter scan reuses one `HaloModel`.
- All FTs use [mcfit](https://github.com/eelregit/mcfit); both r- and k-space arrays come back in the result.
- The host-centre velocity API provides `m10`, `c20`, `c02`, `c30`, `c12`,
  `c40`, `c22`, and `c04`, plus LOS projection and a native NIG/Gaussian
  streaming-model mapping to the redshift-space 2PCF.

## Conventions

- Lengths: comoving Mpc/h. Wavenumbers: h/Mpc. Masses: M_⊙/h. `log = log₁₀`.

## Status

v0.2 development line — halo-model/HOD clustering on a mass grid
(`HaloModel`) and in mass bins (`BinnedHaloModel`), HOD mock-population
utilities, galaxy velocity moments through fourth order, and NIG streaming.

## Reference

The original clustering design (2026-05-21) was removed from the tree on
2026-08-15; read it with
`git show 80cbd43^:docs/superpowers/specs/2026-05-21-annyun-design.md`.
See `docs/galaxy_velocity_moments_spec.md` for the velocity
contract, and [Ruan et al. (2026)](https://arxiv.org/html/2603.10179v1) for the
halo streaming model.
