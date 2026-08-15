# Galaxy velocity moments

`HaloModel.galaxy_velocity_moments` is the high-level entry point. It reuses
the same `HaloModel`, `HOD`, normalized satellite `Profile`, halo exclusion,
and trapezoidal mass integration as `HaloModel.galaxy_clustering`. The only
additional ingredients are a conditional halo velocity-moment provider and a
central/satellite residual-velocity provider.

```python
from annyun import GaussianVelocityBias, TabulatedHaloPairMoments

halo_velocity = TabulatedHaloPairMoments(
    r=hm.r,
    logM=hm.logM,
    m10=m10_h,
    c20=c20_h,
    c02=c02_h,
)
residual_velocity = GaussianVelocityBias(
    sigma_vir=sigma_vir,  # callable or array, one-dimensional std. deviation
    alpha_c=0.2,
    alpha_s=1.0,
)
velocity = hm.galaxy_velocity_moments(
    hod,
    halo_velocity,
    residual_velocity,
)

# Native all-galaxy result surface.
velocity.r, velocity.pair_density, velocity.m10, velocity.c20, velocity.c02
velocity.project_los([0.0, 0.5, 1.0]).c2

# Research-level ordered decompositions remain available.
velocity.channel("cs", halo_term="1h")
velocity.channel("sc", halo_term="2h")
velocity.one_halo.ss.J20
velocity.total.J10
```

The complete runnable version, including a custom satellite profile and
callable halo moments, is
[`examples/velocity_moments_numpy.py`](../examples/velocity_moments_numpy.py).

## Coordinates, units, and ordering

The mass coordinate is
`logM = log10(M / (M_sun/h))`. The HMF input is explicitly
`dn_dlogM = dn/dlog10M`, with units `(h/Mpc)^3` per dex, and every mass
integral is trapezoidal in the supplied `dlog10M` coordinate. No code attempts
to infer an HMF convention from its values.

Distances `r` are comoving `Mpc/h`. The canonical halo-pair table layout is
`(M1, M2, r)`. Velocity units are chosen by the user and must be consistent;
the usual choice is `km/s`. A moment `mpq` or `cpq` then has units
`(km/s)^(p+q)`. Pair density `D` has units `(h/Mpc)^6`, and `Jpq` has units
`D * velocity^(p+q)`.

For an ordered pair,

```text
r_vec   = x_2 - x_1
delta_v = v_2 - v_1
v_r     = dot(delta_v, r_hat).
```

Coherent infall therefore normally has `m10 < 0`. `v_t` is one signed
transverse Cartesian component, not the magnitude of the two-dimensional
transverse velocity. Isotropy makes moments with an odd power of `v_t` vanish
after orientation averaging.

Satellite profiles are normalized number-density profiles:
`integral d^3x u_s(x|M) = 1` and `u_s(k=0|M) = 1`. Thus `u_r` has units
`(h/Mpc)^3` and `u_k` is dimensionless.

## Galaxy velocities and HOD moments

For galaxy type `X` in `{c, s}`, the baseline model is

```text
v_X = V_halo + epsilon_X,
```

where each Cartesian component of `epsilon_X` is a zero-mean Gaussian with
user-supplied one-dimensional variance `sigma_X_sq(M)`. Residuals are assumed
isotropic, independent of halo-pair velocity, independent between distinct
haloes, and independent between satellites in one halo. Setting
`sigma_c_sq=0` makes centrals follow halo bulk velocities. `GaussianVelocityBias`
only applies `(alpha_X * sigma_vir)^2`; it never derives `sigma_vir`.

One-halo pair counts use the HOD methods `NcNs` and `NsNs_minus_1` directly.
The velocity code never replaces them with products. The base `HOD` defaults
do encode a model choice: `NcNs = N_s` and
`NsNs_minus_1 = N_s**2`, corresponding to the documented central condition
and Poisson satellite factorial moment. Override those methods for a different
HOD stochastic model. `ZhengHOD` inherits these defaults.

The same residual provider can be used when making a validation mock:

```python
galaxies = populate_hod(
    halos,
    hod,
    profile,
    cosmo,
    z,
    box_size,
    rng=rng,
    velocity_dispersions=residual_velocity,
)
```

In this mode `halos` must contain `vx`, `vy`, and `vz`. The output adds those
three fields, with each galaxy velocity equal to its host velocity plus an
independent isotropic Gaussian residual. The provider is evaluated on the
sorted unique halo masses, so tabulated providers still require an exact grid
and no mock-generation interpolation or extrapolation is introduced.

## Pair densities and normalization

All internal channels are ordered: `cc`, `cs`, `sc`, and `ss`. In an auto
sample, one-halo `cs` and `sc` have equal kernels and are stored separately.
The all-pair total adds each exactly once, reproducing the real-space 2PCF's
factor of two. `NsNs_minus_1` already counts ordered distinct satellite pairs,
so `ss` receives no extra factor.

For two haloes, the actual-pair kernel contains

```text
dn/dlogM1 <N_X|M1> dn/dlogM2 <N_Y|M2> [1 + xi_hh]
```

plus the profile and exclusion treatment owned by `HaloModel`. It uses
`1 + xi_hh`, not the correlation excess alone, because velocity moments are
conditioned on actual pairs. One-halo pair densities are the shared
mass-resolved `dn/dlogM * NcNs * u_s` and
`dn/dlogM * NsNs_minus_1 * lambda_ss` kernels.

The returned `D` values are unnormalized ordered pair densities. They close
against clustering as

```text
D_all = n_g**2 * (1 + xi_gg).
```

The real-space clustering fields use subpopulation normalizations; for
example `D_1h_cs = n_c n_s xi_1h_cs` and
`D_2h_cs = n_c n_s (1 + xi_2h_cs)`. This conversion is why one-halo terms have
no unity contribution while two-halo terms do.

Halo exclusion is represented by `xi_hh=-1`, giving an exactly zero
two-halo pair kernel. Values with `1 + xi_hh` materially below zero raise a
validation error rather than being clipped. A negative value that lies within
the configured numerical tolerance is treated as exclusion roundoff, set to
zero, and reported with a `RuntimeWarning`; this correction is never silent.
Tolerated negative variance values are preserved rather than clipped, while
materially negative variances raise. At any output radius with
`D == 0`, every raw density remains finite (normally zero), `valid` is false,
and normalized moments are `NaN`.

## Raw and central moments

Masses, channels, and halo terms are mixed only through raw moment densities:

```text
D_total   = sum D_A
Jpq_total = sum Jpq_A
mpq       = Jpq_total / D_total.
```

Central moments are formed only after that sum. In particular,
`c20 = m20 - m10**2`; averaging input `c20` values directly would lose the
variance between components with different infall means. The same rule is
used through fourth order. `central_to_raw_moments`,
`raw_to_central_moments`, and `combine_moment_densities` expose the tested
lower-level operations.

## Geometry and implemented moment orders

`profile_geometry="host_center"` is the default and inference-oriented mode.
Halo moments are evaluated at the observed separation with `R=r` and
`R_hat=r_hat`. Pair weights follow the model's existing `two_halo_profile`
choice: `"point"` uses the point-tracer limit, while `"fourier"` uses the same
profile-convolved excess kernel as the real-space 2PCF. It supports
`m10`, `c20`, `c02`, `c30`, `c12`, `c40`, `c22`, and `c04`. The five higher
halo fields are optional as one complete set; second-order-only providers
remain valid.

`profile_geometry="convolved_second_order"` is an opt-in reference
quadrature. It integrates finite isotropic satellite offsets, evaluates
`xi_hh` and halo moments at the halo-centre separation `R`, and rotates radial
and transverse tensors through second order. It requires
`two_halo_profile="fourier"`, a sufficiently broad `transform_r`, and matching
`transform_xi_hh`. It never extrapolates. `cc` uses the exact delta-profile
shortcut. Higher-order input with this geometry raises `NotImplementedError`:
use `profile_geometry="convolved_fourth_order"` instead.

`profile_geometry="convolved_fourth_order"` uses the same profile kernels,
exclusion, offset geometry, interpolation, and quadrature, but requires the
complete higher halo moment set. It first applies the Gaussian residual
transform and central-to-raw conversion, then analytically rotates and
azimuth-averages the rank-three and rank-four raw tensors before accumulating
`J30`, `J12`, `J40`, `J22`, and `J04`. Transverse-plane isotropy fixes the
otherwise missing cross-component moment as
`E[v_t1**2 v_t2**2] = m04 / 3`. Central moments are still formed only after
offset and mass integration.

LOS projection always returns `mean` and `c2`. With higher halo inputs it also
returns `c3`, `c4`, and optionally standardized skewness/excess kurtosis.
Without them, `c3` and `c4` are explicitly `None`. A scalar `mu_los` preserves
the radius shape; an array uses the outer shape `mu_los.shape + r.shape`.
These moments can be mapped to the redshift-space 2PCF with the native NIG or
Gaussian streaming model described in
[`galaxy_streaming_model.md`](galaxy_streaming_model.md). NIG is the
recommended four-moment closure following the companion `liulu` validation.

## Performance and cache behavior

Let `N_M`, `N_r`, `N_y`, and `N_mu` be the mass, output-radius, offset-radius,
and angular sizes. Host-centre integration scales as
`O(N_channel N_field N_M^2 N_r)`. `mass_chunk_size` limits its largest
integration tensors to `(mass_chunk_size, N_M, N_r)`, but evaluated callable
or tabulated halo fields themselves still occupy `O(N_field N_M^2 N_r)`.

Finite-profile mode scales as
`O(3 N_field N_M^2 N_r N_y N_mu)` for the finite `cs`, `sc`, and `ss`
channels. `N_field` is four raw densities through second order and nine
through fourth. `geometry_radius_chunk_size` limits each dominant angular
tensor to `(radius_chunk_size, N_y_active, N_mu)`. Mass integration uses
reusable `(N_M, radius_chunk_size)` rows rather than
`(N_M, N_M, radius_chunk_size)` cubes. `geometry_mu_order` is an accuracy
control, not an optimization shortcut; convergence must be tested.

`HaloModel` eagerly caches profile and halo-correlation transforms. Exact mode
then lazily caches symmetric cross-profile offset kernels by mass pair inside
the model's geometry cache. A warm repeat avoids those transforms. The
worst-case cross-profile cache is approximately
`N_M(N_M+1) N_y / 2` float64 values and persists for the lifetime of the
`HaloModel` (separate tolerance choices create separate cache entries).

Representative incremental timings from
[`benchmarks/benchmark_velocity_moments.py`](../benchmarks/benchmark_velocity_moments.py)
on the development CPU are:

| geometry | order | `N_M` | `N_r` | time | peak traced memory |
|---|---:|---:|---:|---:|---:|
| host centre | 2 | 16 | 64 | 0.017 s | 0.86 MiB |
| host centre | 4 | 16 | 64 | 0.040 s | 1.91 MiB |
| host centre | 2 | 32 | 128 | 0.030 s | 4.60 MiB |
| convolved, warm | 2 | 4 | 8 | 0.205 s | 0.32 MiB |
| convolved, warm | 2 | 6 | 12 | 0.821 s | 0.48 MiB |
| convolved, warm | 4 | 4 | 8 | 0.406 s | 0.70 MiB |

These are implementation comparisons, not portable absolute timings;
`tracemalloc` reports incremental allocations during the calculation and does
not include arrays already owned by `HaloModel`. Exact mode is already roughly
one to two orders of magnitude slower at much smaller grids.

For host-centre production work, a practical starting range is `N_M=20--60`,
`N_r=50--300`, and `mass_chunk_size=4--16`. For exact validation, start with
`N_M=4--12`, `N_r=8--30`, `N_y=128--512`, and `N_mu=8--32`, then increase each
independently until the required observable converges. Scientific convergence,
profile support, and exclusion resolution—not these ranges—set the final grid.

## Scientific limitations

- Residual velocities are Gaussian, isotropic, zero mean, and independent as
  described above; assembly bias or environment-dependent residuals are absent.
- Satellite positions follow the supplied spherical profile. Profile/velocity
  correlations and anisotropic satellite kinematics are absent.
- Finite-profile tensor rotation assumes spherical profiles and full isotropy
  in the two-dimensional transverse velocity plane. Anisotropic satellite
  kinematics would require additional tensor components.
- Reconstructing a full velocity PDF remains a closure problem. The streaming
  module supplies an NIG four-moment closure and a Gaussian baseline; neither
  is the exact PDF for an arbitrary multimodal pair population.
