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

## Satellite dispersion that depends on radius

`HaloDispersionVelocityBias(radial_shape="jeans")` gives a satellite at
offset `x` from the centre of its halo the one-dimensional variance

```text
sigma_s^2(M) * S^2(|x| / R_h),
```

with `S^2` the Jeans shape of `annyun.jeans` (isotropic orbits of NFW
satellites in an NFW halo) normalised to unit mean over the satellites of the
halo, so `sigma_s^2 = (alpha_s * sigma_h)^2` stays the variance averaged over
a halo's satellites, also when the satellites have their own concentration
(`NFWProfile(concentration_bias=eta)`). `populate_hod` draws mock galaxies
with it, and both halo models take it from the provider:

```python
from annyun.velocity import HaloDispersionVelocityBias

scheme = HaloDispersionVelocityBias(
    sigma_median=sigma_median,   # callable: median halo dispersion, km/s
    alpha_c=0.14,
    alpha_s=0.9,
    radial_shape="jeans",
)
velocity = hm.galaxy_velocity_moments(hod, halo_velocity, scheme)
velocity.assumptions["satellite_radial_shape"]     # "jeans"
```

Any provider with an attribute `radial_shape = "jeans"` is treated the same
way; its `evaluate` must return the variance averaged over a halo's
satellites. The direct arrays `sigma_c_sq=` and `sigma_s_sq=` cannot carry a
shape. The halo model needs an `NFWProfile` with its own density: the shape
and its unit mean are those of NFW satellites, so another profile, or a
subclass that replaces `u_r` or `u_k`, is refused. The ratio `eta` of the
satellites' concentration to the halo's is the profile's `concentration_bias`;
a subclass that changes only `c_and_R` has `eta = 1`, as in `populate_hod`.

What the shape changes (`annyun.radial_shape`), with `u` the satellite profile
and `*` the convolution in three dimensions:

| pairs | moments | with the shape |
| --- | --- | --- |
| every pair | pair densities, `xi_gg` | unchanged, bit for bit |
| one halo, central-satellite | second and fourth, radial and transverse | the pair's variance is `sigma_c^2 + sigma_s^2 S^2(r / R_h)`: the satellite sits at the pair separation |
| one halo, satellite-satellite | second and fourth, radial and transverse | the pair's variance is `sigma_s^2 (S_1^2 + S_2^2)`; its mean over the pairs at `r` is `2 sigma_s^2 (u S^2 * u) / (u * u)` and its mean square `2 sigma_s^4 [(u S^4 * u) + (u S^2 * u S^2)] / (u * u)` |
| one halo | first and third | zero, as without the shape |
| two haloes | first, second, third | unchanged: each satellite keeps the variance averaged over its halo |
| two haloes | fourth | each satellite adds `sigma_s^4 (<S^4> - 1)` to `c22` and three times that to `c40` and `c04` |

With `v` the variance of a one-halo pair, `m20 = m02 = <v>`, `m22 = <v^2>` and
`m40 = m04 = 3 <v^2>`, averaged over the pairs of each mass and then over
masses with the one-halo pair weights. The convolutions are integrated
directly, halo by halo (five Gauss-Legendre panels over the place of one
satellite; `shape_quadrature_points`, default 48), and only their ratios to
`u * u` are used, so the pair counts stay those of the model without the
shape. Against 3000 points, for separations from `1e-5` to 2 halo radii, the
ratios are accurate to 1e-6 for satellite concentrations up to 30, 4e-6 up to
60 and 3e-4 up to 100; above 100 the integrals are refused (`ValueError`).
They depend on the profile and the grids only: `HaloModel` keeps them (for the
radii and concentrations it was built with), and the last eight sets are kept
across models, so a scan of HOD or velocity parameters does not repeat them.

A satellite's velocity about its halo is a mixture of Gaussians of different
variances. Its variance is `sigma_s^2`, which is all the two-halo moments up
to third order need, but its fourth moment is `3 sigma_s^4 <S^4>` with
`<S^4>` the mean over the halo's satellites (`jeans_shape_fourth_moment`:
1.011 to 1.084 for concentrations 4 to 15, larger for less concentrated
satellites). The excess is isotropic, so it adds to the fourth moments in the
same way in every `profile_geometry`. Paper II left this factor out; there
the model's response to the shape in the fourth moments was low between 1 and
20 Mpc/h (its Section 6, options A and A + C).

Results with a shape carry `residual_model =
"independent_isotropic_gaussian_at_fixed_place"` in their assumptions (without
one: `"independent_isotropic_gaussian"`), and `two_halo_satellite_variance =
"halo_mean_with_fourth_moment_factor"`, or `"halo_mean"` when only second-order
halo moments were given.

Not covered:

- A shape other than `"jeans"` is an error (`ValueError`), and so is a profile
  that is not an `NFWProfile` with the NFW density (`NotImplementedError`): no
  shape is left out silently.
- The place of a satellite in pairs of two haloes. In every
  `profile_geometry`, `host_center` included, the two-halo moments use the
  variance averaged over all satellites of a halo. That is exact when the
  place of a satellite in its halo says nothing about the galaxy of the other
  halo, as for haloes placed at random (the two-halo validation below). Among
  clustered haloes the pairs at a given separation select places: inside the
  exclusion scale only satellites on the near side of their halo, away from
  its centre, reach the other galaxy. The finite-profile geometries model
  that selection for the positions and the halo velocities, not for the
  variance; `host_center` does not model it at all. The third moments miss a
  term of the same origin, `3 sigma_s^2` times the covariance of the halo
  infall with `S^2` over the pairs. The size has not been measured on a
  catalogue. A toy estimate from the review (one halo of radius 1.3 Mpc/h and
  concentration 5.7, a central of another halo, a power-law `xi_hh` with a
  sharp exclusion at 1.9 Mpc/h, `sigma_s` = 450 km/s on a halo `c20` of
  (250 km/s)^2): the mean `S^2` of the satellites in such pairs is 0.79 and
  0.91 at 1.0 and 1.6 Mpc/h, 1.03 at 2.2 and within 0.001 of one from 3 Mpc/h.
  The central-satellite `c20` of such pairs is then 16 and 7 per cent below
  the model's at 1.0 and 1.6 Mpc/h, 2.2 and 0.8 per cent above it at 2.2 and
  2.6, and within 0.1 per cent of it from 3 Mpc/h; the fourth moment differs
  by about twice as much. Without exclusion `c20` stays within 1.2 per cent
  in the same toy.
- A scatter of the halo dispersion at fixed mass: the models' fourth moments
  lack `fourth_moment_ratio`, with or without a shape.

Size of the effect in the one-halo term, for the set-up of the validation
below (haloes of `10^13.2` to `10^14.8 Msun/h`, as many per decade at every
mass, radii 0.6 to 2.1 Mpc/h, concentrations 6.8 to 5.1; a median halo
dispersion of 198 to 677 km/s without scatter, `alpha_c = 0.3`,
`alpha_s = 0.9`, `eta = 1`): the central-satellite second moment is 0.93,
1.15, 0.94 and 0.80 times the one without the shape at 0.05, 0.3, 1 and
2 Mpc/h, and the fourth moment 0.81, 1.34, 0.91 and 0.64 times; for satellite
pairs 1.02, 1.11, 1.02, 0.93 and 1.06, 1.24, 1.06, 0.87.

Validation against mock galaxies drawn with the same scheme
(`benchmarks/validate_radial_shape.py`, 2026-12-28; a smaller version runs in
`tests/test_radial_shape.py`). One million haloes at random places in a box
of 1024 Mpc/h, masses `10^13.2` to `10^14.8 Msun/h` flat in the logarithm,
Gaussian bulk velocities of 300 km/s per component; a Zheng HOD
(`logMcut = 12.5`, `logM1 = 13.7`, `alpha = 1`, `sigma = 0.3`, `kappa = 1`);
the halo dispersion `170 (M / 10^13)^(1/3)` km/s without scatter,
`alpha_c = 0.3`, `alpha_s = 0.9`. That gives 3.2 million central-satellite and
10 million satellite-satellite pairs in one halo, in 12 bins between 0.03 and
2.4 Mpc/h, with jackknife errors over haloes:

| mock | pairs | moments | chi2/n, 12 bins | all pairs: mock / model - 1 | model of the other kind: chi2/n | all pairs |
| --- | --- | --- | --- | --- | --- | --- |
| shape, `eta = 1` | cs | second | 0.64 to 1.43 | -0.06 to +0.09 +- 0.09 % | 1600 to 2700 | +0.06 to +0.22 % |
| | cs | fourth | 0.66 to 1.84 | -0.07 to +0.20 +- 0.21 % | 1000 to 2100 | +1.6 to +1.9 % |
| | ss | second | 0.81 to 1.11 | 0.00 to +0.03 +- 0.08 % | 790 to 1100 | +0.7 to +0.8 % |
| | ss | fourth | 0.56 to 1.49 | 0.00 to +0.19 +- 0.19 % | 580 to 950 | +2.5 to +2.7 % |
| shape, `eta = 0.5` | cs | second | 0.63 to 2.49 | -0.07 to +0.09 +- 0.09 % | 2500 to 4800 | -0.05 to +0.12 % |
| | cs | fourth | 0.44 to 2.59 | -0.10 to +0.20 +- 0.22 % | 1800 to 3400 | +2.2 to +2.5 % |
| | ss | second | 0.80 to 1.45 | -0.02 to +0.01 +- 0.09 % | 1100 to 1600 | +1.2 % |
| | ss | fourth | 0.55 to 1.48 | -0.05 to +0.14 +- 0.19 % | 810 to 1300 | +3.9 to +4.1 % |
| no shape (`S = 1`) | cs | second | 0.64 to 1.51 | -0.09 to +0.06 +- 0.09 % | 1500 to 2600 | -0.21 to -0.06 % |
| | cs | fourth | 0.64 to 1.90 | -0.12 to +0.10 +- 0.21 % | 940 to 1900 | -1.8 to -1.6 % |
| | ss | second | 0.88 to 1.08 | +0.01 to +0.04 +- 0.08 % | 890 to 1300 | -0.7 % |
| | ss | fourth | 0.67 to 1.58 | +0.04 to +0.20 +- 0.18 % | 780 to 1300 | -2.4 to -2.2 % |

Each row gives the range over the moments of that order (`m20`, `m02`;
`m40`, `m22`, `m04`) and over the two models (`HaloModel` and
`BinnedHaloModel`, which agree with each other to 0.1 per cent here). "All
pairs" puts every pair of the separation range in one bin; the error is the
largest of the row. The model of the other kind is the one without the shape
for the first two mocks and the one with it for the third. Over the 60 cases
the all-pairs ratio is at most 0.20 per cent from one and at most 1.3 times
its error; chi2/n averages 1.16 (1.09, 1.27 and 1.12 for the three mocks),
the largest single pull is 3.3, and the odd moments are zero within 3.5
errors. The 60 cases are not independent: the three mocks have the same
haloes and random seed, the two models are compared with the same galaxies,
and the moments of one pair type share their pairs. The independent evidence
is the second set of mocks below and, in the tests, 80 smaller mocks of
other seeds (largest pull 4.6, largest chi2/n 3.9). The all-pairs second
moment of central-satellite pairs hardly tells
the two schemes apart, because the shape has unit mean over the satellites:
the difference is in the dependence on separation.

Pairs in two haloes: 8 realisations of 120,000 cold haloes of one dispersion
(bulk 40 km/s, `sigma_h` 400 km/s, `eta = 0.5`, `<S^4>` 1.027 to 1.043),
62 million central-satellite and 102 million satellite-satellite pairs
between 3 and 12 Mpc/h, errors from the scatter of the realisations. With the
factor `<S^4>` the second moments are -0.04 to -0.08 +- 0.05 per cent from
the model and the fourth moments -0.08 to -0.17 +- 0.10 per cent; without it
the fourth moments of the mock are 2.5 to 2.6 per cent (cs, 27 to 32 standard
deviations) and 1.3 to 1.4 per cent (ss, 13 to 16) above the model
(`alpha_c = 0.2`, `alpha_s = 1`, concentration 12 for every halo). The
haloes are placed at random, so this tests the factor and not the assumption
that a satellite's place is independent of the other halo (see "Not covered").

A second set of mocks (`--seed 7`) gives the same picture: chi2/n between 0.65
and 2.2 (mean 1.14), all-pairs ratios within 0.45 per cent and 2.0 errors of
one, and two-halo fourth moments within 0.09 +- 0.08 per cent with the factor
and 14 to 34 standard deviations off without it.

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
  With a radial shape a satellite's residual is Gaussian at its place only:
  over a halo's satellites it is a mixture of Gaussians, with the fourth
  moment `3 sigma_s^4 <S^4>`.
- Satellite positions follow the supplied spherical profile. The one
  dependence of a satellite's velocity on its place that the models know is
  the radial shape of its dispersion (section "Satellite dispersion that
  depends on radius"); anisotropic satellite kinematics are absent.
- Finite-profile tensor rotation assumes spherical profiles and full isotropy
  in the two-dimensional transverse velocity plane. Anisotropic satellite
  kinematics would require additional tensor components.
- Reconstructing a full velocity PDF remains a closure problem. The streaming
  module supplies an NIG four-moment closure and a Gaussian baseline; neither
  is the exact PDF for an arbitrary multimodal pair population.
