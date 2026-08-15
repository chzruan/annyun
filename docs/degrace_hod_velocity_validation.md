# DEGRACE HOD-galaxy velocity validation

`scripts/validate_degrace_hod_velocity_moments.py` is an end-to-end closure
test between HOD-populated DEGRACE catalogues and
`HaloModel.galaxy_velocity_moments`. It was run for
`gravity="LCDM"`, `redshift=0.25`, `imodel=0`, and boxes 1--10.

## Mock construction

The script reads each native DEGRACE catalogue through `halocat`, keeps haloes
with `12.5 <= log10(M / (M_sun/h)) < 14.5`, and uses

```python
hod = ZhengHOD(
    logMcut=12.7,
    logM1=13.8,
    alpha=1.0,
    sigma=0.3,
    kappa=1.0,
)
profile = NFWProfile(c_model="duffy08", halo_def="200m")
velocity_bias = GaussianVelocityBias(
    sigma_vir=lambda logM: np.full_like(logM, 250.0),
    alpha_c=0.2,
    alpha_s=1.0,
)
```

`populate_hod(..., velocity_dispersions=velocity_bias)` assigns

```text
v_c = V_host + epsilon_c,  Var(epsilon_c,i) = 2,500 (km/s)^2
v_s = V_host + epsilon_s,  Var(epsilon_s,i) = 62,500 (km/s)^2
```

independently in each Cartesian component and for every galaxy. Satellite
positions use the same normalized NFW profile as the real-space halo model.
The constant `sigma_vir` is a deliberate closure-test choice: it isolates raw
moment accumulation and residual convolution from errors caused by resolving a
mass-dependent variance inside a broad validation mass bin.

The requested ten boxes produced 10,709,321 galaxies: on average 901,065.7
centrals and 169,866.4 satellites per box. Populated catalogues are cached
under `validation/degrace_hod_velocity/.../cache/`; this roughly 402 MB cache is
ignored by Git.

## Independent pair measurement

Pairs obey `r_vec = x_2 - x_1`, `delta_v = v_2 - v_1`, and
`v_r = dot(delta_v, r_hat)`. A deterministic signed transverse basis supplies
one transverse component, not the two-dimensional transverse speed.

Same-host `cs`, `sc`, and ordered `ss` pairs are enumerated exactly. This gave
5.17 million ordered one-halo pairs. Cross-host pairs are measured from 128
uniformly selected central anchors and 128 uniformly selected satellite
anchors per box, giving 36.26 million sampled ordered pairs. Every channel
accumulates

```text
D, J10, J20, J02, J30, J12, J40, J22, J04
```

before recentering with annyun's production conversion. Anchor weights convert
the sampled counts into physical ordered pair densities. `cs` and `sc` are
kept separate; exact one-halo enumeration verifies that their raw densities
are identical and neither a missing nor an extra factor of two is introduced.

## Halo-model prediction

The companion halo validation caches provide empirical conditional halo raw
moments and actual-pair factors in four 0.5-dex mass bins. For a mass pair,

```text
1 + xi_hh = sampled halo-pair count
            / (anchor count * neighbour number density * shell volume).
```

Thus the calculation passes `xi_hh = pair_factor - 1` to `HaloModel`; it never
uses `xi_hh` alone as a conditional pair weight. `dn_dlogM` is constructed so
that trapezoidal integration on the explicit base-10 mass coordinate exactly
recovers the halo count in every validation bin. The HOD inputs are the actual
within-bin averages of `N_c`, `N_s`, `NcNs`, and `NsNs_minus_1`, so factorial
moments are not reconstructed from products of bin averages.

The scored two-halo calculation uses
`profile_geometry="host_center"` and `two_halo_profile="point"`. This is the
mode whose equations are being tested; satellite offsets become negligible in
the scored 15--100 Mpc/h range. One-halo normalized moments are tested against
the exact Gaussian relations. The coarse, linear 2.5 Mpc/h halo-pair bins are
not used to claim a resolved one-halo profile-density validation.

## Results

Delete-one-box jackknife errors are calculated independently for the galaxy
measurement and the empirical halo inputs, then combined in quadrature. Cells
must contain at least 10,000 sampled pairs for the two-halo score.

| Diagnostic | Cells | Fraction within 2 sigma | Median absolute z | Maximum absolute z |
|---|---:|---:|---:|---:|
| Two-halo `m10`, `c20`, `c02`, ordered channels | 351 | 0.9772 | 0.569 | 2.740 |
| Two-halo third/fourth moments, ordered channels | 585 | 0.9761 | 0.515 | 2.729 |
| Two-halo all-galaxy moments through fourth order | 272 | 1.0000 | 0.310 | 1.739 |
| Two-halo pair density, channels plus total | 151 | 0.9735 | 0.504 | 2.477 |
| One-halo Gaussian moment relations | 32 | 0.9688 | 0.727 | 2.282 |

The normalized one-halo values also provide a direct scale check. The measured
central--satellite variances are 65,064.7 and 64,929.8 `(km/s)^2` in the radial
and signed-transverse components, compared with the analytic 65,000. The
satellite--satellite values are 124,972.8 and 124,766.3 `(km/s)^2`, compared
with 125,000. Fourth moments close on `3 S2^2`, `S2^2`, and `3 S2^2` without
replacing the pair-weighted mean of `S2^2` by the square of a mean.

The results support the implemented raw-moment mixture, all four residual
variance combinations, ordered channel normalization, one-component
transverse convention, and third/fourth Gaussian convolution. The few
individual greater-than-2-sigma cells are consistent with the expected tail
of hundreds of correlated tests and are concentrated in lower-count
satellite channels; the raw-density-combined all-galaxy prediction has no such
outlier.

## Reproduction and outputs

First produce the empirical halo-pair caches if necessary:

```bash
micromamba run -n cosemu python3 scripts/validate_degrace_velocity_nig.py
```

Then populate and validate the galaxy mocks:

```bash
micromamba run -n cosemu python3 \
    scripts/validate_degrace_hod_velocity_moments.py
```

Generate the measured-versus-analytical figures with

```bash
micromamba run -n cosemu python3 \
    scripts/plot_degrace_hod_velocity_comparison.py
```

The compact tracked products are

- `validation/degrace_hod_velocity/LCDM_z0.25_m0_b1-10/summary.json`;
- `validation/degrace_hod_velocity/LCDM_z0.25_m0_b1-10/stacked_moments.npz`.
- `validation/degrace_hod_velocity/LCDM_z0.25_m0_b1-10/two_halo_all_galaxy_moments.png`;
- `validation/degrace_hod_velocity/LCDM_z0.25_m0_b1-10/two_halo_ordered_channels.png`.
- `validation/degrace_hod_velocity/LCDM_z0.25_m0_b1-10/one_halo_velocity_moments.png`.

The detailed cell table and populated catalogues remain reproducible ignored
caches. Change a CLI parameter or pass `--overwrite-cache` to regenerate them;
cache signatures include the source catalogue metadata, grids, HOD, profile,
velocity bias, sampling controls, and random seeds.

## What this test does and does not constrain

The mock galaxies are populated by `populate_hod` with a zero-mean, isotropic
Gaussian residual at a mass-independent `sigma_vir`, which is exactly the
residual model `HaloModel.galaxy_velocity_moments` assumes. The mock and the
theory therefore share the assumption under test.

Consequently this comparison validates the *moment algebra* — HOD factorial-
moment weighting, satellite-profile kernels, residual convolution, raw-moment
accumulation, and the ordered-channel bookkeeping — **given** the residual
model. It cannot detect a wrong model of satellite kinematics, and the
one-halo term is where such an error would matter most, since it dominates the
Fingers-of-God.

What *is* tested independently: the conditional halo-centre moments entering
the two-halo terms are measured from the DEGRACE catalogues themselves, so the
halo sector is a genuine comparison, as is
`docs/degrace_velocity_nig_validation.md` for the halo pairwise moments and the
NIG closure. The untested piece is specifically the galaxy–halo velocity
connection:

- satellite residuals are independent between the two galaxies of a pair, so
  the suppression expected for two satellites at small separation in a shared
  potential is absent;
- residuals are independent of radius within the host, so there is no
  `sigma(r|M)`;
- residuals are isotropic and uncorrelated with infall.

Constraining these needs satellite velocities from subhaloes or particles
rather than from an HOD mock built on the same prescription.
