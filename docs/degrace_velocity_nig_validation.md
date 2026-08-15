# DEGRACE halo velocity and NIG validation

This validation uses the fiducial DEGRACE catalogues selected by

```text
gravity = LCDM
redshift = 0.25
imodel = 0
ibox = 1, ..., 10
```

Catalogue paths, the 1024 Mpc/h periodic box size, the standard mass bins,
the 2.5 Mpc/h velocity separation bins, and catalogue loading all come from
`halocat`. The source catalogues are the fiducial `DESI_MGx100/data/GR`
realizations at snapshot 137.

## Method

The full low-mass pair census to 150 Mpc/h contains billions of pairs per
box. The validation therefore uses a reproducible stratified Monte Carlo
estimator implemented in
[`scripts/validate_degrace_velocity_nig.py`](../scripts/validate_degrace_velocity_nig.py):

- load each catalogue with `halocat.io.read_catalogue`;
- retain the standard mass bins `[12.5, 13.0, 13.5, 14.0, 14.5]`;
- select 64 uniform object-1 anchors in each mass bin and find their periodic
  neighbours with a `cKDTree`;
- accumulate pair-weighted raw radial/transverse tensor sums through fourth
  order and direct signed LOS-velocity histograms;
- combine raw sums across nine training boxes and recenter with annyun's
  production `moments_from_densities` implementation;
- project those tensor moments with annyun's production LOS formulas; and
- compare the moment-matched NIG and Gaussian densities with the direct
  histogram in the held-out tenth box.

The procedure is repeated for every leave-one-box-out fold. LOS histograms
use eight bins in `|mu|`, 25 km/s velocity bins over `[-4000, 4000]` km/s,
and the correct pair reordering for negative `mu`. A cell is scored only with
at least 1000 training and 100 held-out pairs. Positive
`NLL_G - NLL_NIG` means NIG predicts the held-out velocities better.

The aggregate sample is stratified, not halo-abundance weighted: every mass
bin supplies the same number of anchors. Metrics are therefore descriptive
sampled-pair averages across the tested conditional mass channels. Per-channel
results in the cell table are the appropriate quantities for scientific use.

## Results

Two independent anchor seeds were run as a Monte Carlo convergence check.

| quantity | seed 260716 | seed 260816 |
|---|---:|---:|
| sampled tensor pairs | 16,675,117 | 16,706,954 |
| scoreable held-out pairs | 15,764,646 | 15,802,173 |
| scoreable cells | 19,164 | 19,220 |
| NIG-feasible sampled-pair fraction | 1.000000 | 0.999993 |
| Gaussian-fallback sampled-pair fraction | 0 | 0.000007 |
| mean `NLL_G - NLL_NIG` [nat/pair] | 0.001462 | 0.001292 |
| sampled-pair fraction in cells favoring NIG | 0.608 | 0.631 |
| mean `TV_G - TV_NIG` | 0.000279 | 0.000047 |

The independent-anchor shift in the aggregate log-score gain is about
`8.5e-5` nat/pair around a mean of `1.38e-3`. Eight of ten individual
held-out boxes favor NIG for each seed, although the identities of the two
Gaussian-favoring boxes change. This indicates that the aggregate preference
is robust while per-box differences contain appreciable sampling and cosmic
variance.

The NIG advantage is strongly separation dependent and is consistent across
the two anchor seeds:

| separation [Mpc/h] | seed 260716 | seed 260816 |
|---|---:|---:|
| 15--30 | 0.01904 | 0.01927 |
| 30--60 | 0.00550 | 0.00564 |
| 60--100 | 0.00195 | 0.00165 |
| 100--150 | 0.00095 | 0.00080 |

All 600 pooled mass-pair/separation tensor cells are populated, all pooled
second- and fourth-order even moments are positive, and every pooled `m10` is
negative (`-674` to `-8` km/s). This independently checks the ordered-pair
sign convention: coherent halo infall has `m10 < 0`. No scored velocity lies
outside the histogram range.

The tensor-to-LOS prediction has a held-out mean bias of about
`0.035--0.037` LOS standard deviations. Its mean absolute variance difference
is `9.6--10.1%`; this combines finite `mu`-bin centering, anchor noise, and
real box-to-box variation. The log-score result is consequently more robust
than the very small total-variation improvement.

## Interpretation and limitations

The DEGRACE result supports the use of NIG rather than a Gaussian closure for
halo-centre two-halo velocities, especially between 15 and 60 Mpc/h. It also
shows that essentially all well-sampled measured four-moment combinations
lie inside the analytic NIG feasibility domain. It does **not** independently
compare NIG with skew-t; that ranking still comes from the companion `liulu`
streaming analysis.

No cell below 15 Mpc/h passes the conservative held-out pair thresholds with
64 anchors per mass bin. High-mass channels involving `M3` are also too sparse
for strong aggregate statements. The catalogues contain halo centres, so this
run does not validate satellite one-halo Fingers-of-God. These require either
a much denser/full `PairVel` measurement or HOD-populated galaxy catalogues.

The saved `D` field is a sampled pair count, not a physical pair density. The
stacked moments are suitable as diagnostics or conditional-moment estimates;
they must not replace the HMF/HOD/`1 + xi_hh` pair kernel in annyun.

## Reproduction and products

```bash
micromamba run -n cosemu python3 \
    scripts/validate_degrace_velocity_nig.py
```

Primary run:

- [`summary.json`](../validation/degrace_velocity_nig/LCDM_z0.25_m0_b1-10/summary.json)
- [`summary.png`](../validation/degrace_velocity_nig/LCDM_z0.25_m0_b1-10/summary.png)
- [`stacked_halo_moments.npz`](../validation/degrace_velocity_nig/LCDM_z0.25_m0_b1-10/stacked_halo_moments.npz)

Independent-anchor convergence run:

- [`summary.json`](../validation/degrace_velocity_nig/LCDM_z0.25_m0_b1-10_seed260816/summary.json)
- [`stacked_halo_moments.npz`](../validation/degrace_velocity_nig/LCDM_z0.25_m0_b1-10_seed260816/stacked_halo_moments.npz)

The detailed cell CSV and per-box caches are generated locally and ignored by
Git. Re-running with the same sampling configuration reuses those caches.

