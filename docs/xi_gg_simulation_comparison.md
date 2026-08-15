# xi_gg Simulation Comparison

This note documents the COSMA consistency workflow used to compare annyun's
real-space galaxy 2PCF prediction against HOD-populated mock galaxy catalogues.
The executable example is in
[`examples/xi_gg_haloemu_vs_simulation.ipynb`](../examples/xi_gg_haloemu_vs_simulation.ipynb).

## Workflow

1. Load periodic halo catalogues with `halocat`.
2. Restrict theory and mocks to the same halo mass range, normally
   `12.55 <= log10(Mtot / (Msun/h)) < 14.0`.
3. Populate each halo catalogue with `populate_hod` using the selected HOD and
   satellite profile.
4. Measure the mock real-space `xi_gg(r)` with `pycorr` in the periodic box.
5. Evaluate binned haloemu `xi_hh(r | logM_i, logM_j)` on the same output
   radial grid and pass it through the annyun HOD convolution.
6. Compare `r^2 xi_gg(r)` and the fractional residual
   `(xi_mock - xi_theory) / xi_theory`.

The comparison intentionally uses one radial binning for both mock measurement
and theory output. No radial interpolation is applied. For a 25-edge grid use:

```python
import numpy as np

r_edges_requested = np.geomspace(1.0, 100.0, 25)
```

The haloemu `xi_hh` ingredient is not trusted below the configured
`emulator_r_min` in this workflow. The script trims bins whose centers are
below that value and then measures the mock on the trimmed edges. With
`emulator_r_min = 2.5`, the requested 1--100 Mpc/h grid still defines the
binning, but the comparison starts at the first bin center above 2.5 Mpc/h.

## Reference Command

Run a direct 25-edge comparison on COSMA with:

```bash
micromamba run -n cosemu python3 scripts/run_xiab_ensemble_consistency.py \
    --gravity LCDM \
    --redshift 0.25 \
    --imodel 0 \
    --ibox-start 1 \
    --ibox-end 20 \
    --dlogm 0.05 \
    --logm-min 12.55 \
    --logm-max 14.0 \
    --xi-hh-source emulator \
    --emulator-route auto \
    --two-halo-profile point \
    --r-min 1.0 \
    --r-max 100.0 \
    --r-nedges 25 \
    --emulator-r-min 2.5 \
    --out results/notebook_xigg_haloemu_imodel0_ibox1_20_dlogM0p05_r25
```

For long ensemble runs, submit the Slurm wrapper rather than running in a login
session:

```bash
sbatch scripts/submit_haloemu_consistency_dense.slurm
```

The current Slurm wrapper uses a denser radial grid (`--r-nedges 61`) and writes
to `results/haloemu_ensemble_imodel0_ibox1_20_point_r61/`.

## Output Products

Each `dlogM_*` output directory contains:

- `result.npz`: arrays for `r`, `r_edges`, `mass_edges`, per-realisation
  `mock_xi_gg`, per-realisation `theory_xi_gg`, ensemble means, mock SEM,
  galaxy counts, and satellite fractions.
- `comparison_table.csv`: plain-text table with `r`, theory mean, mock mean,
  mock SEM, fractional residual, and absolute fractional residual.
- `comparison.png`: linear-axis `r^2 xi_gg(r)` comparison with logarithmic
  radial axis over 1--100 Mpc/h.
- `emulator_validity.json`: haloemu validity metadata, when the emulator route
  is used.

## Physics Notes

The mock side draws central and satellite galaxies from the HOD on each actual
halo, places centrals at halo centers, and samples satellites from the selected
profile. The theory side uses the same HOD parameters and profile, but sums
over mass bins. In the current consistency path, the two-halo central-satellite
and satellite-satellite terms use the point-profile approximation in real
space:

```text
xi_2h_cs(r) = sum_ij n_c,i n_s,j xi_hh,ij(r) / (n_c n_s)
xi_2h_ss(r) = sum_ij n_s,i n_s,j xi_hh,ij(r) / n_s^2
```

This avoids Fourier-window ringing from convolving a finite-range
simulation/emulator `xi_hh` grid. One-halo terms still use the NFW profile and
its self-convolution.
