# The full `annyun` halo model

This directory is a self-contained MNRAS draft describing the analytical
physics implemented in `annyun`, from real-space galaxy clustering to
pairwise-velocity moments and redshift-space streaming.

Build the manuscript from this directory with:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error annyun_halo_model.tex
```

The draft covers the HMF integration convention, HOD means and factorial
moments, halo boundaries and satellite profiles, one- and two-halo galaxy
correlations and power spectra, ordered central/satellite pair kernels,
Gaussian residual-velocity transforms through fourth order, raw-moment mixture
rules, finite-satellite-profile geometry, line-of-sight projection, the NIG
velocity-PDF closure, and the pair-density streaming equation. It also records
real-space, velocity-moment, and velocity-PDF validation against DEGRACE
catalogues. The five validation figures are stored in `figures/`.

Before circulation or submission, replace the red acknowledgement and data
availability placeholders in `annyun_halo_model.tex`, confirm the author
list, and update the received/accepted dates.
