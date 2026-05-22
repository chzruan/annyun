# annyun

Halo model + HOD for real-space galaxy clustering. User supplies ingredients (HMF, halo–halo 2PCF, cosmology); annyun returns `n_g`, `ξ_gg(r)`, `P_gg(k)` with per-component decomposition.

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
r = np.logspace(-1, 1.8, 256)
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

See `examples/demo.ipynb` for a self-contained end-to-end example using toy ingredients (no external data needed).

## Concepts

- One `HaloModel` instance is bound to **one redshift, one cosmology, one logM grid**.
- HOD is **plugged in at call time** so a HOD parameter scan reuses one `HaloModel`.
- All FTs use [mcfit](https://github.com/eelregit/mcfit); both r- and k-space arrays come back in the result.
- Real-space only in v1. Redshift-space and velocity statistics are out of scope.

## Conventions

- Lengths: comoving Mpc/h. Wavenumbers: h/Mpc. Masses: M_⊙/h. `log = log₁₀`.

## Status

v0.1 — initial implementation.

## Reference

See `docs/superpowers/specs/2026-05-21-annyun-design.md` for the design.
