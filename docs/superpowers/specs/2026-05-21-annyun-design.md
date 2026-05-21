# annyun — design spec

**Status:** approved 2026-05-21
**Scope:** v1 implementation of a Python halo-model + HOD package producing real-space galaxy clustering signals (n_g, ξ_gg(r), P_gg(k)) from user-supplied numpy ingredients.

## 1. Goals and non-goals

### Goals (v1)
- Combine a user-supplied halo-model ingredient set with a Halo Occupation Distribution (HOD) to compute:
  - galaxy number density `n_g = n_c + n_s`
  - real-space galaxy 2-point correlation function `ξ_gg(r)`
  - real-space galaxy power spectrum `P_gg(k)`
  - per-component decomposition of both (1h_cs, 1h_ss, 2h_cc, 2h_cs, 2h_ss)
- Pluggable HOD via abstract base class. Ship `ZhengHOD` in v1.
- Pluggable halo profile via abstract base class. Ship `NFWProfile` in v1.
- Built-in concentration–mass relations (`ludlow`, `diemer_joyce`) and halo radius from `astropy.cosmology` + halo overdensity definition.
- Ship pytest unit + integration tests and one end-to-end example notebook.

### Non-goals (v1, deferred)
- Pairwise velocity statistics (mean, dispersion). Real-space ξ_gg / P_gg only.
- Redshift-space distortions.
- Higher-order statistics (3PCF, bispectrum).
- Multi-redshift API. A `HaloModel` instance is bound to one redshift; instantiate again for another z.
- Theory-derived ingredients (no HMF from excursion-set, no `ξ_hh` from perturbation theory). All ingredients are user-provided arrays.

## 2. Conventions

- Lengths in Mpc/h
- Wavenumbers in h/Mpc
- Masses in M_⊙/h
- `log ≡ log₁₀` everywhere
- Mass integrals written as `∫ dlogM · (dn/dlogM) · …`
- Background cosmology via `astropy.cosmology.FlatLambdaCDM` (or any subclass exposing `h`, `Om0`, `critical_density`)
- Python environment: run all `python` / `pip` through `micromamba run -n cosemu …`

## 3. Math reference

See `planning/halo_model_math_sketch.md` for the formulas. Summary of components used:

- `ξ_gg(r) = f_c²·ξ_2h_cc + 2 f_c f_s·(ξ_1h_cs + ξ_2h_cs) + f_s²·(ξ_1h_ss + ξ_2h_ss)` (no `1h_cc` — at most one central per halo)
- 1h terms computed in r-space; 2h_cs / 2h_ss computed in k-space; 2h_cc computed in r-space. Each is FT'd to the other domain via mcfit so the result exposes both `ξ` and `P` for every component.
- Factorial-moment defaults (Poisson satellites, ≤1 central): `⟨N_c N_s⟩ = ⟨N_s⟩`, `⟨N_s(N_s−1)⟩ = ⟨N_s⟩²`.

## 4. Package layout

```
annyun/
├── pyproject.toml
├── README.md
├── src/annyun/
│   ├── __init__.py
│   ├── cosmology.py      # thin wrapper on astropy.FlatLambdaCDM: ρ_mean(z), R_h(M, def)
│   ├── grids.py          # LogMassGrid, RGrid, KGrid dataclasses + validation
│   ├── ft.py             # mcfit helpers: xi2pk / pk2xi over a mass-cube axis
│   ├── concentration.py  # ludlow, diemer_joyce c-M relations
│   ├── profiles.py       # Profile ABC; NFWProfile (analytic u_r and u_k)
│   ├── hod.py            # HOD ABC; ZhengHOD
│   ├── halo_model.py     # HaloModel orchestrator
│   ├── kernels.py        # stateless pure-function kernels
│   └── result.py         # ClusteringResult frozen dataclass
├── tests/
│   ├── test_cosmology.py
│   ├── test_profiles.py
│   ├── test_concentration.py
│   ├── test_hod.py
│   ├── test_kernels.py
│   └── test_halo_model.py
└── examples/
    └── demo.ipynb
```

`src/` layout so editable installs (`pip install -e .`) are clean.

## 5. Data contract — ingredients and grids

### Grids
- **One shared logM grid** for every M-dependent ingredient. Mass integrals become `np.trapz` / Simpson on this grid.
- **One r grid** (log-spaced, ascending) for configuration-space inputs and outputs.
- **One k grid** (log-spaced, ascending) for Fourier-space outputs. By default it's the mcfit-paired k from the supplied r-grid; the user may pass an independent k-grid (we interpolate).

### `HaloModel(...)` constructor inputs

| Name | Shape | Units | Notes |
|---|---|---|---|
| `cosmo` | astropy `FlatLambdaCDM` | — | provides h, Om0, critical_density, etc. |
| `z` | scalar | — | single redshift per instance |
| `logM` | (N_M,) | log₁₀(M_⊙/h) | shared mass grid, strictly increasing |
| `dn_dlogM` | (N_M,) | (Mpc/h)⁻³ | HMF on logM grid |
| `r` | (N_r,) | Mpc/h | log-spaced |
| `xi_hh` | (N_M, N_M, N_r) | dimensionless | symmetric in axes 0/1 (we symmetrize after a tolerance check) |
| `profile` | `Profile` instance | — | e.g. `NFWProfile(c_model='ludlow', halo_def='200m')` |
| `k` | (N_k,) | h/Mpc | optional; defaults to mcfit-paired k from `r` |

### Quantities derived **eagerly** at construction (cached on the instance)
- `P_hh(k|M1,M2)` ← `mcfit.xi2pk` applied along the r-axis of `xi_hh`, shape (N_M, N_M, N_k)
- `R_h(M)` ← from `cosmo` + halo definition, shape (N_M,)
- `c(M)` ← `profile.c_model(logM, z, cosmo)`, shape (N_M,)
- `u_s(r|M)` ← analytic NFW, shape (N_M, N_r)
- `ū_s(k|M)` ← analytic NFW closed form, shape (N_M, N_k)
- `λ_ss(r|M)` ← `mcfit.pk2xi` of `ū_s(k|M)²`, shape (N_M, N_r)

After construction, HOD-parameter scans reuse one `HaloModel` and only re-do the cheap mass-integrals per HOD.

## 6. Class API

```python
# --- HOD ---
class HOD(ABC):
    @abstractmethod
    def N_c(self, logM: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def N_s(self, logM: np.ndarray) -> np.ndarray: ...
    # factorial-moment defaults: Poisson satellites, ≤1 central
    def NcNs(self, logM):         return self.N_s(logM)
    def NsNs_minus_1(self, logM): return self.N_s(logM) ** 2

class ZhengHOD(HOD):
    def __init__(self, logMcut, logM1, alpha, sigma, kappa=1.0): ...

# --- Profile ---
class Profile(ABC):
    @abstractmethod
    def u_r(self, r, logM, c, R_h) -> np.ndarray: ...   # (N_M, N_r)
    @abstractmethod
    def u_k(self, k, logM, c, R_h) -> np.ndarray: ...   # (N_M, N_k)

class NFWProfile(Profile):
    def __init__(self, c_model='ludlow', halo_def='200m'): ...

# --- Orchestrator ---
class HaloModel:
    def __init__(self, *, cosmo, z, logM, dn_dlogM, r, xi_hh,
                 profile: Profile, k=None): ...

    # Read-only cached properties:
    #   .P_hh_k, .u_s_r, .u_s_k, .lambda_ss_r, .c_arr, .R_h_arr

    def number_densities(self, hod) -> tuple[float, float, float]:
        """Returns (n_c, n_s, n_g)."""

    def galaxy_clustering(self, hod) -> ClusteringResult:
        """Returns totals + per-component decomposition in both r and k."""

# --- Result ---
@dataclass(frozen=True)
class ClusteringResult:
    r: np.ndarray
    k: np.ndarray
    n_c: float; n_s: float; n_g: float
    f_c: float; f_s: float
    # configuration space
    xi_gg: np.ndarray
    xi_1h_cs: np.ndarray; xi_1h_ss: np.ndarray
    xi_2h_cc: np.ndarray; xi_2h_cs: np.ndarray; xi_2h_ss: np.ndarray
    # Fourier space (same decomposition)
    P_gg: np.ndarray
    P_1h_cs: np.ndarray; P_1h_ss: np.ndarray
    P_2h_cc: np.ndarray; P_2h_cs: np.ndarray; P_2h_ss: np.ndarray
```

Design points:
- HOD is **passed at call time, not at construction** so a parameter sweep reuses one HaloModel.
- ClusteringResult holds **both r- and k-space arrays**; FTs of the "natural" domain of each component are done once during the call.

## 7. Data flow through one `galaxy_clustering(hod)` call

```
Cached on HaloModel                              HOD-dependent (per call)
─────────────────────                            ────────────────────────
dn_dlogM         (N_M,)                          N_c        = hod.N_c(logM)        (N_M,)
xi_hh            (N_M, N_M, N_r)                 N_s        = hod.N_s(logM)        (N_M,)
P_hh             (N_M, N_M, N_k)                 NcNs       = hod.NcNs(logM)       (N_M,)
u_s_r, u_s_k     (N_M, N_r), (N_M, N_k)          NsNs_m1    = hod.NsNs_minus_1     (N_M,)
lambda_ss_r      (N_M, N_r)
```

**Step 1 — number densities** (single mass integrals):
```
n_c = ∫ dn_dlogM · N_c    dlogM
n_s = ∫ dn_dlogM · N_s    dlogM
n_g = n_c + n_s ;  f_c = n_c/n_g ;  f_s = n_s/n_g
```

**Step 2 — kernels**:

| Kernel | Computed in | Then FT to |
|---|---|---|
| `xi_1h_cs(r)` | r-space: 1/(n_c·n_s) · Σ dn_dlogM · NcNs · u_s_r | → P_1h_cs |
| `xi_1h_ss(r)` | r-space: 1/n_s² · Σ dn_dlogM · NsNs_m1 · λ_ss_r | → P_1h_ss |
| `xi_2h_cc(r)` | r-space: double-sum on xi_hh weighted by N_c⊗N_c | → P_2h_cc |
| `P_2h_cs(k)`  | k-space: double-sum on P_hh weighted by N_c⊗(N_s·ū_s) | → ξ_2h_cs |
| `P_2h_ss(k)`  | k-space: double-sum on P_hh weighted by (N_s·ū_s)⊗(N_s·ū_s) | → ξ_2h_ss |

Double sums implemented as `np.einsum('i,j,ijk->k', w1, w2, P_hh)`; cost O(N_M²·N_k).
`(N_s · ū_s_k)` reused for both P_2h_cs and P_2h_ss.

**Step 3 — totals**:
```
xi_gg(r) = f_c²·xi_2h_cc + 2·f_c·f_s·(xi_1h_cs + xi_2h_cs) + f_s²·(xi_1h_ss + xi_2h_ss)
P_gg(k)  = analogous, in Fourier space
```

**Step 4 — wrap in `ClusteringResult` and return.**

## 8. Validation and edge cases

### Input validation (in `HaloModel.__init__`)
Fail fast with clear messages:
- All array shapes match `(N_M,)` / `(N_M, N_M, N_r)` etc.
- `logM` strictly increasing; `r` strictly positive; `r` and `k` log-spaced (warn — mcfit expects this).
- `xi_hh` symmetric in axes 0/1 to a relative tolerance of ~1e-3; we symmetrize and continue otherwise raise.
- `dn_dlogM >= 0`; warn on negatives or NaNs.
- `profile.halo_def` is one of `{'200m', '200c', 'vir'}`.

### Numerical edge cases

| Case | Behavior |
|---|---|
| `n_c == 0` or `n_s == 0` | zero the relevant cross/auto terms; `f_c`/`f_s` set to 0 without dividing by zero |
| `M − κ·M_cut < 0` in Zheng `N_s` | clip to 0 (standard convention) |
| NFW divergence at r→0 | not sampled — minimum r is the user grid; no extrapolation below |
| FT ringing at grid edges | mcfit's low-ringing scheme handles the bulk; we document grid-edge values as user-beware |

### Out-of-scope checks (documented, not enforced)
- Consistency of mass definition between `xi_hh`, `dn_dlogM`, and `NFWProfile(halo_def=…)` — user responsibility.
- Consistency of cosmology between supplied ingredients and the supplied `cosmo` — user responsibility.

## 9. Testing strategy

### Unit (per module)
- `cosmology.py`: `ρ_mean(z=0)` matches known value; `R_200m` of a 10¹³ M_⊙/h halo matches a hand-computed reference.
- `profiles.py`: `u_r` finite and monotone-decreasing; `ū_k(k→0) → 1`; analytic `ū_k(k)` agrees with numerical FT of `u_r(r)` to ~1%.
- `concentration.py`: Ludlow at z=0 against tabulated reference values.
- `hod.py`: Zheng `N_c` is monotone-increasing erf; `N_s ≥ 0`; factorial-moment defaults wired right.
- `kernels.py`: hand-crafted minimal inputs (e.g. 2 mass bins, 3 r bins) give the analytically expected answer.

### Integration (`test_halo_model.py`)
- Sum-of-components check: `xi_gg ≈ f_c²·xi_2h_cc + 2 f_c f_s·(xi_1h_cs + xi_2h_cs) + f_s²·(xi_1h_ss + xi_2h_ss)` to machine precision.
- Large-r linear-bias limit: with a `xi_hh` consistent with a linear-bias model, `xi_gg(r >> R_h) ≈ b_g²·ξ_mm(r)` to ~5%.
- All-central HOD (`σ→0`, `α=0`, no satellites): `xi_gg → xi_2h_cc` → at one-mass-bin limit → `xi_hh` at that bin.
- FT round-trip: `pk2xi(xi2pk(xi_gg)) ≈ xi_gg` within mcfit accuracy.

### Example notebook (`examples/demo.ipynb`)
- Loads ingredients from one DEGRACE-pilot realisation (via the `halocat` skills) at one redshift.
- Picks a sensible Zheng HOD.
- Plots `ξ_gg(r)` with per-component breakdown; plots `P_gg(k)`; reports `n_g`.

## 10. Dependencies

- numpy
- scipy
- astropy (cosmology)
- mcfit (FT)
- pytest (test)
- matplotlib + jupyter (notebook only)

All under the `cosemu` micromamba environment.

## 11. References

- `planning/draft-annyun.md` — scoping notes
- `planning/halo_model_math_sketch.md` — math
- `legacy/hmd/`, `legacy/mimicus/` — prior implementations for reference only (NOT to be copied)
