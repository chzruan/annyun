---
name: building-binned-halo-inputs
description: Build annyun's typed BinnedHaloInputs for halo-model calculations from the haloemu emulators via annyun.haloemu_bundle — mass bins, the eight pairwise-velocity moments, xi_hh, and the cumulative mass function for one cosmology. Covers the mass_edges trap, the VALID/TRIMMED/EXCLUDED/MISSING status contract, and provenance. Use when wiring emulator predictions into an annyun halo-model run; for the emulator API itself see the predicting-degrace-halo-properties skill.
---

# Binned halo inputs from haloemu

`annyun.haloemu_bundle` is a **reference adapter**: it turns registry
predictions into the typed `annyun.binned.BinnedHaloInputs` contract that
the halo model consumes. It is read-only — nothing here touches haloemu
artifacts. In the production pipeline the boundary adapters belong to
Freyja; annyun owns and validates the contract.

The theory, ownership boundaries and exactness contract are in
`docs/binned_haloemu_interface.md`. This skill is the operational half:
how to call it and what bites.

```bash
micromamba run -n cosemu python3 ...      # annyun and haloemu are both
                                          # editable installs in this env
```

## Quick start

```python
from annyun.haloemu_bundle import build_binned_inputs_from_haloemu

inp = build_binned_inputs_from_haloemu(
    gravity="LCDM", redshift=0.25,          # LCDM: 4 params; fRn1: 5
    theta=[0.31, 0.677, 0.967, 0.827914],   # Omega_m, h, n_s, S_8[, logf_R0]
)                                           # -> BinnedHaloInputs
```

That is the whole call. It reads the **live** registry
(`haloemu.get_registry()` unless you pass `registry=`), so re-registered
emulators take effect with no export or version bump on the annyun side.

What you get, verified at the fiducial:

| Field | Shape / type |
| --- | --- |
| `inp.binning` | 13 mass bins, edges 12.5 … 14.2 (haloemu `FINE_EDGES`) |
| `inp.n_bin` | `(13,)` abundances, (Mpc/h)^-3 |
| `inp.tables.m10 … c22` | `(13, 13, 57)` — 8 moments, mass-pair × r |
| `inp.tables.xi_hh` | `(13, 13, 57)` |
| `inp.tables.r` | `(57,)`, 0.372 … 147.5 Mpc/h |
| `inp.tables.status` | `(13, 13, 57)` `CellStatus` |
| `inp.cumulative_n` | `HaloemuCumulativeMassFunction` — `n(>log10M)` |
| `inp.provenance` | dict: θ, keys, `c12_route`, design-box check, validity |

Units are inherited from haloemu and re-declared on the typed inputs:
`log10(Mtot/(Msun/h))` (MG-GLAM `Mtot`, **not** a spherical-overdensity
mass), Mpc/h, km/s, pair sign `dv = v2 - v1` with infall `m10 < 0`.

## Custom `mass_edges`

```python
build_binned_inputs_from_haloemu(..., mass_edges=[12.5, 12.7, 13.0, 14.2])
```

Every edge must lie on haloemu's `FINE_EDGES`, so each requested bin is a
union of whole fine bins — off-grid edges raise in `vel_binned`, upstream
of the adapter. Aggregation is exact, never interpolated.

**The subtlety, if you call `vel_binned` yourself:** it returns `n_bin` on
**`FINE_EDGES` always** (13 entries), whatever binning you asked for — it
is the internal aggregation weight, not a description of your bins. The
adapter re-bins it onto the requested edges (`_rebin_fine_n_bin`); this
telescopes to `n(>edge_lo) - n(>edge_hi)` from the same abundances the
weights were built from, so it agrees with `cumulative_n` to machine
precision. Passing it through unchanged is a bug — it was one here until
2026-08-14, and made every non-default `mass_edges` raise `n_bin must
have one entry per mass bin`.

Never work around that check by relaxing `n_bin_consistency_rtol`: it
exists to catch tables and abundances coming from different artifacts,
which is a far worse bug than the one it would hide.

## Status flags — never zero a cell yourself

`inp.tables.status` labels every cell, and emulator NaNs are classified,
never silently zeroed:

- `TRIMMED` — whole radial slab outside the ξ_mm support or below
  `trust_r_min` (default **3.0** Mpc/h). At the fiducial default call
  this is **4056 of 9633 cells (~42 %)**, so expect a large trimmed
  block; it is not a failure.
- `EXCLUDED` — NaN inside a supported slab below the halo-exclusion wedge
  `1.5 (R200c(M1_hi) + R200c(M2_hi))`, set to `xi_hh := -1` when
  `wedge_policy="exclude"`.
- `MISSING` — any other NaN; the model's `unsupported_cells` policy
  decides.
- `VALID` — everything else.

Lower `trust_r_min` only if you mean it: below ~3 Mpc/h the wide-r bins
are bin-average-unresolvable at the 5-box measurement floor.

## Degraded inputs are loud by default

- A non-native `c12` route **raises**; `on_degraded_c12="warn"` downgrades
  to `RuntimeWarning` plus a coverage flag. Check
  `inp.provenance["c12_route"]` (`"native"` is what you want).
- An incomplete higher-moment set (`c30 c12 c40 c22 c04`) drops the whole
  higher group with a warning and a coverage flag, falling back to a
  second-order-only contract — so a run can silently become 2nd-order.
  Check `inp.tables.has_higher_order`.
- `theta_in_design_box` is `None` when unverifiable, and the registry does
  **not** bounds-check θ — it extrapolates silently. Read this field
  rather than assuming coverage.

## Which suite this is

The adapter targets the **DEGRACE** emulators: `gravity ∈ {LCDM, fRn1}`
at `z = 0.25`. AbacusSummit products live under separate registry keys
(`abcs_*` properties, suite tag in the gravity slot) and are **not**
wired through this adapter. If you need those, go to the registry
directly.

## Stale expectations about the radial grid

Two places still describe the **retired** wide-r grid, because haloemu
re-measured it on 2026-07-24:

- the `haloemu_bundle` module docstring says "37 arithmetic bin
  midpoints" — it is **57** log bins. Trust `inp.tables.r`.
- `tests/test_haloemu_bundle.py::test_bundle_structure_coverage_and_provenance`
  asserts `coverage.r_min == approx(3.0)` and fails at **3.317548**.
  That is not a defect: `r_min` is the first *surviving bin midpoint*
  at or above `trust_r_min`, and the 57-bin grid runs
  … 2.9568, **3.3175**, 3.7224 … with nothing at 3.0. The assertion
  assumed r_min would equal the threshold itself.

Expect that one red test until the expectation is updated; it is
unrelated to the mass-binning path.

## Related

- `docs/binned_haloemu_interface.md` — contract, ownership, exactness,
  validation status.
- `predicting-degrace-halo-properties` skill — the haloemu registry itself: θ
  conventions, per-property signatures, accuracy and caveats.
- `tests/test_haloemu_bundle.py`, `tests/test_binned_halo_model.py` —
  the executable version of this contract.
