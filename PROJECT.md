# annyun: halo-model galaxy clustering and velocities

## Research question

Can a modular halo model predict real- and redshift-space galaxy clustering
from user-supplied, mass-resolved halo statistics while preserving the exact
HMF measure, HOD factorial moments, satellite profiles, halo exclusion, ordered
pair normalization, and non-Gaussian pairwise velocity structure? In
particular, do the predicted galaxy velocity moments through fourth order and
their NIG streaming closure agree with independently populated DEGRACE galaxy
catalogues?

## Target output

A tested and documented `annyun` v0.2 code release, reproducible DEGRACE
validation products, and an MNRAS paper on analytical galaxy pairwise velocity
moments and their use in the streaming model.

## Current state

`annyun` computes real-space galaxy clustering, ordered one-/two-halo velocity
moments through fourth order, finite-profile geometry, LOS projections, and a
channel-aware Gaussian/NIG streaming-model 2PCF. The moment implementation
shares the real-space HMF/HOD/profile/exclusion kernels and has analytic,
Monte Carlo, pair-density-closure, and ten-box DEGRACE HOD-galaxy validation;
the all-galaxy two-halo moment cells close within the reported combined
$2\sigma$ uncertainties. Direct DEGRACE halo-velocity tests favour NIG over a
Gaussian closure on 15--60 Mpc/h, while the NIG-over-skew-$t$ choice follows
the companion `liulu` analysis. A compiled full-physics MNRAS draft now
documents the shared HMF/HOD/profile kernels, real-space clustering,
velocity moments, NIG closure, streaming equation, and DEGRACE validation.
The feature set is now consolidated into reviewable commits on `main`, but
is still unreleased and untagged.

## Current milestone

Complete an end-to-end DEGRACE redshift-space closure test---HOD-populated
galaxy mocks versus the native NIG streaming prediction for $\xi(s,\mu)$ and
binned multipoles---then freeze and circulate the v0.2 release candidate.

## Next actions

- [ ] Measure DEGRACE HOD-mock redshift-space $\xi(s,\mu)$ and multipoles for
  `LCDM`, $z=0.25$, `imodel=0`, boxes 1--10, and compare them with the native
  ordered-channel NIG streaming prediction on identical bins.
- [ ] Test convergence with LOS quadrature, source-radius coverage, channel
  decomposition, mass resolution, and host-centre versus finite-profile
  geometry; record the small-scale validity range.
- [x] Consolidate the dirty worktree into reviewable release commits.
- [x] Act on the independent review: validation-gate fixes, the offset-kernel
  and `lambda_ss` quadrature corrections, NIG conditioning, the shared residual
  algebra, the `annyun.velocity` split, and the coverage/diagnostic API.
- [x] Work through the independent review: all 28 findings are closed, the last
  two by explicit decision (validate the cosmology rather than generalise E(z);
  report an undefined density as NaN). `docs/independent_review.md` is the full
  findings record, `docs/review_followups.md` how the decisions went.
- [ ] Run the complete fast and slow test suites, benchmarks, formatting/type
  checks, examples, and manuscript build. On 2026-12-04 `pytest` passes all
  263 tests. The two earlier failures were in `test_haloemu_bundle.py`,
  removed that day with the Haloemu adapter (annyun must not depend on
  Haloemu); the same day the DEGRACE comparisons, with their 10 tests that
  need halocat (3 of them slow), moved to halobias. At the review the manuscript built and
  the examples and benchmarks ran; none of them used the adapter. Formatting
  and type checks cannot be run until a tool is configured; none is.
- [ ] Circulate the MNRAS draft, confirm authorship and acknowledgements, add
  public code/data links, and connect the observable-level validation to the
  paper.

## Open questions

- Does ordered-channel NIG closure remain adequate through the one-/two-halo
  transition, or is the more resolved `halo_channels` partition required?
- At what separation do finite satellite offsets, mass-bin averaging, and
  environmental velocity dependence become significant for the multipoles?
- How should NIG-infeasible or multimodal moment sets be represented without
  clipping: explicit Gaussian fallback, a mixture model, or learned PDFs?
- Which DEGRACE products can be made public, and who should join the paper and
  code review?

## Blockers

There is no known blocking defect in the core moment calculation. Release is
currently gated by the end-to-end redshift-space comparison, consolidation of
the extensive uncommitted changes, and decisions on authorship, public URLs,
and DEGRACE data availability.

## Key links

- Draft: [`paper/annyun_halo_model/annyun_halo_model.tex`](paper/annyun_halo_model/annyun_halo_model.tex)
- DEGRACE comparisons, their data and write-ups (moved from annyun on
  2026-12-04): halobias `analysis/annyun_degrace_validation_20261204_v1/`
- Notes: [`docs/galaxy_velocity_moments.md`](docs/galaxy_velocity_moments.md), [`docs/galaxy_streaming_model.md`](docs/galaxy_streaming_model.md)
- Collaboration channel: TBD

## Decision log

- 2026-12-28: The halo models take the radial (Jeans) shape of the satellites'
  dispersion (`annyun.radial_shape`). One-halo second and fourth moments are
  exact for the scheme of `populate_hod` without a scatter in the halo
  dispersion. For pairs in two haloes each satellite keeps the variance
  averaged over its halo, as in Paper II, but the factor `<S^4>` on its own
  fourth moment is included (Paper II left it out, and there the model's
  response to the shape in the fourth moments was low between 1 and 20 Mpc/h);
  mock galaxies of haloes placed at random exclude the model without it at 13
  to 32 standard deviations. Not modelled, in any geometry: among clustered
  haloes the pairs near the exclusion scale select satellites on the near side
  of their halo, where the variance is not the halo's mean (reviewers' toy
  estimate for the central-satellite `c20`: 7 to 16 per cent inside the
  exclusion scale, 1 to 2 per cent just outside it, below 0.1 per cent beyond
  about twice the halo radius; not measured on a catalogue). Left as it was:
  the factor
  `fourth_moment_ratio` of a scatter in the halo dispersion is not applied by
  the models, so that results without a shape do not change.
- 2026-07-18: Renamed the expanded manuscript directory and source basename
  from `galaxy_velocity_moments` to `annyun_halo_model`, reflecting that the
  paper now covers the complete clustering, velocity-PDF, and streaming
  framework rather than velocity moments alone.
- 2026-07-18: Expanded the MNRAS note from a velocity-moment derivation into a
  full description of `annyun` physics, including HMF/HOD/profile conventions,
  real-space 2PCF and power-spectrum equations, ordered pair kernels, moments
  through fourth order, NIG closure, streaming, and DEGRACE validation. This
  keeps the paper aligned with the module's shared-kernel design rather than
  presenting the velocity calculation as a separate model.
- 2026-07-18: Agreed to record every material implementation, validation, or
  milestone update in both this page and `alu/projs/annyun.md`, and to refresh
  the annyun summary row in `alu/cz.md` when its status, milestone, next action,
  blocker, or update date changes.
- 2026-07-18: Set end-to-end redshift-space closure as the next milestone
  because pair-density and velocity-moment closure are established, but the
  final streaming observable has not yet been validated against HOD galaxies.
- 2026-07-16: Adopted NIG as the recommended four-moment PDF closure because
  the companion `liulu` analysis found it superior to skew-$t$ and the DEGRACE
  tests show an improvement over Gaussian on the most informative scales.
- 2026-07-16: Required pair-density-weighted raw moments and recentering only
  after mass/channel/halo-term combination, preserving between-component
  variance and avoiding central-moment mixing errors.
- 2026-07-16: Kept ordered `cc`, `cs`, `sc`, and `ss` channels with actual-pair
  $1+\xi_{\rm hh}$ weighting; this makes pair counting explicit and prevents a
  hidden factor of two in central--satellite terms.
- 2026-07-16: Retained `host_center` as the inference default and made finite
  satellite-profile geometry opt-in because the latter is substantially more
  expensive and requires broader non-extrapolated radial inputs.
