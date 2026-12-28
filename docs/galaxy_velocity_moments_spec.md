# Galaxy pairwise velocity moments from halo moments — implementation contract

Source: freyja paper (Ruan et al. 2026, arXiv:2603.10179) secs. 2.2, 3, and 4.3, plus the
accompanying derivation notes. Units: velocities km/s, masses Msun/h, comoving Mpc/h.
m10 has units km/s; c20, c02, c11 (km/s)^2; c30, c12 (km/s)^3; c40, c22, c04 (km/s)^4.

## 1. Model
Galaxy velocity = host halo bulk velocity + independent isotropic Gaussian kick per
Cartesian axis:
    v_g = v_h + eps,   eps^{x/y/z} ~ Normal(0, sigma_g_sq(M_h)),
with g in {c, s}. `sigma_c_sq(M)` and `sigma_s_sq(M)` are one-dimensional variances
provided by the user. annyun does not assume or hardcode a virial-dispersion relation.
A caller may construct the inputs with `GaussianVelocityBias`, for example
    sigma_c_sq = (alpha_c * sigma_vir)**2
    sigma_s_sq = (alpha_s * sigma_vir)**2,
where the user supplies the one-dimensional standard deviation `sigma_vir(M)`.
Its definition remains external. Setting `sigma_c_sq = 0` makes centrals follow halo
bulk velocities exactly.

For a two-halo pair (galaxy of type a in halo M1, type b in halo M2), the pairwise
velocity is v = v_h,pair + eps with eps ~ Normal(0, Sigma2_ab * I_3), where

    Sigma2_ab(M1, M2) = sigma_a_sq(M1) + sigma_b_sq(M2)

    Sigma2_cc = sigma_c_sq(M1) + sigma_c_sq(M2)
    Sigma2_cs = sigma_c_sq(M1) + sigma_s_sq(M2)
    Sigma2_sc = sigma_s_sq(M1) + sigma_c_sq(M2)
    Sigma2_ss = sigma_s_sq(M1) + sigma_s_sq(M2)
Never symmetrise the conditional `cs`/`sc` variance: mass axis 1 belongs to object 1.

## 2. Moment notation
m_ij(r) = < v_r^i v_t^j >;  c_ij(r) = < (v_r - m10)^i v_t^j >  (m01 = 0 by symmetry).
Halo conditional moments m^h_ij(r | M1, M2) are inputs (emulated or measured); the
tables are symmetric under M1 <-> M2.

The three second-order halo fields are required. The complete higher-order set
`c30_h`, `c12_h`, `c40_h`, `c22_h`, and `c04_h` is optional; partial sets are
rejected. The public auto-sample calculation checks every supplied halo-moment table
for symmetry to `symmetry_tolerance` and reports the maximum relative mismatch when
the check fails. The diagnostic runs in mass-axis slices to avoid a second full table.

## 3. Conditional dressing (fixed M1, M2, pair type; S := Sigma2_ab)
    m10_g = m10_h
    c20_g = c20_h + S        c02_g = c02_h + S        c11_g = c11_h
    c30_g = c30_h            c12_g = c12_h
    c40_g = c40_h + 6*c20_h*S + 3*S^2
    c22_g = c22_h + (c20_h + c02_h)*S + S^2
    c04_g = c04_h + 6*c02_h*S + 3*S^2
Equivalent statement: all cumulants unchanged except kappa20, kappa02 -> +S. The
constants {6, 3, 1} are the Gaussian fourth-moment coefficients of the kick — keep them
literal with a comment; do not algebraically "simplify" them away.

A kick that is isotropic and of variance S but not Gaussian (a satellite whose variance
depends on its place in the halo, section 5) has E[k_x^4] = 3*(S^2 + e) and
E[k_x^2 k_y^2] = S^2 + e for the sum of two independent kicks, with e the sum of the two
galaxies' excesses sigma_s^4*(<S^4> - 1). Only fourth order sees it:
    c40_g += 3*e             c22_g += e               c04_g += 3*e
(`dress_with_isotropic_residual(..., fourth_excess=e)`). The excess is isotropic, so it
commutes with the rotation of the finite-profile geometries and is added there to the
dressed fields in the host-pair frame.

## 4. Two-halo pair weights and mass mixture
Pair weight per ordered type, on annyun's canonical `logM = log10(M)` grid:
    w_ab(M1, M2 | r) propto dn/dlog10M(M1) * <N_a>(M1)
                             * dn/dlog10M(M2) * <N_b>(M2)
                             * [1 + xi_hh(r | M1, M2)],
with the profile/exclusion treatment selected on the `HaloModel`. The integrations use
the same nested `np.trapezoid` implementation as the real-space 2PCF. The velocity PDF
is conditioned on actual pairs, hence `1 + xi_hh`, not `xi_hh`. Exact `xi_hh = -1`
gives zero pair density. Values below `-1` beyond numerical tolerance are invalid.
Roundoff-level negative pair factors within tolerance are set to zero only after the
check and emit `RuntimeWarning`; they are not corrected silently. Tolerated negative
variance values remain visible, while materially negative variances raise.

The default fast geometry is named `profile_geometry="host_center"`. Satellite
profiles follow the shared pair kernel's configured point/Fourier convention, but the
conditional halo moments are evaluated at `R = r` with `R_hat = r_hat`.

The optional reference mode is
`profile_geometry="convolved_second_order"`. Put `r_vec` on the z-axis and write

    y_vec = x_2 - x_1
    R_vec = r_vec - y_vec
    R = sqrt(r^2 + y^2 - 2 r y mu_y)
    gamma = (r - y mu_y) / R.

At `R = 0`, `R_hat` is undefined and the implementation explicitly sets `gamma = 0`.
That configuration is accepted only when the lower halo grid is excluded
(`1 + xi_hh = 0`); otherwise the strict interpolation bounds raise. For finite
offsets, the radial kernels are

    K_cs(y|M1,M2) = u_s(y|M2)
    K_sc(y|M1,M2) = u_s(y|M1)
    K_ss(y|M1,M2) = FT^{-1}[u_s(k|M1) u_s(k|M2)].

Cross-mass `ss` kernels use the same profile transform as the real-space 2PCF and are
cached symmetrically by mass pair. The `cc` channel, and a profile whose Fourier
representation is exactly unity, take the delta-offset shortcut.

For each mass pair and finite offset, with `S = Sigma2_ab`, the raw integrands are

    D:   1 + xi_hh(R)
    J10: (1 + xi_hh(R)) gamma m10_h(R)
    J20: (1 + xi_hh(R)) [c02_h + S
          + gamma^2 (c20_h - c02_h + m10_h^2)]
    J02: (1 + xi_hh(R)) [c02_h + S
          + 0.5 (1 - gamma^2) (c20_h - c02_h + m10_h^2)].

These are integrated with `2 pi y^2 K(y) dy dmu_y`; the offset azimuth has already
been integrated analytically. `c02` is one signed transverse component, hence the
required factor `0.5`.

The same quadrature supports fourth order through
`profile_geometry="convolved_fourth_order"`. Let `M_pq` denote the intrinsic raw
galaxy velocity moments around `R_hat`, after applying the Gaussian residual
transform and the existing central-to-raw conversion. With
`g = gamma` and `q = 1 - g^2`, the azimuth-averaged raw moments around `r_hat` are

    m30_tilde = g^3 M30 + 3 g q M12
    m12_tilde = (g / 2) [q M30 + (3 g^2 - 1) M12]

    m40_tilde = g^4 M40 + 6 g^2 q M22 + q^2 M04
    m22_tilde = (1 / 2) [g^2 q M40
                         + (1 + g^2 - 6 g^2 q) M22
                         + q (g^2 + 1/3) M04]
    m04_tilde = (3 / 8) [q^2 M40
                         + 2 q (3 g^2 + 1) M22
                         + (g^4 + 2 g^2/3 + 1) M04].

These formulas use full isotropy in the two-dimensional transverse plane,
which fixes `E[v_t1^2 v_t2^2] = M04 / 3`. Every displayed raw moment is
multiplied by the same actual-pair factor and integrated into its corresponding
`Jpq`; central moments are not rotated or averaged directly.

Both convolved modes require `two_halo_profile="fourier"`. They use
`transform_r` as both the bounded halo-input grid and radial offset grid, so
`transform_xi_hh` and halo velocity moments must be supplied there. No
extrapolation is performed. The grid must resolve the profile volume
normalization and extend far enough to contain every required
`R = |r_vec - y_vec|`; otherwise a diagnostic error requests a wider or finer
grid. The azimuth is analytic, `mu_y` uses configurable Gauss-Legendre
quadrature, and output radii are chunked. Its time scaling is
`O(N_field N_M^2 N_r N_y N_mu)` per finite-profile channel. Working memory is
`O(N_field N_r_chunk N_y N_mu)` for the streamed conditional fields, and the
lazy cross-profile cache is at most `O(N_M^2 N_y)`. It remains opt-in because
it is intended as a validated reference calculation rather than the default
inference path.

`convolved_second_order` preserves its second-order-only contract. If a provider
supplies higher moments, it raises `NotImplementedError` rather than silently
treating them as host-centre moments. `convolved_fourth_order` requires the complete
`c30`, `c12`, `c40`, `c22`, `c04` set and returns every raw and central moment through
order four.

For each contribution, accumulate pair density and raw-moment densities before
normalization:
    D   = integral(w)
    J10 = integral(w * m10)
    J20 = integral(w * (c20 + m10**2))
    J02 = integral(w * c02)
and only then form
    m10 = J10 / D
    c20 = J20 / D - m10**2
    c02 = J02 / D.
This is also how one-/two-halo terms and ordered channels are combined. `cs` and `sc`
are each added once in the public auto-correlation total, reproducing the existing
factor of two without inserting an extra factor.

When higher moments are supplied, the fixed-mass central-to-raw conversion is

    m30 = c30 + 3*m10*c20 + m10^3
    m12 = c12 + m10*c02
    m40 = c40 + 4*m10*c30 + 6*m10^2*c20 + m10^4
    m22 = c22 + 2*m10*c12 + m10^2*c02
    m04 = c04.

The corresponding `J30`, `J12`, `J40`, `J22`, and `J04` are integrated and summed.
Only after that sum are they recentered:

    c30 = m30 - 3*m10*m20 + 2*m10^3
    c12 = m12 - m10*m02
    c40 = m40 - 4*m10*m30 + 6*m10^2*m20 - 3*m10^4
    c22 = m22 - 2*m10*m12 + m10^2*m02
    c04 = m04.

The public `central_to_raw_moments` and `raw_to_central_moments` functions implement
these broadcasting conversions. A channel combiner refuses to mix a second-order
result with a higher-order result because doing so would silently discard densities.

With E[.] the w-average over (M1, M2), dm := m10_h - E[m10_h], and *_g the dressed
conditional moments of sec. 3 (Sigma2 varies with (M1, M2) and sits INSIDE E[.]):
    m10 = E[m10_h]
    c20 = E[c20_g] + E[dm^2]
    c02 = E[c02_g]
    c11 = E[c11_g]
    c30 = E[c30_g] + 3*E[dm * c20_g] + E[dm^3]
    c12 = E[c12_g] +   E[dm * c02_g]
    c40 = E[c40_g] + 4*E[dm * c30_g] + 6*E[dm^2 * c20_g] + E[dm^4]
    c22 = E[c22_g] + 2*E[dm * c12_g] +   E[dm^2 * c02_g]
    c04 = E[c04_g]
Notes: the between-bin variance E[dm^2] enters ONLY c20 (m01 = 0 for every mass pair).
Because Sigma2(M) and m10_h(M) are correlated across mass, the HOD velocity parameters
DO shift the mixture skewness through the E[dm * c20_g] term, even though each kick is
symmetric. This is expected physics, not a bug.

## 5. One-halo
Within a halo of mass M the bulk velocity cancels; without a radial shape the pairwise
LOS velocity is Normal(0, Sigma2_ab(M, M)) (with one, see the end of this section):
    cs/sc: sigma_c_sq(M) + sigma_s_sq(M)
    ss:    2 * sigma_s_sq(M)                         # paper eqs. 27-28
Per-mass r-t moments: m10 = c30 = c12 = 0; c20 = c02 = Sigma2; c40 = c04 = 3*Sigma2^2;
c22 = Sigma2^2. The implementation integrates these moments with
the exact `NcNs * u_s` and `NsNs_minus_1 * lambda_ss` kernels used by the real-space
one-halo 2PCF. It calls the HOD factorial-moment methods and assumes neither Poisson
satellites nor factorization beyond the HOD contract.

The base `HOD` contract does provide explicit defaults: `NcNs = N_s` and
`NsNs_minus_1 = N_s**2`. These encode its documented central condition and Poisson
satellite factorial moment. A non-Poisson or differently conditioned HOD must override
the methods; the velocity implementation will use those overrides unchanged.

For mass-dependent `Sigma2`, `J22` integrates `w * Sigma2^2`; `J40` and `J04`
integrate three times that field. It never substitutes the square of the integrated
second moment.

With a radial shape of the satellites' dispersion (`radial_shape="jeans"`,
`annyun.radial_shape`) the variance of a one-halo pair depends on where its satellites
are, and `Sigma2` and `Sigma2^2` above are replaced by their means over the pairs of
mass M at separation r:
    cs/sc: v = sigma_c_sq + sigma_s_sq*S^2(r/R)                       <v>, <v^2> = v, v^2
    ss:    v = sigma_s_sq*(S_1^2 + S_2^2)                             <v> = 2*sigma_s_sq*A
                                                                     <v^2> = sigma_s_sq^2*(2*B + 2*C)
    A = (u S^2 * u)/(u * u),  B = (u S^4 * u)/(u * u),  C = (u S^2 * u S^2)/(u * u)
`J20 = J02` integrates `w * <v>` and `J22` integrates `w * <v^2>` (`J40 = J04 = 3*J22`),
with the same weights `w` as without the shape; `sigma_s_sq` is the variance averaged
over a halo's satellites (`<S^2> = 1`). A, B and C are ratios of direct convolutions of
the NFW profile cut at the halo radius; where a halo has no pairs they are fillers that
multiply a zero weight.

The internal one-halo kernel is the shared mass-resolved object itself; the velocity
calculation does not reconstruct its weight through a separate normalized xi path.
For an ordered auto sample, `cs` and `sc` each use the same `NcNs * u_s` weight and are
stored separately. They are each included once in an auto total, producing the exact
factor of two used by the clustering calculation. `NsNs_minus_1` already counts
ordered distinct satellite pairs, so no additional factor is applied to `ss`.

## 6. LOS projection
mu = cos(theta) = r_par / r;  v_par = mu*v_r + sqrt(1 - mu^2)*v_t.
    m1par = mu*m10
    c2par = mu^2*c20 + (1-mu^2)*c02
    c3par = mu^3*c30 + 3*mu*(1-mu^2)*c12
    c4par = mu^4*c40 + 6*mu^2*(1-mu^2)*c22 + (1-mu^2)^2*c04
Dressing corollaries: c2par -> +Sigma2 (mu-INDEPENDENT); c3par unchanged;
c4par -> +6*c2par*Sigma2 + 3*Sigma2^2. Equivalent statement:
P_g(v_par | r) = P_h(v_par | r) convolved with Normal(0, Sigma2), for every (r, mu).
With a radial shape and the excess e of section 3, c4par gains a further 3*e at every
mu (mu^4*3e + 6*mu^2*(1-mu^2)*e + (1-mu^2)^2*3e = 3e), and the kernel of the convolution
is the mixture of Gaussians over the satellites' places, not one Gaussian.

`PairwiseVelocityMoments.project_los` and `project_los_moments` return the dimensional
mean and `c2` for every result, plus `c3` and `c4` when the higher halo set exists. A
scalar `mu` preserves the pair-moment shape. An array uses the explicit outer
convention `mu.shape + moment.shape`. Optional standardized skewness and excess
kurtosis are `NaN`, without warnings or infinities, when the LOS variance is zero.
For a second-order-only provider, `c3`, `c4`, and standardized outputs are `None`.

## 7. Validity assumptions (state in the module docstring)
Kicks are (i) zero-mean, (ii) independent of halo velocities, environment, and each
other, (iii) isotropic, (iv) Gaussian. (iv) is used only at fourth order. Anisotropic
or infall-correlated satellite kinematics would break the equality of the c20/c02
shifts and the mu-independence of the c2par shift.

With a radial shape, (iv) holds for a satellite at a given place only: over a halo's
satellites the kick is a mixture of Gaussians, which the fourth-order excess of
section 3 accounts for. The two-halo terms then also assume that the place of a
satellite in its halo does not depend on the galaxy of the other halo. That holds for
haloes placed at random. For clustered haloes it is an approximation in every
`profile_geometry`, `host_center` included: pairs near the exclusion scale select
satellites on the near side of their halo, where S^2 is not one on average (in a toy
estimate the c20 of central-satellite pairs is 7 to 16 per cent below the model's inside
the exclusion scale, 1 to 2 per cent above it just outside and within 0.1 per cent of it
beyond about twice the halo radius; see `galaxy_velocity_moments.md`, "Not covered"), and
the third moments miss 3*sigma_s^2 times the covariance of the halo infall with S^2.

## 8. Public API and result layout
Use `TabulatedHaloPairMoments` for explicit `(M1, M2, r)` tables or
`CallableHaloPairMoments` for vectorized fields. Velocity dispersions may be supplied
directly to `HaloModel.galaxy_velocity_moments`, or through tabulated/callable provider
objects. Host-centre tables must match `HaloModel.r`; exact-geometry tables must match
`HaloModel.transform_r`. There is no extrapolation.

The result contains `one_halo`, `two_halo`, and combined `channels`, each with ordered
`cc`, `cs`, `sc`, and `ss` entries. `total` is their all-galaxy auto-correlation sum.
Every entry exposes `r`, pair channel, halo term, assumptions, `D` (also
`pair_density`), `J10`, `J20`, `J02`, `m10`, `m20`, `m02`, `c20`, `c02`, and
`valid`. With a complete higher provider it also exposes `J30`, `J12`, `J40`,
`J22`, `J04`, the corresponding `m` fields, and `c30`, `c12`, `c40`, `c22`,
`c04`. These optional fields are `None` for a second-order provider. Normalized
moments are NaN where `D == 0`.

`OrderedPairVelocityMoments.channel`, `combined_cs_sc`, and `total` provide ordered
channel selection and raw-density sums. `GalaxyVelocityMomentsResult` additionally
provides `channel`, `combined_cs_sc`, `total_one_halo`, `total_two_halo`, and
`all_pairs`. The public `combine_moment_densities` function accepts arbitrary
compatible component results and always sums raw densities before normalization.
Repeated names passed through an ordered-channel combiner are rejected to prevent
accidental double counting.

For the common all-galaxy path, `GalaxyVelocityMomentsResult` directly forwards
`pair_density`, `valid`, `m10`, `c20`, `c02`, and optional higher central moments from
`total`, and its `project_los` method projects that total. This matches the flat result
surface used by the real-space clustering API without removing the detailed channel
objects.

## 9. Pair-density closure with the real-space 2PCF

The existing clustering fields use subpopulation normalizations. Written as ordered
pair densities, their conversion is

    D_1h_cs = D_1h_sc = n_c n_s xi_1h_cs
    D_1h_ss = n_s^2 xi_1h_ss
    D_2h_cc = n_c^2       (1 + xi_2h_cc)
    D_2h_cs = D_2h_sc = n_c n_s (1 + xi_2h_cs)
    D_2h_ss = n_s^2       (1 + xi_2h_ss).

The two-halo unity terms sum to
`n_c^2 + 2 n_c n_s + n_s^2 = n_g^2`. Adding the correlation excesses and both
one-halo `cs/sc` orientations therefore gives

    D_all = n_g^2 * (1 + xi_gg).

Finite-window Hankel transforms can leave a signed one-halo additive component. It is
retained so the equality above remains exact, while normalized component moments are
defined only where that component density is positive. The reconstructed actual-pair
total is still required to be non-negative within numerical tolerance.

## 10. Identities every implementation must satisfy (encode as tests)
- sigma_c_sq = sigma_s_sq = 0  =>  identity map on conditional halo moments.
- kappa40 = c40 - 3*c20^2 and kappa22 = c22 - c20*c02 - 2*c11^2 invariant under sec. 3.
- dress-then-project == project-then-add {+Sigma2; +6*c2par*Sigma2 + 3*Sigma2^2} via sec. 6.
- a single-mass-bin mixture reduces exactly to the conditional dressing.
- weights sum to 1 at every r; symmetric under M1<->M2 for cc and ss.
