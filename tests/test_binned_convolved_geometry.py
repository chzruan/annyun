"""Finite-profile (satellite-offset convolved) two-halo velocity geometry on binned tables.

The host-centre contraction reads the cell pair factor and moments at the
galaxy separation; the convolved mode reads them at the host separation over
the satellite offset kernel and rotates the moment tensors into the
galaxy-separation frame. These tests pin down the exact properties that do
not depend on any particular kernel: the delta-profile limit, the rotation
invariants (velocity-space traces), the mirror symmetry of ``cs``/``sc``, the
``cc`` channel and the one-halo term being untouched, the large-separation
limit, and the bookkeeping of nodes that cannot be convolved.

Two evaluations exist: the reference ``"lattice"`` path (interpolate, rotate
and integrate every cell on the full ``(r, y, mu)`` lattice) and the
production ``"operator"`` path (the same sums through the grid-only sparse
quadrature operator, ``annyun.velocity._binned_offset_operator``).  The
kernel-independent tests run on both; the last block pins the two to each
other at roundoff.
"""

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from annyun import (
    BinnedCoverage,
    BinnedHaloInputs,
    BinnedHaloModel,
    BinnedHaloPairTables,
    CellStatus,
    MassBinning,
    PerBinVelocityDispersions,
    ZhengHOD,
)
from annyun.profile_geometry import close_compact_support
from annyun.profiles import Profile
from annyun.velocity import (
    clear_offset_quadrature_operator_cache,
    offset_quadrature_operator_cache_info,
)
from annyun.velocity import _binned_offset_operator as offset_operator

MOMENTS = ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")
DENSITIES = ("D", "J10", "J20", "J02", "J30", "J12", "J40", "J22", "J04")
METHODS = ("operator", "lattice")


class ExponentialCumulative:
    def __init__(self, A=1e-3, k=2.3, mu0=13.0):
        self.A, self.k, self.mu0 = A, k, mu0

    def n_greater_than(self, logM):
        logM = np.asarray(logM, dtype=float)
        return self.A * np.exp(-self.k * (logM - self.mu0))

    def density(self, logM):
        logM = np.asarray(logM, dtype=float)
        return self.k * self.A * np.exp(-self.k * (logM - self.mu0))


class UniformSphere(Profile):
    """Top-hat satellite profile of radius ``radius`` (analytic offset kernel)."""

    def __init__(self, radius):
        self.radius = float(radius)

    def c_and_R(self, logM, z, cosmo):
        size = np.asarray(logM).size
        return np.ones(size), np.full(size, self.radius)

    def u_r(self, r, logM, z, cosmo):
        r = np.asarray(r, dtype=float)[None, :]
        values = np.where(r <= self.radius, 3.0 / (4.0 * np.pi * self.radius**3), 0.0)
        return np.broadcast_to(values, (np.asarray(logM).size, r.shape[1])).copy()

    def u_k(self, k, logM, z, cosmo):
        k = np.asarray(k, dtype=float)[None, :] * self.radius
        safe = np.where(k == 0.0, 1.0, k)
        values = np.where(k == 0.0, 1.0, 3.0 * (np.sin(safe) - safe * np.cos(safe)) / safe**3)
        return np.broadcast_to(values, (np.asarray(logM).size, k.shape[1])).copy()


class DeltaProfile(Profile):
    def c_and_R(self, logM, z, cosmo):
        size = np.asarray(logM).size
        return np.ones(size), np.zeros(size)

    def u_r(self, r, logM, z, cosmo):
        return np.zeros((np.asarray(logM).size, np.asarray(r).size))

    def u_k(self, k, logM, z, cosmo):
        return np.ones((np.asarray(logM).size, np.asarray(k).size))


def make_tables(B, r, *, constant=False, exclusion_floor=None):
    idx = np.arange(B, dtype=float)
    bias = 1.0 + 0.3 * idx
    xi = bias[:, None, None] * bias[None, :, None] * (r / 8.0) ** -1.6
    scale = 1.0 + 0.05 * (idx[:, None, None] + idx[None, :, None])
    shape_r = (r / 20.0) ** -0.4
    if constant:
        scale = np.ones_like(scale)
        shape_r = np.ones_like(shape_r)
    m10 = -120.0 * scale * shape_r * np.ones_like(xi)
    c20 = (240.0**2) * scale * (1.0 + 0.1 * shape_r) * np.ones_like(xi)
    c02 = (160.0**2) * scale * (1.0 + 0.05 * shape_r) * np.ones_like(xi)
    fields = dict(
        m10=m10,
        c20=c20,
        c02=c02,
        c30=-3.0e5 * scale * shape_r * np.ones_like(xi),
        c12=-9.0e4 * scale * np.ones_like(xi),
        c40=3.4 * c20**2,
        c22=1.15 * c20 * c02,
        c04=3.2 * c02**2,
    )
    status = np.full(xi.shape, int(CellStatus.VALID), dtype=np.int64)
    if exclusion_floor is not None:
        excluded = r[None, None, :] < exclusion_floor
        xi = np.where(excluded, -1.0, xi)
        status[np.broadcast_to(excluded, status.shape)] = int(CellStatus.EXCLUDED)
    return BinnedHaloPairTables(r=r, xi_hh=xi, status=status, **fields)


def make_inputs(B=4, r=None, **kwargs):
    if r is None:
        r = np.geomspace(0.6, 120.0, 40)
    edges = np.linspace(12.9, 14.5, B + 1)
    cumulative = ExponentialCumulative()
    n_edges = cumulative.n_greater_than(edges)
    return BinnedHaloInputs(
        binning=MassBinning(edges=edges, mass_convention="test"),
        n_bin=n_edges[:-1] - n_edges[1:],
        tables=make_tables(B, r, **kwargs),
        coverage=BinnedCoverage(
            logM_min=edges[0], logM_max=edges[-1], r_min=float(r[0]), r_max=float(r[-1]),
            gravity="LCDM", redshift=0.25,
        ),
        velocity_unit="km/s",
        cumulative_n=cumulative,
    )


def make_model(inputs, profile, geometry, **kwargs):
    B = inputs.binning.n_bins
    return BinnedHaloModel(
        inputs,
        ZhengHOD(logMcut=13.0, logM1=13.6, alpha=1.0, sigma=0.2),
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        profile=profile,
        dispersions=PerBinVelocityDispersions(
            sigma_c_sq=np.full(B, 30.0**2), sigma_s_sq=np.full(B, 250.0**2)
        ),
        support_occupancy_tolerance=np.inf,
        profile_geometry=geometry,
        offset_grid=(1e-4, 50.0, 512),
        geometry_radius_chunk_size=8,
        **kwargs,
    )


@pytest.mark.parametrize("method", METHODS)
def test_delta_profile_reproduces_the_host_centre_contraction_exactly(method):
    inputs = make_inputs()
    host = make_model(inputs, DeltaProfile(), "host_center").galaxy_velocity_moments()
    conv = make_model(
        inputs, DeltaProfile(), "convolved_fourth_order", geometry_method=method
    ).galaxy_velocity_moments()
    for name in ("cc", "cs", "sc", "ss"):
        a, b = host.two_halo.channel(name), conv.two_halo.channel(name)
        for field in ("D", "J10", "J20", "J02", "J30", "J12", "J40", "J22", "J04"):
            np.testing.assert_allclose(getattr(b, field), getattr(a, field), rtol=1e-13, atol=0.0)
    assert conv.profile_geometry == "convolved_fourth_order"


def test_cc_and_one_halo_terms_are_untouched_and_sc_mirrors_cs():
    inputs = make_inputs()
    host = make_model(inputs, UniformSphere(0.9), "host_center").galaxy_velocity_moments()
    conv = make_model(inputs, UniformSphere(0.9), "convolved_fourth_order").galaxy_velocity_moments()
    for field in ("D", "J10", "J20", "J02", "J40"):
        np.testing.assert_array_equal(getattr(conv.two_halo.cc, field), getattr(host.two_halo.cc, field))
        np.testing.assert_array_equal(getattr(conv.one_halo.cs, field), getattr(host.one_halo.cs, field))
        np.testing.assert_array_equal(getattr(conv.two_halo.sc, field), getattr(conv.two_halo.cs, field))
    # the satellite channels do change where the offsets matter
    r = inputs.tables.r
    small = (r > 1.0) & (r < 5.0)
    assert np.any(np.abs(conv.two_halo.cs.c02[small] / host.two_halo.cs.c02[small] - 1.0) > 1e-3)
    assert conv.two_halo.cs.assumptions["profile_geometry"] == "convolved_fourth_order"


def test_rotation_invariants_hold_for_constant_tables():
    """With r-independent cell moments and equal weights the velocity-space traces are exact invariants.

    ``E|dv|^2 = m20 + 2 m02`` and ``E|dv|^4 = m40 + 4 m22 + 8/3 m04`` do not
    depend on the frame, so for tables constant in r (and no exclusion) the
    convolved traces must equal the host-centre traces node by node, while
    the individual components are redistributed by the rotation.
    """
    r = np.geomspace(0.6, 120.0, 40)
    inputs = make_inputs(B=3, r=r, constant=True)
    host = make_model(inputs, UniformSphere(1.2), "host_center").galaxy_velocity_moments()
    conv = make_model(inputs, UniformSphere(1.2), "convolved_fourth_order").galaxy_velocity_moments()
    for name in ("cs", "ss"):
        a, b = host.two_halo.channel(name), conv.two_halo.channel(name)
        inside = r < r[-1] - 2.4  # convolvable nodes
        trace2_host = (a.J20 + 2.0 * a.J02) / a.D
        trace2_conv = (b.J20 + 2.0 * b.J02) / b.D
        trace4_host = (a.J40 + 4.0 * a.J22 + 8.0 / 3.0 * a.J04) / a.D
        trace4_conv = (b.J40 + 4.0 * b.J22 + 8.0 / 3.0 * b.J04) / b.D
        np.testing.assert_allclose(trace2_conv[inside], trace2_host[inside], rtol=1e-9)
        np.testing.assert_allclose(trace4_conv[inside], trace4_host[inside], rtol=1e-9)
        # constant tables and a xi that only depends on r: D is the pure density convolution and the
        # per-component rotation moves variance from radial to transverse where gamma < 1
        near = (r > 0.8) & (r < 3.0)
        assert np.all(b.m02[near] > a.m02[near])
        assert np.all(b.m20[near] < a.m20[near])
        # far from the halo radius the rotation is O((y/r)^2)
        far = (r > 60.0) & inside
        np.testing.assert_allclose(b.c02[far], a.c02[far], rtol=2e-3)
        np.testing.assert_allclose(b.m10[far], a.m10[far], rtol=2e-3)


@pytest.mark.parametrize("method", METHODS)
def test_unconvolvable_tail_nodes_keep_the_host_centre_values_and_are_reported(method):
    r = np.geomspace(0.6, 30.0, 24)
    inputs = make_inputs(B=3, r=r)
    host = make_model(inputs, UniformSphere(1.0), "host_center").galaxy_velocity_moments()
    conv = make_model(
        inputs, UniformSphere(1.0), "convolved_fourth_order", geometry_method=method
    ).galaxy_velocity_moments()
    cs = conv.two_halo.cs
    tail = int(cs.assumptions["host_center_tail_nodes"])
    assert tail == int(np.count_nonzero(r + 1.0 > r[-1] * (1 + 1e-12)))
    assert tail >= 1
    np.testing.assert_allclose(cs.D[-tail:], host.two_halo.cs.D[-tail:], rtol=1e-12)
    np.testing.assert_allclose(cs.c02[-tail:], host.two_halo.cs.c02[-tail:], rtol=1e-12)
    assert cs.assumptions["host_center_tail_from_mpc_h"] == pytest.approx(float(r[-tail]))
    ss_tail = int(conv.two_halo.ss.assumptions["host_center_tail_nodes"])
    assert ss_tail == int(np.count_nonzero(r + 2.0 > r[-1] * (1 + 1e-12)))


@pytest.mark.parametrize("method", METHODS)
def test_excluded_host_pairs_still_yield_satellite_pairs_below_the_floor(method):
    """Pairs of galaxies closer than the host exclusion floor exist only through offsets."""
    r = np.geomspace(0.3, 60.0, 36)
    inputs = make_inputs(B=3, r=r, exclusion_floor=1.0)
    host = make_model(inputs, UniformSphere(1.0), "host_center").galaxy_velocity_moments()
    conv = make_model(
        inputs, UniformSphere(1.0), "convolved_fourth_order", geometry_method=method
    ).galaxy_velocity_moments()
    below = r < 1.0
    assert np.all(host.two_halo.cs.D[below] == 0.0)
    assert np.all(conv.two_halo.cs.D[below] > 0.0)
    assert np.all(np.isfinite(conv.two_halo.cs.c02[below]))
    assert np.all(conv.two_halo.cs.c02[below] > 0.0)
    # the joint-support pair density and the moment densities share one support: normalised moments are finite
    # wherever D > 0 and the mixed raw-density closure D = J00 holds by construction
    assert np.all(conv.two_halo.ss.valid == (conv.two_halo.ss.D > 0.0))


def test_offset_kernels_are_occupation_averaged_and_normalised():
    inputs = make_inputs(B=4)
    model = make_model(inputs, UniformSphere(0.7), "convolved_fourth_order")
    kernels = model.satellite_offset_kernels()
    assert kernels.n_mass == 4
    for b in range(4):
        if model.weights.W_s[b] == 0.0:
            continue
        kernel, y_max = kernels.radial_kernel("cs", 0, b), kernels.maximum_offset("cs", 0, b)
        assert y_max == pytest.approx(0.7)
        nodes, values = close_compact_support(kernels.y, kernel, y_max)
        volume = np.trapezoid(4.0 * np.pi * nodes**2 * values, nodes)
        assert volume == pytest.approx(1.0, rel=1e-9)  # renormalised on the closed compact support
    assert model.satellite_offset_kernels() is kernels  # cached


def test_requires_higher_order_tables_and_rejects_unknown_geometry():
    inputs = make_inputs()
    with pytest.raises(ValueError, match="profile_geometry must be"):
        make_model(inputs, UniformSphere(0.7), "convolved_second_order")
    with pytest.raises(ValueError, match="geometry_method must be"):
        make_model(inputs, UniformSphere(0.7), "convolved_fourth_order", geometry_method="fast")
    with pytest.raises(ValueError, match="geometry_kernel_batch_size"):
        make_model(
            inputs, UniformSphere(0.7), "convolved_fourth_order", geometry_kernel_batch_size=0
        )
    r = inputs.tables.r
    lower = BinnedHaloPairTables(
        r=r, xi_hh=inputs.tables.xi_hh, status=inputs.tables.status,
        m10=inputs.tables.m10, c20=inputs.tables.c20, c02=inputs.tables.c02,
    )
    second_order = BinnedHaloInputs(
        binning=inputs.binning, n_bin=inputs.n_bin, tables=lower, coverage=inputs.coverage,
        velocity_unit="km/s", cumulative_n=inputs.cumulative_n,
    )
    with pytest.raises(ValueError, match="requires the complete"):
        make_model(second_order, UniformSphere(0.7), "convolved_fourth_order")


# --------------------------------------------------------------------------- #
# the factorised operator evaluation against the lattice reference
# --------------------------------------------------------------------------- #


def _channel_cases():
    """Synthetic configurations that exercise every branch of the quadrature.

    Off-grid closure nodes (a top-hat radius that is not an offset-grid node),
    host separations below the source grid (``r`` starting below the halo
    radius), an exclusion floor with its partial-support ramp, unequal bin
    counts, and constant tables.
    """
    yield "default", make_inputs(B=4), UniformSphere(0.9)
    yield "floor", make_inputs(B=3, r=np.geomspace(0.3, 60.0, 36), exclusion_floor=1.0), UniformSphere(1.0)
    yield "constant", make_inputs(B=3, r=np.geomspace(0.6, 120.0, 40), constant=True), UniformSphere(1.2)
    yield "five_bins", make_inputs(B=5, r=np.geomspace(0.4, 90.0, 33), exclusion_floor=0.7), UniformSphere(0.55)


@pytest.mark.parametrize("label,inputs,profile", list(_channel_cases()), ids=lambda v: v if isinstance(v, str) else "")
def test_operator_evaluation_matches_the_lattice_reference_to_roundoff(label, inputs, profile):
    """Same lattice points, same weights, same products -- reassociated sums only."""
    lattice = make_model(
        inputs, profile, "convolved_fourth_order", geometry_method="lattice"
    ).galaxy_velocity_moments()
    operator = make_model(
        inputs, profile, "convolved_fourth_order", geometry_method="operator"
    ).galaxy_velocity_moments()
    for name in ("cs", "sc", "ss"):
        a, b = lattice.two_halo.channel(name), operator.two_halo.channel(name)
        for field in DENSITIES:
            x, y = getattr(a, field), getattr(b, field)
            np.testing.assert_allclose(y, x, rtol=0.0, atol=1e-12 * np.max(np.abs(x)))
        np.testing.assert_array_equal(b.valid, a.valid)
        for moment in MOMENTS:
            x, y = getattr(a, moment)[a.valid], getattr(b, moment)[a.valid]
            np.testing.assert_allclose(y, x, rtol=1e-11, atol=1e-11 * np.max(np.abs(x)))
        assert a.assumptions["offset_evaluation"] == "lattice"
        assert b.assumptions["offset_evaluation"].startswith("factorised_operator")
    # the combined result carries the same numbers
    for moment in ("m10", "c02", "c04"):
        x, y = getattr(lattice.total, moment), getattr(operator.total, moment)
        ok = np.isfinite(x)
        np.testing.assert_allclose(y[ok], x[ok], rtol=1e-11)


def test_operator_rotation_table_reproduces_the_closed_form_rotation():
    """The monomial rotation table is ``_rotate_axisymmetric_raw_moments`` expanded in gamma."""
    from annyun.velocity import RawVelocityMoments
    from annyun.velocity.geometry import _rotate_axisymmetric_raw_moments

    rng = np.random.default_rng(7)
    gamma = rng.uniform(-1.0, 1.0, size=64)
    raw = {name: rng.normal(size=64) for name in ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")}
    reference = _rotate_axisymmetric_raw_moments(RawVelocityMoments(**raw), gamma)
    tensor = offset_operator.rotation_coefficient_tensor()
    fields = np.stack([np.ones(64)] + [raw[name] for name in offset_operator.LATTICE_FIELDS[1:]])
    powers = np.stack([gamma**j for j in range(tensor.shape[2])])
    rotated = np.einsum("okj,kn,jn->on", tensor, fields, powers)
    for o, out in enumerate(offset_operator.OUTPUT_DENSITIES[1:], start=1):
        np.testing.assert_allclose(rotated[o], getattr(reference, "m" + out[1:]), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(rotated[0], 1.0)  # D: the pair factor alone
    # the velocity-space traces are gamma independent
    trace2 = tensor[2] + 2.0 * tensor[3]
    trace4 = tensor[6] + 4.0 * tensor[7] + 8.0 / 3.0 * tensor[8]
    assert np.allclose(trace2[:, 1:], 0.0) and np.allclose(trace4[:, 1:], 0.0)


def test_dressing_after_integration_matches_dressing_before_interpolation():
    """The isotropic residual commutes with rotation and integration (used by the operator path)."""
    from annyun.velocity import RawVelocityMoments, central_to_raw_moments, dress_with_isotropic_residual
    from annyun.velocity.geometry import _rotate_axisymmetric_raw_moments

    rng = np.random.default_rng(11)
    gamma = rng.uniform(-1.0, 1.0, size=32)
    central = {
        "m10": rng.normal(size=32), "c20": rng.uniform(1, 2, 32), "c02": rng.uniform(1, 2, 32),
        "c30": rng.normal(size=32), "c12": rng.normal(size=32),
        "c40": rng.uniform(3, 6, 32), "c22": rng.uniform(1, 3, 32), "c04": rng.uniform(3, 6, 32),
    }
    residual = 0.7
    before = _rotate_axisymmetric_raw_moments(dress_with_isotropic_residual(central, residual), gamma)
    undressed = _rotate_axisymmetric_raw_moments(central_to_raw_moments(**central), gamma)
    stacked = np.stack([np.ones(32)] + [getattr(undressed, "m" + n[1:]) for n in offset_operator.OUTPUT_DENSITIES[1:]], axis=-1)
    after = offset_operator.dress_integrated_densities(stacked, np.full(32, residual))
    for o, out in enumerate(offset_operator.OUTPUT_DENSITIES[1:], start=1):
        np.testing.assert_allclose(after[:, o], getattr(before, "m" + out[1:]), rtol=1e-13, atol=1e-13)


def test_operator_is_cached_across_models_and_can_be_bypassed():
    clear_offset_quadrature_operator_cache()
    assert offset_quadrature_operator_cache_info()["entries"] == 0
    inputs = make_inputs(B=4)
    first = make_model(inputs, UniformSphere(0.9), "convolved_fourth_order").galaxy_velocity_moments()
    info = offset_quadrature_operator_cache_info()
    assert info["entries"] == 1 and info["nbytes"] > 0
    # a different HOD on the same grids reuses the operator
    other = BinnedHaloModel(
        inputs, ZhengHOD(logMcut=13.2, logM1=13.9, alpha=0.8, sigma=0.3),
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3), profile=UniformSphere(0.9),
        dispersions=PerBinVelocityDispersions(sigma_c_sq=np.full(4, 30.0**2), sigma_s_sq=np.full(4, 250.0**2)),
        support_occupancy_tolerance=np.inf, profile_geometry="convolved_fourth_order",
        offset_grid=(1e-4, 50.0, 512),
    ).galaxy_velocity_moments()
    assert offset_quadrature_operator_cache_info()["entries"] == 1
    assert not np.allclose(other.two_halo.cs.D, first.two_halo.cs.D)
    # bypassing the cache gives the same numbers and leaves the cache alone
    uncached = make_model(
        inputs, UniformSphere(0.9), "convolved_fourth_order", geometry_operator_cache=False
    ).galaxy_velocity_moments()
    assert offset_quadrature_operator_cache_info()["entries"] == 1
    np.testing.assert_array_equal(uncached.two_halo.cs.J02, first.two_halo.cs.J02)
    # a larger kernel support on the same grids extends the cached operator in place
    bigger = make_model(inputs, UniformSphere(1.5), "convolved_fourth_order").galaxy_velocity_moments()
    assert offset_quadrature_operator_cache_info()["entries"] == 1
    assert bigger.two_halo.cs.assumptions["host_center_tail_nodes"] >= first.two_halo.cs.assumptions["host_center_tail_nodes"]
    clear_offset_quadrature_operator_cache()


def test_kernel_batch_size_does_not_change_the_result():
    inputs = make_inputs(B=4)
    one = make_model(
        inputs, UniformSphere(0.9), "convolved_fourth_order", geometry_kernel_batch_size=1
    ).galaxy_velocity_moments()
    many = make_model(
        inputs, UniformSphere(0.9), "convolved_fourth_order", geometry_kernel_batch_size=64
    ).galaxy_velocity_moments()
    for name in ("cs", "ss"):
        for field in DENSITIES:
            np.testing.assert_allclose(
                getattr(many.two_halo.channel(name), field), getattr(one.two_halo.channel(name), field), rtol=1e-14
            )


def test_cell_polynomials_reproduce_the_interpolated_lattice_products():
    """On each source interval ``F * m_k`` is the polynomial the operator path uses."""
    from annyun.velocity import central_to_raw_moments

    rng = np.random.default_rng(3)
    n_r = 9
    F = rng.uniform(0.0, 3.0, size=(2, n_r))
    central = {
        "m10": rng.normal(size=(2, n_r)), "c20": rng.uniform(1, 2, (2, n_r)), "c02": rng.uniform(1, 2, (2, n_r)),
        "c30": rng.normal(size=(2, n_r)), "c12": rng.normal(size=(2, n_r)),
        "c40": rng.uniform(3, 6, (2, n_r)), "c22": rng.uniform(1, 3, (2, n_r)), "c04": rng.uniform(3, 6, (2, n_r)),
    }
    coefficients = offset_operator.cell_polynomials(F, central)
    assert coefficients.shape == (2, n_r - 1, 6, len(offset_operator.LATTICE_FIELDS))
    t = rng.uniform(0.0, 1.0, size=5)
    powers = t[:, None] ** np.arange(6)[None, :]
    for cell in range(2):
        for n in range(n_r - 1):
            lerp = lambda v: v[cell, n] + (v[cell, n + 1] - v[cell, n]) * t
            raw = central_to_raw_moments(**{k: lerp(v) for k, v in central.items()})
            expected = [lerp(F)] + [lerp(F) * getattr(raw, k) for k in offset_operator.LATTICE_FIELDS[1:]]
            evaluated = powers @ coefficients[cell, n]  # (5, n_fields)
            np.testing.assert_allclose(evaluated, np.stack(expected, axis=-1), rtol=1e-13, atol=1e-13)
