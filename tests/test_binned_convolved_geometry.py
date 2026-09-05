"""Finite-profile (satellite-offset convolved) two-halo velocity geometry on binned tables.

The host-centre contraction reads the cell pair factor and moments at the
galaxy separation; the convolved mode reads them at the host separation over
the satellite offset kernel and rotates the moment tensors into the
galaxy-separation frame. These tests pin down the exact properties that do
not depend on any particular kernel: the delta-profile limit, the rotation
invariants (velocity-space traces), the mirror symmetry of ``cs``/``sc``, the
``cc`` channel and the one-halo term being untouched, the large-separation
limit, and the bookkeeping of nodes that cannot be convolved.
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

MOMENTS = ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")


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


def test_delta_profile_reproduces_the_host_centre_contraction_exactly():
    inputs = make_inputs()
    host = make_model(inputs, DeltaProfile(), "host_center").galaxy_velocity_moments()
    conv = make_model(inputs, DeltaProfile(), "convolved_fourth_order").galaxy_velocity_moments()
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


def test_unconvolvable_tail_nodes_keep_the_host_centre_values_and_are_reported():
    r = np.geomspace(0.6, 30.0, 24)
    inputs = make_inputs(B=3, r=r)
    host = make_model(inputs, UniformSphere(1.0), "host_center").galaxy_velocity_moments()
    conv = make_model(inputs, UniformSphere(1.0), "convolved_fourth_order").galaxy_velocity_moments()
    cs = conv.two_halo.cs
    tail = int(cs.assumptions["host_center_tail_nodes"])
    assert tail == int(np.count_nonzero(r + 1.0 > r[-1] * (1 + 1e-12)))
    assert tail >= 1
    np.testing.assert_allclose(cs.D[-tail:], host.two_halo.cs.D[-tail:], rtol=1e-12)
    np.testing.assert_allclose(cs.c02[-tail:], host.two_halo.cs.c02[-tail:], rtol=1e-12)
    assert cs.assumptions["host_center_tail_from_mpc_h"] == pytest.approx(float(r[-tail]))
    ss_tail = int(conv.two_halo.ss.assumptions["host_center_tail_nodes"])
    assert ss_tail == int(np.count_nonzero(r + 2.0 > r[-1] * (1 + 1e-12)))


def test_excluded_host_pairs_still_yield_satellite_pairs_below_the_floor():
    """Pairs of galaxies closer than the host exclusion floor exist only through offsets."""
    r = np.geomspace(0.3, 60.0, 36)
    inputs = make_inputs(B=3, r=r, exclusion_floor=1.0)
    host = make_model(inputs, UniformSphere(1.0), "host_center").galaxy_velocity_moments()
    conv = make_model(inputs, UniformSphere(1.0), "convolved_fourth_order").galaxy_velocity_moments()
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
