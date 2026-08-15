"""Live acceptance tests: Haloemu bundle -> BinnedHaloModel -> Liulu NIG.

These tests exercise the real Haloemu registry (read-only predictions; no
training, no catalogue loads, no cluster jobs) and the installed Liulu
streaming package.  They skip cleanly when either package is unavailable.
"""

import numpy as np
import pytest

haloemu = pytest.importorskip("haloemu")

from annyun import (  # noqa: E402
    BinnedHaloModel,
    CellStatus,
    NFWProfile,
    PerBinVelocityDispersions,
    ZhengHOD,
    build_binned_inputs_from_haloemu,
)
from annyun.hod import HOD  # noqa: E402

THETA_LCDM = [0.3111, 0.6766, 0.9665, 0.810]
THETA_FRN1 = THETA_LCDM + [-5.0]
Z = 0.25
MOMENTS = ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")


class UnitHOD(HOD):
    def N_c(self, logM):
        return np.ones_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))


@pytest.fixture(scope="module")
def registry():
    return haloemu.get_registry()


@pytest.fixture(scope="module")
def lcdm_inputs(registry):
    return build_binned_inputs_from_haloemu(
        gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=registry
    )


@pytest.fixture(scope="module")
def frn1_inputs(registry):
    return build_binned_inputs_from_haloemu(
        gravity="fRn1", redshift=Z, theta=THETA_FRN1, registry=registry
    )


class _MutatingRegistry:
    """Delegate to the real registry, optionally rewriting one result."""

    def __init__(self, real, mutate):
        self._real = real
        self._mutate = mutate

    def predict(self, prop, gravity, z, theta, **kwargs):
        result = self._real.predict(prop, gravity, z, theta, **kwargs)
        return self._mutate(prop, result)

    def load(self, *args, **kwargs):
        return self._real.load(*args, **kwargs)

    def entry(self, *args, **kwargs):
        return self._real.entry(*args, **kwargs)


# --------------------------------------------------------------------- #
# bundle structure, coverage, provenance
# --------------------------------------------------------------------- #

def test_bundle_structure_coverage_and_provenance(lcdm_inputs):
    inputs = lcdm_inputs
    assert inputs.binning.n_bins == 13
    assert inputs.binning.mass_convention == "MG-GLAM Mtot"
    assert inputs.velocity_unit == "km/s"
    assert inputs.tables.has_higher_order
    # coverage: trust floor 3.0 and the xi_mm support cap
    assert inputs.coverage.r_min == pytest.approx(3.0)
    assert inputs.coverage.r_max == pytest.approx(122.5)
    assert inputs.coverage.logM_min == pytest.approx(12.5)
    assert inputs.coverage.logM_max == pytest.approx(14.2)
    assert "b-Tinker-extended-above-14.0" in inputs.coverage.flags
    # unsupported radial slabs are TRIMMED, supported cells VALID/EXCLUDED
    status = inputs.tables.status
    r = inputs.tables.r
    outside = (r < 3.0) | (r > 122.5)
    assert np.all(status[:, :, outside] == int(CellStatus.TRIMMED))
    assert np.all(status[:, :, ~outside] != int(CellStatus.TRIMMED))
    assert not np.any(status == int(CellStatus.MISSING))
    # provenance chain
    prov = inputs.provenance
    assert prov["c12_route"] == "native"
    assert set(prov["entries"]) >= {"vel_binned", "hmf"}
    assert prov["theta_in_design_box"] in (True, None)
    # infall sign on valid cells
    valid = status == int(CellStatus.VALID)
    assert np.all(inputs.tables.m10[valid] < 0.0)


# --------------------------------------------------------------------- #
# 1 (live). unit HOD reproduces Haloemu's own aggregation
# --------------------------------------------------------------------- #

def test_unit_hod_reproduces_haloemu_vel_binned_aggregation(registry, lcdm_inputs):
    model = BinnedHaloModel(
        lcdm_inputs, UnitHOD(), support_occupancy_tolerance=np.inf
    )
    result = model.galaxy_velocity_moments()
    reference = registry.predict(
        "vel_binned", "LCDM", Z, THETA_LCDM, mass_edges=[12.5, 14.2]
    )
    keep = model.r_valid
    for name in MOMENTS:
        ours = getattr(result.total, name)[keep]
        theirs = np.asarray(reference["moments"][name][0, 0], dtype=float)[keep]
        scale = float(np.max(np.abs(theirs)))
        assert np.all(np.isfinite(ours))
        assert np.allclose(ours, theirs, rtol=1e-8, atol=1e-8 * scale), name
    # the all-halo sample density is the summed bin abundance
    assert model.n_g == pytest.approx(float(np.sum(lcdm_inputs.n_bin)), rel=1e-12)


# --------------------------------------------------------------------- #
# 5. native c12 routing and loud degraded fallbacks
# --------------------------------------------------------------------- #

def test_c12_route_is_native_for_both_gravities(lcdm_inputs, frn1_inputs):
    assert lcdm_inputs.provenance["c12_route"] == "native"
    assert frn1_inputs.provenance["c12_route"] == "native"
    assert frn1_inputs.coverage.gravity == "fRn1"
    assert frn1_inputs.tables.has_higher_order


def test_degraded_c12_route_raises_by_default_and_warns_on_request(registry):
    def degrade(prop, result):
        if prop == "vel_binned":
            result = dict(result)
            result["validity"] = dict(result["validity"], c12_route="lcdm-carrier")
        return result

    wrapped = _MutatingRegistry(registry, degrade)
    with pytest.raises(ValueError, match="non-native c12 route"):
        build_binned_inputs_from_haloemu(
            gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=wrapped
        )
    with pytest.warns(RuntimeWarning, match="non-native c12 route"):
        inputs = build_binned_inputs_from_haloemu(
            gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=wrapped,
            on_degraded_c12="warn",
        )
    assert "c12-degraded:lcdm-carrier" in inputs.coverage.flags


def test_incomplete_higher_moments_fall_back_loudly_to_second_order(registry):
    def drop_c12(prop, result):
        if prop == "vel_binned":
            result = dict(result)
            result["moments"] = {
                k: v for k, v in result["moments"].items() if k != "c12"
            }
        return result

    wrapped = _MutatingRegistry(registry, drop_c12)
    with pytest.warns(RuntimeWarning, match="incomplete higher-moment set"):
        inputs = build_binned_inputs_from_haloemu(
            gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=wrapped
        )
    assert not inputs.tables.has_higher_order
    assert any(f.startswith("higher-moments-dropped") for f in inputs.coverage.flags)
    model = BinnedHaloModel(inputs, UnitHOD(), support_occupancy_tolerance=np.inf)
    result = model.galaxy_velocity_moments()
    assert result.total.c30 is None
    assert np.all(np.isfinite(result.total.c20[result.total.valid]))


# --------------------------------------------------------------------- #
# 6 (live). support preflights
# --------------------------------------------------------------------- #

def test_mass_and_radial_support_preflights(registry):
    with pytest.raises(Exception, match="FINE_EDGES|edge"):
        build_binned_inputs_from_haloemu(
            gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=registry,
            mass_edges=[12.45, 14.2],
        )
    with pytest.raises(ValueError, match="no radial bins survive"):
        build_binned_inputs_from_haloemu(
            gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=registry,
            trust_r_min=200.0,
        )


def test_hod_below_lower_mass_support_is_rejected(lcdm_inputs):
    with pytest.raises(ValueError, match="below the lower mass support"):
        BinnedHaloModel(
            lcdm_inputs, ZhengHOD(logMcut=12.0, logM1=13.4, alpha=1.0, sigma=0.2)
        )


# --------------------------------------------------------------------- #
# 8. Haloemu bundle -> Annyun -> Liulu NIG smoke test, both gravities
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("gravity", ["LCDM", "fRn1"])
def test_bundle_to_annyun_to_liulu_nig_smoke(request, gravity):
    liulu = pytest.importorskip("liulu")
    from liulu import StreamingModel
    from liulu.physics.pairwise_velocity import TabulatedMoments
    from liulu.physics.real_space import TabulatedXi
    from liulu.physics.velocity_pdf import NIGPDF
    from astropy.cosmology import FlatLambdaCDM

    inputs = request.getfixturevalue(
        "lcdm_inputs" if gravity == "LCDM" else "frn1_inputs"
    )
    omega_m, h = inputs.provenance["theta"][0], inputs.provenance["theta"][1]
    cosmo = FlatLambdaCDM(H0=100.0 * h, Om0=omega_m)
    model = BinnedHaloModel(
        inputs,
        ZhengHOD(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.2),
        cosmo=cosmo,
        profile=NFWProfile(),
        dispersions=PerBinVelocityDispersions(
            sigma_c_sq=np.full(13, 30.0**2), sigma_s_sq=np.full(13, 250.0**2)
        ),
    )
    ingredients = model.liulu_ingredients()
    compact = ingredients.restricted()
    assert np.all(np.isfinite(compact["m10"])) and np.all(compact["m10"] < 0.0)

    aH = float(cosmo.H(Z).value) / (1.0 + Z) / h  # km/s per Mpc/h
    moments = TabulatedMoments(
        r_table=compact["r"],
        v_r=compact["m10"],
        sigma_r=np.sqrt(compact["c20"]),
        sigma_t=np.sqrt(compact["c02"]),
        gamma_r=compact["c30"] / compact["c20"] ** 1.5,
        kappa_r=compact["c40"] / compact["c20"] ** 2 - 3.0,
        kappa_t=compact["c04"] / compact["c02"] ** 2 - 3.0,
        c_12_table=compact["c12"],
        c_22_table=compact["c22"],
    )
    xi_real = TabulatedXi(compact["r"], compact["xi_gg"], tail="power")
    streaming = StreamingModel(
        xi_real, NIGPDF(moments), aH=aH, y_max=110.0, n_y=300, n_mu=60
    )
    s = np.array([10.0, 20.0, 35.0, 55.0])
    multipoles = streaming.multipoles(s, ell_max=4)
    assert set(multipoles) == {0, 2, 4}
    for ell, values in multipoles.items():
        assert values.shape == s.shape
        assert np.all(np.isfinite(values)), f"ell={ell}"
    # redshift-space monopole must stay clustering-like on these scales
    assert np.all(multipoles[0] > 0.0)
    assert multipoles[0][0] > multipoles[0][-1]


def test_custom_mass_edges_rebin_n_bin_onto_the_requested_binning(registry):
    """Regression: ``vel_binned`` reports ``n_bin`` on ``FINE_EDGES`` always.

    Passing it through unchanged made every non-default ``mass_edges``
    raise ``n_bin must have one entry per mass bin``, so the adapter only
    worked on the full fine grid.  The re-binned abundance must both have
    the requested length and stay exactly consistent with the cumulative
    mass function, which is what the ``BinnedHaloInputs`` check enforces.
    """
    fine = build_binned_inputs_from_haloemu(
        gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=registry
    )
    edges = [12.5, 12.7, 13.0, 14.2]
    coarse = build_binned_inputs_from_haloemu(
        gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=registry,
        mass_edges=edges,
    )

    assert coarse.binning.n_bins == len(edges) - 1
    assert coarse.n_bin.shape == (len(edges) - 1,)
    assert coarse.tables.m10.shape[:2] == (len(edges) - 1, len(edges) - 1)

    # whole fine bins telescope exactly into the requested bins
    fine_edges = np.asarray(fine.binning.edges, dtype=float)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        span = (fine_edges[:-1] >= lo - 1e-9) & (fine_edges[1:] <= hi + 1e-9)
        assert coarse.n_bin[i] == pytest.approx(
            fine.n_bin[span].sum(), rel=1e-12
        )

    # and agree with the cumulative mass function it is validated against
    n_edges = np.asarray(
        coarse.cumulative_n.n_greater_than(edges), dtype=float
    )
    assert coarse.n_bin == pytest.approx(n_edges[:-1] - n_edges[1:], rel=1e-9)


def test_off_grid_mass_edges_still_raise(registry):
    with pytest.raises(ValueError):
        build_binned_inputs_from_haloemu(
            gravity="LCDM", redshift=Z, theta=THETA_LCDM, registry=registry,
            mass_edges=[12.5, 13.05, 13.5],
        )
