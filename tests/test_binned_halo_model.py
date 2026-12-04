"""Acceptance tests for the binned Haloemu -> Annyun contract (synthetic).

Covers: machine-precision agreement of the unit-HOD reduction with the
reference pair-weighted aggregation algebra, the pair-density closure on the
shared binned kernel, ordered-pair/symmetry/units/m10-sign conventions,
exclusion versus unsupported-cell policies with coverage reports, support
preflights, and the coarsening-sensitivity diagnostic.  Annyun's tests do
not import Haloemu (the live-emulator tests were removed with the adapter on
2026-12-04).
"""

import numpy as np
import pytest

from annyun import (
    BinnedHaloInputs,
    BinnedHaloModel,
    BinnedHaloPairTables,
    BinnedCoverage,
    CellStatus,
    GaussianVelocityBias,
    MassBinning,
    NFWProfile,
    PerBinVelocityDispersions,
    ZhengHOD,
)
from annyun.hod import HOD

MOMENTS = ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")


class UnitHOD(HOD):
    """N_c = 1, N_s = 0: the galaxy sample is exactly the halo sample."""

    def N_c(self, logM):
        return np.ones_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))


class ExponentialCumulative:
    """Analytic n(>logM) = A exp(-k (logM - mu0)) with exact density."""

    def __init__(self, A=1e-3, k=2.3, mu0=13.0):
        self.A, self.k, self.mu0 = A, k, mu0

    def n_greater_than(self, logM):
        logM = np.asarray(logM, dtype=float)
        return self.A * np.exp(-self.k * (logM - self.mu0))

    def density(self, logM):
        logM = np.asarray(logM, dtype=float)
        return self.k * self.A * np.exp(-self.k * (logM - self.mu0))


def synthetic_tables(B=4, r=None, higher=True):
    if r is None:
        r = np.geomspace(3.0, 60.0, 8)
    idx = np.arange(B, dtype=float)
    bias = 1.0 + 0.4 * idx
    xi = bias[:, None, None] * bias[None, :, None] * (r / 10.0) ** -1.5
    scale = 1.0 + 0.08 * (idx[:, None, None] + idx[None, :, None])
    shape_r = (r / 20.0) ** -0.3
    m10 = -110.0 * scale * shape_r
    c20 = (230.0**2) * scale
    c02 = (170.0**2) * scale * (1.0 + 0.02 * shape_r)
    fields = dict(m10=m10 * np.ones_like(xi), c20=c20 * np.ones_like(xi),
                  c02=c02 * np.ones_like(xi))
    if higher:
        fields.update(
            c30=-2.0e5 * scale * np.ones_like(xi),
            c12=-8.0e4 * scale * np.ones_like(xi),
            c40=3.25 * fields["c20"] ** 2,
            c22=1.12 * fields["c20"] * fields["c02"],
            c04=3.15 * fields["c02"] ** 2,
        )
    status = np.full(xi.shape, int(CellStatus.VALID), dtype=np.int64)
    return BinnedHaloPairTables(r=r, xi_hh=xi, status=status, **fields)


def synthetic_inputs(B=4, higher=True, tables=None):
    edges = 13.0 + 0.2 * np.arange(B + 1)
    cumulative = ExponentialCumulative()
    n_edges = cumulative.n_greater_than(edges)
    n_bin = n_edges[:-1] - n_edges[1:]
    tables = synthetic_tables(B=B, higher=higher) if tables is None else tables
    coverage = BinnedCoverage(
        logM_min=float(edges[0]), logM_max=float(edges[-1]),
        r_min=float(tables.r[0]), r_max=float(tables.r[-1]),
        gravity="LCDM", redshift=0.25,
    )
    return BinnedHaloInputs(
        binning=MassBinning(edges=edges, mass_convention="synthetic-Mtot"),
        n_bin=n_bin,
        tables=tables,
        coverage=coverage,
        cumulative_n=cumulative,
    )


def unit_model(inputs, **kwargs):
    kwargs.setdefault("support_occupancy_tolerance", np.inf)
    return BinnedHaloModel(inputs, UnitHOD(), **kwargs)


def reference_unit_aggregation(n_bin, tables):
    """Independent pair-weighted aggregation (the Haloemu vel_binned algebra).

    Ordered full double sum with weights n_b1 n_b2 (1 + xi); central -> raw
    -> weighted mean -> central, written out by hand.
    """
    xi = tables.xi_hh
    w = n_bin[:, None, None] * n_bin[None, :, None] * (1.0 + xi)
    m10, c20, c02 = tables.m10, tables.c20, tables.c02
    raw = {
        "m10": m10,
        "m20": c20 + m10**2,
        "m02": c02,
        "m30": tables.c30 + 3.0 * m10 * c20 + m10**3,
        "m12": tables.c12 + m10 * c02,
        "m40": tables.c40 + 4.0 * m10 * tables.c30 + 6.0 * m10**2 * c20 + m10**4,
        "m22": tables.c22 + 2.0 * m10 * tables.c12 + m10**2 * c02,
        "m04": tables.c04,
    }
    D = np.sum(w, axis=(0, 1))
    mean = {k: np.sum(w * v, axis=(0, 1)) / D for k, v in raw.items()}
    mu = mean["m10"]
    return {
        "D": D,
        "m10": mu,
        "c20": mean["m20"] - mu**2,
        "c02": mean["m02"],
        "c30": mean["m30"] - 3.0 * mu * mean["m20"] + 2.0 * mu**3,
        "c12": mean["m12"] - mu * mean["m02"],
        "c40": mean["m40"] - 4.0 * mu * mean["m30"] + 6.0 * mu**2 * mean["m20"]
        - 3.0 * mu**4,
        "c22": mean["m22"] - 2.0 * mu * mean["m12"] + mu**2 * mean["m02"],
        "c04": mean["m04"],
    }


# --------------------------------------------------------------------- #
# 1. unit HOD == reference aggregation to machine precision
# --------------------------------------------------------------------- #

def test_unit_hod_matches_reference_aggregation_to_machine_precision():
    inputs = synthetic_inputs()
    model = unit_model(inputs)
    result = model.galaxy_velocity_moments()
    reference = reference_unit_aggregation(inputs.n_bin, inputs.tables)
    assert np.allclose(result.total.D, reference["D"], rtol=1e-12, atol=0.0)
    for name in MOMENTS:
        values = getattr(result.total, name)
        assert np.allclose(values, reference[name], rtol=1e-10, atol=1e-10), name
    # the galaxy sample is the halo sample
    n_expected = float(np.sum(inputs.n_bin))
    assert np.isclose(model.n_g, n_expected, rtol=1e-13)
    assert model.n_s == 0.0


# --------------------------------------------------------------------- #
# 2. closure D = n_g**2 (1 + xi_gg) on the shared kernel
# --------------------------------------------------------------------- #

def test_pair_density_closure_with_satellites():
    from astropy.cosmology import FlatLambdaCDM

    inputs = synthetic_inputs()
    hod = ZhengHOD(logMcut=13.05, logM1=13.6, alpha=1.0, sigma=0.2)
    model = BinnedHaloModel(
        inputs,
        hod,
        cosmo=FlatLambdaCDM(H0=67.66, Om0=0.3111),
        profile=NFWProfile(),
        dispersions=PerBinVelocityDispersions(
            sigma_c_sq=np.full(4, 40.0**2), sigma_s_sq=np.full(4, 260.0**2)
        ),
        support_occupancy_tolerance=np.inf,
    )
    clustering = model.galaxy_clustering()
    moments = model.galaxy_velocity_moments()
    keep = clustering.r_valid & np.isfinite(clustering.xi_gg)
    assert np.any(keep)
    closure = model.n_g**2 * (1.0 + clustering.xi_gg[keep])
    assert np.allclose(clustering.D_total[keep], closure, rtol=1e-12)
    # same kernel: the clustering density IS the moments' pair density
    assert clustering.D_total is moments.total.D
    # n_g equals the independent continuous-mass integral
    dense = np.linspace(13.0, 13.8, 40001)
    nu = inputs.cumulative_n.density(dense)
    n_ref = np.trapezoid(nu * (hod.N_c(dense) + hod.N_s(dense)), dense)
    assert np.isclose(model.n_g, n_ref, rtol=1e-8)
    # ordered channels sum to the total at raw-density level
    channel_sum = sum(clustering.channel_D[name] for name in ("cc", "cs", "sc", "ss"))
    assert np.allclose(channel_sum[keep], clustering.D_total[keep], rtol=1e-12)


def test_mass_resolved_dispersion_provider_route():
    inputs = synthetic_inputs()
    provider = GaussianVelocityBias(
        sigma_vir=lambda logM: 300.0 * (10.0 ** (logM - 13.4)) ** (1.0 / 3.0),
        alpha_c=0.2,
        alpha_s=1.0,
    )
    model = unit_model(inputs, dispersions=provider)
    assert np.all(model.weights.sigma_c_sq > 0.0)
    result = model.galaxy_velocity_moments()
    baseline = unit_model(inputs).galaxy_velocity_moments()
    assert np.all(result.total.c20 > baseline.total.c20)


# --------------------------------------------------------------------- #
# 3. ordered pairs, symmetry, units, m10 sign
# --------------------------------------------------------------------- #

def test_ordered_channels_symmetry_and_factor_two():
    from astropy.cosmology import FlatLambdaCDM

    inputs = synthetic_inputs()
    model = BinnedHaloModel(
        inputs,
        ZhengHOD(logMcut=13.05, logM1=13.6, alpha=1.0, sigma=0.2),
        cosmo=FlatLambdaCDM(H0=67.66, Om0=0.3111),
        profile=NFWProfile(),
        support_occupancy_tolerance=np.inf,
    )
    result = model.galaxy_velocity_moments()
    cs, sc = result.two_halo.cs, result.two_halo.sc
    # symmetric tables: cs and sc are equal-weight mirror channels
    assert np.allclose(cs.D, sc.D, rtol=1e-12)
    assert np.allclose(cs.m10[cs.valid], sc.m10[sc.valid], rtol=1e-12)
    combined = result.two_halo.combined_cs_sc()
    assert np.allclose(combined.D, 2.0 * cs.D, rtol=1e-12)


def test_m10_infall_stays_negative_and_units_enforced():
    inputs = synthetic_inputs()
    result = unit_model(inputs).galaxy_velocity_moments()
    valid = result.total.valid
    assert np.all(result.total.m10[valid] < 0.0)
    with pytest.raises(ValueError, match="velocity_unit must be 'km/s'"):
        BinnedHaloInputs(
            binning=inputs.binning,
            n_bin=inputs.n_bin,
            tables=inputs.tables,
            coverage=inputs.coverage,
            velocity_unit="m/s",
            cumulative_n=inputs.cumulative_n,
        )


def test_asymmetric_tables_and_status_are_rejected():
    tables = synthetic_tables()
    xi_bad = tables.xi_hh.copy()
    xi_bad[0, 1, :] *= 1.5
    with pytest.raises(ValueError, match="asymmetric under bin exchange"):
        BinnedHaloPairTables(
            r=tables.r, xi_hh=xi_bad, m10=tables.m10, c20=tables.c20,
            c02=tables.c02, c30=tables.c30, c12=tables.c12, c40=tables.c40,
            c22=tables.c22, c04=tables.c04, status=tables.status,
        )
    status_bad = tables.status.copy()
    status_bad[0, 1, 0] = int(CellStatus.MISSING)
    with pytest.raises(ValueError, match="status must be exactly symmetric"):
        BinnedHaloPairTables(
            r=tables.r, xi_hh=tables.xi_hh, m10=tables.m10, c20=tables.c20,
            c02=tables.c02, c30=tables.c30, c12=tables.c12, c40=tables.c40,
            c22=tables.c22, c04=tables.c04, status=status_bad,
        )


# --------------------------------------------------------------------- #
# 4. exclusion vs unsupported cells, coverage reports
# --------------------------------------------------------------------- #

def _tables_with_cell(status_value, xi_value=np.nan, nan_moments=True):
    tables = synthetic_tables()
    xi = tables.xi_hh.copy()
    status = tables.status.copy()
    fields = {name: getattr(tables, name).copy() for name in MOMENTS}
    for a, b in ((0, 1), (1, 0)):
        status[a, b, 2] = int(status_value)
        xi[a, b, 2] = xi_value
        if nan_moments:
            for name in MOMENTS:
                fields[name][a, b, 2] = np.nan
    return BinnedHaloPairTables(r=tables.r, xi_hh=xi, status=status, **fields)


def test_physical_exclusion_zeroes_pairs_without_poisoning():
    inputs = synthetic_inputs(tables=_tables_with_cell(CellStatus.EXCLUDED, -1.0))
    baseline = synthetic_inputs()
    model = unit_model(inputs)
    reference = unit_model(baseline)
    result = model.galaxy_velocity_moments()
    assert np.all(np.isfinite(result.total.D))
    assert bool(np.all(model.r_valid))
    # the excluded ordered cell pair (0,1)+(1,0) is removed from D at ir=2
    n_bin = inputs.n_bin
    removed = 2.0 * n_bin[0] * n_bin[1] * (
        1.0 + baseline.tables.xi_hh[0, 1, 2]
    )
    expected = reference.galaxy_velocity_moments().total.D[2] - removed
    assert np.isclose(result.total.D[2], expected, rtol=1e-12)


def test_excluded_cells_must_declare_zero_pair_factor():
    with pytest.raises(ValueError, match="EXCLUDED cells must satisfy"):
        _tables_with_cell(CellStatus.EXCLUDED, xi_value=0.4)


def test_nan_inside_valid_cells_is_rejected():
    with pytest.raises(ValueError, match="NaN is only representable"):
        _tables_with_cell(CellStatus.VALID, xi_value=np.nan)


def test_missing_cells_mask_raise_and_drop_policies():
    inputs = synthetic_inputs(tables=_tables_with_cell(CellStatus.MISSING))
    # the default (since 2026-11-25) keeps the radial bin and charges the budget:
    # a bin is not lost because one cell has no value
    default = unit_model(inputs)
    assert default.unsupported_cells == "drop-with-budget"
    assert bool(np.all(default.r_valid))
    assert default.error_budget().dropped_pair_fraction[2] > 0.0
    assert default.galaxy_velocity_moments().total.valid[2]
    # mask-r (the default until then): the affected radial bin is masked and reported
    model = unit_model(inputs, unsupported_cells="mask-r")
    assert not model.r_valid[2] and bool(np.all(np.delete(model.r_valid, 2)))
    result = model.galaxy_velocity_moments()
    assert result.total.D[2] == 0.0 and not result.total.valid[2]
    assert result.supported[2] == False  # noqa: E712 - explicit numpy bool
    assert result.source == "binned"
    ingredients = model.liulu_ingredients()
    assert not ingredients.valid[2]
    # raise policy is loud and names the counts
    with pytest.raises(ValueError, match="2 MISSING, 0 TRIMMED"):
        unit_model(inputs, unsupported_cells="raise")
    # drop-with-budget keeps the bin and charges an explicit budget
    dropped = unit_model(inputs, unsupported_cells="drop-with-budget")
    assert bool(np.all(dropped.r_valid))
    budget = dropped.error_budget()
    assert budget.dropped_pair_fraction[2] > 0.0
    assert np.all(np.delete(budget.dropped_pair_fraction, 2) == 0.0)
    # the dropped fraction is an upper bound on what was actually removed
    full = unit_model(synthetic_inputs()).galaxy_velocity_moments().total.D[2]
    removed = full - dropped.galaxy_velocity_moments().total.D[2]
    assert budget.dropped_pair_fraction[2] >= removed / full - 1e-12


def test_error_budget_vanishes_for_unit_hod_and_grows_with_hod_slope():
    unit_inputs = synthetic_inputs()
    budget_unit = unit_model(unit_inputs).error_budget()
    for name in ("cc", "cs", "sc", "ss"):
        assert np.allclose(budget_unit.D_abs[name], 0.0)
    from astropy.cosmology import FlatLambdaCDM

    model = BinnedHaloModel(
        synthetic_inputs(),
        ZhengHOD(logMcut=13.05, logM1=13.6, alpha=1.1, sigma=0.2),
        cosmo=FlatLambdaCDM(H0=67.66, Om0=0.3111),
        profile=NFWProfile(),
        support_occupancy_tolerance=np.inf,
    )
    budget = model.error_budget()
    assert np.all(budget.D_abs["ss"] > 0.0)
    assert "within_cell_oscillation" in budget.assumptions


# --------------------------------------------------------------------- #
# 6. preflight failures
# --------------------------------------------------------------------- #

def test_lower_mass_support_preflight_fails_loudly():
    inputs = synthetic_inputs()
    with pytest.raises(ValueError, match="below the lower mass support"):
        BinnedHaloModel(
            inputs, ZhengHOD(logMcut=12.0, logM1=13.2, alpha=1.0, sigma=0.2)
        )


def test_radial_support_preflight_fails_when_everything_is_trimmed():
    tables = synthetic_tables()
    status = np.full(tables.status.shape, int(CellStatus.TRIMMED), dtype=np.int64)
    xi = np.full_like(tables.xi_hh, np.nan)
    fields = {name: np.full_like(getattr(tables, name), np.nan) for name in MOMENTS}
    trimmed = BinnedHaloPairTables(r=tables.r, xi_hh=xi, status=status, **fields)
    inputs = synthetic_inputs(tables=trimmed)
    with pytest.raises(ValueError, match="no supported radial bins"):
        unit_model(inputs)


def test_cumulative_consistency_and_missing_cumulative_preflights():
    inputs = synthetic_inputs()
    with pytest.raises(ValueError, match="disagree with n_bin"):
        BinnedHaloInputs(
            binning=inputs.binning,
            n_bin=inputs.n_bin * 1.05,
            tables=inputs.tables,
            coverage=inputs.coverage,
            cumulative_n=inputs.cumulative_n,
        )
    no_cumulative = BinnedHaloInputs(
        binning=inputs.binning,
        n_bin=inputs.n_bin,
        tables=inputs.tables,
        coverage=inputs.coverage,
    )
    with pytest.raises(ValueError, match="requires\n?.*cumulative_n|cumulative"):
        BinnedHaloModel(no_cumulative, UnitHOD(),
                        support_occupancy_tolerance=np.inf)
    # cell-constant is the explicit, tagged fallback
    model = BinnedHaloModel(
        no_cumulative, UnitHOD(), occupation_weighting="cell-constant",
        support_occupancy_tolerance=np.inf,
    )
    assert model.weights.method == "cell-constant"
    assert model.galaxy_velocity_moments().assumptions[
        "occupation_weighting"
    ] == "cell-constant"


# --------------------------------------------------------------------- #
# 7. coarsening sensitivity (no convergence claim)
# --------------------------------------------------------------------- #

def test_coarsening_sensitivity_is_exact_for_unit_hod():
    inputs = synthetic_inputs()
    model = unit_model(inputs)
    sensitivity = model.coarsening_sensitivity(inputs.binning.edges[::2])
    assert sensitivity.convergence_claim is False
    assert sensitivity.metadata["kind"] == "coarsening-sensitivity"
    # unit occupations: exact aggregation must leave every observable intact
    assert abs(sensitivity.deltas["n_g"][0]) < 1e-16
    fine = unit_model(inputs).galaxy_velocity_moments()
    fine_xi = unit_model(inputs).galaxy_clustering().xi_gg
    for name in ("xi_gg",) + MOMENTS:
        deltas = sensitivity.deltas[name][sensitivity.r_valid]
        reference = fine_xi if name == "xi_gg" else getattr(fine.total, name)
        scale = max(1.0, float(np.max(np.abs(reference[sensitivity.r_valid]))))
        assert np.all(np.abs(deltas) / scale < 1e-10), name


def test_coarsening_sensitivity_reports_hod_resolution_differences():
    from astropy.cosmology import FlatLambdaCDM

    inputs = synthetic_inputs()
    model = BinnedHaloModel(
        inputs,
        ZhengHOD(logMcut=13.05, logM1=13.6, alpha=1.1, sigma=0.15),
        cosmo=FlatLambdaCDM(H0=67.66, Om0=0.3111),
        profile=NFWProfile(),
        support_occupancy_tolerance=np.inf,
    )
    sensitivity = model.coarsening_sensitivity(inputs.binning.edges[::2])
    assert float(np.max(np.abs(sensitivity.deltas["xi_gg"][sensitivity.r_valid]))) > 0.0
    with pytest.raises(ValueError, match="must coincide with a fine bin edge"):
        model.coarsening_sensitivity([13.0, 13.3, 13.8])


# --------------------------------------------------------------------- #
# liulu ingredients: structure and no-streaming guarantee
# --------------------------------------------------------------------- #

def test_liulu_ingredients_are_plain_and_do_not_touch_streaming(monkeypatch):
    import annyun.streaming

    def _forbidden(*args, **kwargs):
        raise AssertionError("annyun streaming must not be used on the liulu path")

    monkeypatch.setattr(
        annyun.streaming.GalaxyStreamingModel, "__init__", _forbidden
    )
    inputs = synthetic_inputs()
    ingredients = unit_model(inputs).liulu_ingredients()
    assert ingredients.velocity_unit == "km/s"
    assert "infall" in ingredients.conventions["sign"]
    compact = ingredients.restricted()
    for name in ("r", "xi_gg") + MOMENTS:
        assert np.all(np.isfinite(compact[name])), name
    assert np.all(compact["m10"] < 0.0)
    assert ingredients.error_budget.dropped_pair_fraction.shape == ingredients.r.shape


# --------------------------------------------------------------------- #
# 9. validation gates must survive NaN outside VALID cells
# --------------------------------------------------------------------- #

def _tables_kwargs(*, asymmetric, nan_excluded_cell):
    """Synthetic table arrays, optionally asymmetric and/or NaN-on-EXCLUDED.

    The NaN pattern is the one the removed ``haloemu_bundle`` adapter
    produced: a wedge cell is declared EXCLUDED with ``xi_hh = -1`` while its
    moments stay NaN.
    """
    tables = synthetic_tables(B=3)
    fields = {name: np.array(getattr(tables, name)) for name in MOMENTS}
    xi = np.array(tables.xi_hh)
    status = np.array(tables.status)
    if asymmetric:
        fields["m10"][0, 1, :] = -9.9e3          # m10[1, 0] left untouched
    if nan_excluded_cell:
        status[2, 2, 0] = int(CellStatus.EXCLUDED)
        xi[2, 2, 0] = -1.0
        for name in MOMENTS:
            fields[name][2, 2, 0] = np.nan
    return dict(r=tables.r, xi_hh=xi, status=status, **fields)


@pytest.mark.parametrize("nan_excluded_cell", [False, True])
def test_asymmetric_moments_are_rejected_even_beside_nan_cells(nan_excluded_cell):
    """A NaN outside VALID must not disable the bin-exchange symmetry gate.

    ``np.max`` over a selection containing NaN returns NaN, and
    ``NaN > tolerance`` is False, so the comparison used to accept any
    asymmetry as soon as one EXCLUDED cell carried NaN moments.
    """
    with pytest.raises(ValueError, match="asymmetric under bin exchange"):
        BinnedHaloPairTables(
            **_tables_kwargs(asymmetric=True, nan_excluded_cell=nan_excluded_cell)
        )


def test_nan_moments_on_excluded_cells_remain_legal():
    tables = BinnedHaloPairTables(
        **_tables_kwargs(asymmetric=False, nan_excluded_cell=True)
    )
    assert np.isnan(tables.m10[2, 2, 0])
    assert tables.status[2, 2, 0] == CellStatus.EXCLUDED


def test_cumulative_n_returning_nan_is_rejected_not_skipped():
    """Same trap: a NaN made the n_bin consistency comparison silently pass."""

    class NaNCumulative(ExponentialCumulative):
        def n_greater_than(self, logM):
            values = np.array(super().n_greater_than(logM), dtype=float)
            values[-1] = np.nan
            return values

    inputs = synthetic_inputs()
    with pytest.raises(ValueError, match="non-finite"):
        BinnedHaloInputs(
            binning=inputs.binning,
            n_bin=inputs.n_bin,
            tables=inputs.tables,
            coverage=inputs.coverage,
            cumulative_n=NaNCumulative(),
        )


def test_binned_model_rejects_an_unrealizable_default_convention_hod():
    class SatellitesWithoutCentrals(HOD):
        def N_c(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 1e-3)

        def N_s(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 1.5)

    from astropy.cosmology import FlatLambdaCDM

    with pytest.raises(ValueError, match="cannot realize"):
        BinnedHaloModel(
            synthetic_inputs(),
            SatellitesWithoutCentrals(),
            cosmo=FlatLambdaCDM(H0=67.66, Om0=0.3111),
            profile=NFWProfile(),
            support_occupancy_tolerance=np.inf,
        )


def test_lambda_ss_matches_the_analytic_uniform_sphere_convolution():
    """The polar integral runs over the separation, not over mu.

    ``u(|x - r|)`` diverges as ``1/d`` whenever ``s`` approaches ``r`` and
    ``mu -> 1``, and Gauss-Legendre converges slowly through that integrable
    singularity. Taken in ``d``, and split at the kinks where the ``d`` limits
    switch branch, the same quadrature is exact for a piecewise-polynomial
    profile -- so a uniform sphere reproduces the sphere-lens volume.
    """
    from astropy.cosmology import FlatLambdaCDM

    from annyun.profiles import Profile

    radius = 1.4

    class UniformSphere(Profile):
        def c_and_R(self, logM, z, cosmo):
            size = np.asarray(logM).size
            return np.ones(size), np.full(size, radius)

        def u_r(self, r, logM, z, cosmo):
            values = np.asarray(r, dtype=float)[None, :]
            inside = (values > 0.0) & (values <= radius)
            return np.broadcast_to(
                np.where(inside, 3.0 / (4.0 * np.pi * radius**3), 0.0),
                (np.asarray(logM).size, values.shape[1]),
            ).copy()

        def u_k(self, k, logM, z, cosmo):
            x = np.asarray(k, dtype=float)[None, :] * radius
            safe = np.where(x == 0.0, 1.0, x)
            u = np.where(
                x == 0.0,
                1.0,
                3.0 * (np.sin(safe) - safe * np.cos(safe)) / safe**3,
            )
            return np.broadcast_to(u, (np.asarray(logM).size, u.shape[1])).copy()

    model = BinnedHaloModel(
        synthetic_inputs(),
        UnitHOD(),
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        profile=UniformSphere(),
        support_occupancy_tolerance=np.inf,
        one_halo_quadrature_points=16,
    )
    r = np.geomspace(0.05, 3.5, 40)
    computed = model._lambda_ss(r, np.array([13.0]), 0.25)[0]

    lens = (
        3.0
        * (4.0 * radius + r)
        * (2.0 * radius - r) ** 2
        / (64.0 * np.pi * radius**6)
    )
    analytic = np.where(r < 2.0 * radius, lens, 0.0)
    inside = analytic > 0.0
    np.testing.assert_allclose(computed[inside], analytic[inside], rtol=1e-10)
    # Compact support: exactly zero beyond 2 R_h, not merely small.
    np.testing.assert_array_equal(
        computed[~inside], np.zeros(int(np.count_nonzero(~inside)))
    )


def test_binned_and_point_grid_agree_on_the_residual_dressing():
    """Both models must dress halo moments with the same algebra.

    They used to hold two hand-written copies of the same eight formulas, kept
    in step only by a comment; this asserts the invariant that comment stood
    for.
    """
    from astropy.cosmology import FlatLambdaCDM

    from annyun.velocity_moments import HaloPairMoments, _HostCenterRawMoments

    inputs = synthetic_inputs(B=4)
    tables = inputs.tables
    sigma_c = np.array([1.0e4, 1.2e4, 1.5e4, 1.9e4])
    sigma_s = np.array([4.0e4, 4.4e4, 5.1e4, 6.0e4])

    model = BinnedHaloModel(
        inputs,
        UnitHOD(),
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        dispersions=PerBinVelocityDispersions(
            sigma_c_sq=sigma_c, sigma_s_sq=sigma_s
        ),
        support_occupancy_tolerance=np.inf,
    )
    binned_fields = model._dressed_raw_fields("cs")

    names = ("m10", "c20", "c02") + MOMENTS[3:]
    point_grid = _HostCenterRawMoments(
        HaloPairMoments(**{name: getattr(tables, name) for name in names}),
        sigma_c,
        sigma_s,
    ).fields(slice(0, tables.n_bins))

    for density, raw in zip(
        ("J10", "J20", "J02", "J30", "J12", "J40", "J22", "J04"),
        ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04"),
    ):
        np.testing.assert_allclose(
            binned_fields[density], point_grid[raw], rtol=0.0, atol=0.0
        )
