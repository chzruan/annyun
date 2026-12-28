"""The halo models with a satellite velocity dispersion that depends on the satellite's place in its halo.

Three kinds of test: the shape functions of ``annyun.radial_shape`` against direct integrals and sampled pairs; what the
shape changes in ``HaloModel`` and ``BinnedHaloModel`` and what it must leave alone, in every two-halo path; and both
models against mock galaxies drawn by ``populate_hod`` with the same scheme (``tests/radial_shape_mock.py``).
"""

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from annyun import (
    BinnedCoverage,
    BinnedHaloInputs,
    BinnedHaloModel,
    BinnedHaloPairTables,
    CallableHaloPairMoments,
    CellStatus,
    HaloModel,
    MassBinning,
    NFWProfile,
    PerBinVelocityDispersions,
    ZhengHOD,
)
from annyun import radial_shape
from annyun._nfw_sampler import sample_nfw_radius
from annyun.hod import HOD
from annyun.jeans import jeans_shape_sq
from annyun.populate import populate_hod
from annyun.profiles import Profile
from annyun.radial_shape import (
    jeans_shape_fourth_moment,
    one_halo_shape_moments,
    profile_shape_moments,
    radial_shape_of,
)
from annyun.velocity import HaloDispersionVelocityBias

from . import radial_shape_mock as mock

COSMO = FlatLambdaCDM(H0=67.74, Om0=0.3089)
Z = 0.25
LOWER = ("D", "J10", "J20", "J02", "J30", "J12")
FOURTH = ("J40", "J22", "J04")
SHAPE_FIELDS = ("central_satellite", "satellite_mean", "satellite_square", "satellite_product")


@pytest.fixture(autouse=True)
def _fresh_shape_cache():
    """The kept shape moments are found by the values of their arguments: a test that swaps the table must not meet
    the results of another one."""
    radial_shape._MOMENTS_CACHE.clear()
    yield
    radial_shape._MOMENTS_CACHE.clear()


class FixedConcentrationNFW(NFWProfile):
    """An NFW profile with one concentration for every mass: ``<S^4>`` is then one number."""

    def __init__(self, concentration, **kwargs):
        super().__init__(**kwargs)
        self.fixed_concentration = float(concentration)

    def host_c_and_R(self, logM, z, cosmo):
        _, radius = super().host_c_and_R(logM, z, cosmo)
        return np.full(radius.shape, self.fixed_concentration), radius


def _constant(value):
    return lambda r, mass1, mass2: value + np.zeros_like(r + mass1 + mass2)


def _halo_moments(values):
    return CallableHaloPairMoments(**{name: _constant(value) for name, value in values.items()})


HALO_VALUES = dict(m10=-60.0, c20=220.0**2, c02=180.0**2, c30=-2.0e5, c12=-8.0e4,
                   c40=3.3 * 220.0**4, c22=1.1 * 220.0**2 * 180.0**2, c04=3.2 * 180.0**4)


def _scheme(shape, sigma=None, **kwargs):
    median = mock.median_dispersion if sigma is None else (lambda log_mass: sigma + 0.0 * np.asarray(log_mass))
    kwargs.setdefault("alpha_c", 0.3)
    kwargs.setdefault("alpha_s", 0.9)
    return HaloDispersionVelocityBias(sigma_median=median, radial_shape=shape, **kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# the shape functions
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("eta", [1.0, 0.5, 2.0])
def test_tabulated_shape_is_the_jeans_shape_with_unit_mean(eta):
    table = radial_shape._jeans_table(eta)
    x = np.geomspace(1.0e-6, 1.0, 2001)
    for c in (3.0, 6.0, 12.0):
        a = eta * c
        tabulated = table.norm(a) * table.g(a * x)
        np.testing.assert_allclose(tabulated, jeans_shape_sq(x, c, eta), rtol=1e-6)
        # mean over the satellites, by a direct integral of the shape annyun.jeans returns
        weight = x**3 / (x * (1.0 + a * x) ** 2)                # x^2 u(x) dx = x^3 u dln x
        direct = lambda power: (np.trapezoid(jeans_shape_sq(x, c, eta) ** power * weight, np.log(x))      # noqa: E731
                                / np.trapezoid(weight, np.log(x)))
        assert direct(1) == pytest.approx(1.0, abs=2e-5)
        assert float(jeans_shape_fourth_moment(c, eta)) == pytest.approx(direct(2), rel=2e-5)


def test_fourth_moment_of_the_shape_is_a_few_per_cent_above_one():
    c = np.array([4.0, 6.0, 8.0, 10.0, 12.0, 15.0])
    fourth = jeans_shape_fourth_moment(c)
    assert np.all(np.diff(fourth) > 0.0)                         # more concentrated haloes have a steeper shape
    np.testing.assert_allclose(fourth[[0, -1]], [1.011, 1.084], atol=1e-3)       # the 1.01 to 1.08 quoted in Paper II
    assert np.all(jeans_shape_fourth_moment(c, 0.5) > fourth)    # less concentrated satellites: larger
    with pytest.raises(ValueError, match="positive and finite"):
        jeans_shape_fourth_moment(-1.0)
    with pytest.raises(ValueError, match="satellite concentrations must lie between"):
        jeans_shape_fourth_moment(0.01)
    with pytest.raises(ValueError, match="radial_shape must be one of"):
        radial_shape._table("isothermal", 1.0)


@pytest.mark.parametrize("eta", [1.0, 0.5])
def test_satellite_pair_moments_against_sampled_pairs(eta):
    """Two satellites drawn from the profile: the shape at their places against the moments at their separation."""
    c_halo, radius = 7.0, 1.3
    rng = np.random.default_rng(11)
    n = 400_000

    def draw():
        distance = sample_nfw_radius(rng.uniform(size=n), np.full(n, eta * c_halo), np.full(n, radius))
        direction = rng.normal(size=(n, 3))
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        return distance, distance[:, None] * direction

    (d1, x1), (d2, x2) = draw(), draw()
    separation = np.linalg.norm(x2 - x1, axis=1)
    s1 = jeans_shape_sq(np.clip(d1 / radius, 1e-6, 1.0), c_halo, eta)
    s2 = jeans_shape_sq(np.clip(d2 / radius, 1e-6, 1.0), c_halo, eta)
    grid = np.geomspace(0.5 * separation.min(), 2.0 * radius, 400)
    moments = one_halo_shape_moments(grid, radius=[radius], concentration=[eta * c_halo], eta=eta)
    edges = np.geomspace(0.06 * radius, 1.999 * radius, 13)
    which = np.digitize(separation, edges) - 1
    for sampled, name in ((s1, "satellite_mean"), (s1**2, "satellite_square"), (s1 * s2, "satellite_product")):
        expected = np.interp(np.log(separation), np.log(grid), getattr(moments, name)[0])
        difference = sampled - expected
        for index in range(edges.size - 1):
            use = which == index
            assert use.sum() > 300
            error = difference[use].std() / np.sqrt(use.sum())
            assert abs(difference[use].mean()) < 4.5 * error
    # the shape varies enough over these separations for the comparison to mean something
    assert np.ptp(moments.satellite_mean[0][grid < 1.9 * radius]) > 0.3


def test_shape_moments_limits_symmetry_and_convergence():
    r = np.geomspace(0.02, 4.0, 40)
    radius = np.array([0.6, 1.1, 1.7])
    concentration = np.array([9.0, 6.0, 4.0])
    moments = one_halo_shape_moments(r, radius=radius, concentration=concentration)
    t = r[None, :] / radius[:, None]
    # central-satellite pairs read the shape at their separation; beyond the halo the filler is the value at its edge
    inside = np.clip(t, 1e-6, 1.0)
    np.testing.assert_allclose(moments.central_satellite, jeans_shape_sq(inside, concentration[:, None]), rtol=1e-6)
    # no satellite pairs beyond twice the halo radius: the filler is one
    for name in SHAPE_FIELDS[1:]:
        np.testing.assert_array_equal(getattr(moments, name)[t >= 2.0], 1.0)
    # Cauchy-Schwarz and Jensen: <S1^2 S2^2> <= <S^4> and <S^2>^2 <= <S^4> over the pairs
    assert np.all(moments.satellite_product <= moments.satellite_square * (1 + 1e-9))
    assert np.all(moments.satellite_mean**2 <= moments.satellite_square * (1 + 1e-9))
    # more points per panel change nothing visible
    finer = one_halo_shape_moments(r, radius=radius, concentration=concentration, quadrature_points=160)
    for name in SHAPE_FIELDS[1:]:
        np.testing.assert_allclose(getattr(moments, name), getattr(finer, name), rtol=1e-5)
    # the results are kept by the values of the arguments, and cannot be changed in place
    assert one_halo_shape_moments(r.copy(), radius=radius.copy(), concentration=concentration.copy()) is moments
    assert one_halo_shape_moments(r, radius=radius, concentration=concentration, quadrature_points=160) is finer
    with pytest.raises(ValueError, match="read-only"):
        moments.satellite_mean[0, 0] = 2.0
    with pytest.raises(ValueError, match="positive finite"):
        one_halo_shape_moments([0.0, 1.0], radius=radius, concentration=concentration)
    with pytest.raises(ValueError, match="one length"):
        one_halo_shape_moments(r, radius=radius, concentration=concentration[:2])
    with pytest.raises(ValueError, match="at least 4"):
        one_halo_shape_moments(r, radius=radius, concentration=concentration, quadrature_points=2)


def test_a_flat_shape_has_unit_moments():
    y = np.geomspace(1e-7, 1e4, 4001)
    flat = radial_shape._ShapeTable(y, np.ones_like(y))
    r = np.geomspace(0.02, 4.0, 30)
    moments = one_halo_shape_moments(r, radius=[0.8, 1.5], concentration=[8.0, 4.5], _shape_table=flat)
    for name in SHAPE_FIELDS:
        np.testing.assert_allclose(getattr(moments, name), 1.0, rtol=1e-9)
    np.testing.assert_allclose(moments.halo_fourth_moment, 1.0, rtol=1e-9)
    variance, variance_sq = moments.pair_variance_moments("ss", [4.0, 9.0], [25.0, 36.0])
    np.testing.assert_allclose(variance, np.array([[50.0], [72.0]]) * np.ones(r.size), rtol=1e-9)
    np.testing.assert_allclose(variance_sq, variance**2, rtol=1e-9)
    variance, variance_sq = moments.pair_variance_moments("cs", [4.0, 9.0], [25.0, 36.0])
    np.testing.assert_allclose(variance, np.array([[29.0], [45.0]]) * np.ones(r.size), rtol=1e-9)
    np.testing.assert_allclose(moments.satellite_fourth_excess([25.0, 36.0]), 0.0, atol=1e-6)
    with pytest.raises(ValueError, match="one-halo channel"):
        moments.pair_variance_moments("cc", [4.0, 9.0], [25.0, 36.0])


def test_which_schemes_declare_a_shape():
    assert radial_shape_of(object()) is None
    assert radial_shape_of(_scheme(None)) is None
    assert radial_shape_of(_scheme("jeans")) == "jeans"
    assert radial_shape_of(PerBinVelocityDispersions([1.0], [2.0], radial_shape="jeans")) == "jeans"

    class Other:
        radial_shape = "isothermal"

    with pytest.raises(ValueError, match="radial_shape must be None or one of"):
        radial_shape_of(Other())
    with pytest.raises(ValueError, match='None or "jeans"'):
        PerBinVelocityDispersions([1.0], [2.0], radial_shape="isothermal")


# ---------------------------------------------------------------------------------------------------------------------
# HaloModel
# ---------------------------------------------------------------------------------------------------------------------

def _point_model(profile, *, fourier=False):
    # the convolved two-halo geometry costs a quadrature per pair of masses and separation: a small grid for it
    logM = np.linspace(13.0, 14.6, 4 if fourier else 9)
    r = np.geomspace(0.3, 30.0, 10) if fourier else np.geomspace(0.05, 30.0, 40)
    mass_factor = 1.0 + 0.25 * (logM - 13.0)

    def xi_on(grid):
        return mass_factor[:, None, None] * mass_factor[None, :, None] * ((grid / 6.0) ** -1.6)[None, None, :] * (
            grid[None, None, :] > 2.5)

    kwargs = {}
    if fourier:
        transform_r = np.geomspace(1e-3, 300.0, 512)
        kwargs = dict(transform_r=transform_r, transform_xi_hh=xi_on(transform_r), two_halo_profile="fourier")
    return HaloModel(cosmo=COSMO, z=Z, logM=logM, dn_dlogM=2.0e-4 * 10.0 ** (-1.2 * (logM - 13.0)), r=r,
                     xi_hh=xi_on(r), profile=profile, **kwargs)


POINT_HOD = ZhengHOD(logMcut=12.9, logM1=13.6, alpha=1.0, sigma=0.3, kappa=1.0)


@pytest.mark.parametrize("geometry", ["host_center", "convolved_fourth_order"])
def test_point_model_what_the_shape_changes_and_what_it_leaves(geometry):
    c, sigma = 9.0, 400.0
    profile = FixedConcentrationNFW(c)
    model = _point_model(profile, fourier=geometry != "host_center")
    flat = model.galaxy_velocity_moments(POINT_HOD, _halo_moments(HALO_VALUES), _scheme(None, sigma),
                                         profile_geometry=geometry)
    shaped = model.galaxy_velocity_moments(POINT_HOD, _halo_moments(HALO_VALUES), _scheme("jeans", sigma),
                                           profile_geometry=geometry)
    assert shaped.assumptions["satellite_radial_shape"] == "jeans"
    assert "satellite_radial_shape" not in flat.assumptions
    excess = (0.9 * sigma) ** 4 * (float(jeans_shape_fourth_moment(c)) - 1.0)
    assert excess > 0.03 * (0.9 * sigma) ** 4
    for name, satellites in (("cc", 0), ("cs", 1), ("sc", 1), ("ss", 2)):
        a, b = flat.two_halo.channel(name), shaped.two_halo.channel(name)
        # pairs in two haloes: pair counts and the moments up to third order are those without the shape
        for field in LOWER:
            np.testing.assert_array_equal(getattr(b, field), getattr(a, field))
        # fourth moments: each satellite adds (<S^4> - 1) sigma_s^4, an isotropic term, whatever the geometry
        np.testing.assert_allclose(b.J22 - a.J22, satellites * excess * a.D, rtol=1e-9, atol=1e-12 * np.max(a.J22))
        np.testing.assert_allclose(b.J40 - a.J40, 3.0 * satellites * excess * a.D, rtol=1e-9, atol=1e-12 * np.max(a.J40))
        np.testing.assert_allclose(b.J04 - a.J04, 3.0 * satellites * excess * a.D, rtol=1e-9, atol=1e-12 * np.max(a.J04))
    for name in ("cs", "sc", "ss"):
        a, b = flat.one_halo.channel(name), shaped.one_halo.channel(name)
        np.testing.assert_array_equal(b.D, a.D)                  # the shape moves no galaxy
        np.testing.assert_array_equal(b.J10, 0.0)
        np.testing.assert_array_equal(b.J30, 0.0)
        np.testing.assert_array_equal(b.J12, 0.0)
        np.testing.assert_array_equal(b.J02, b.J20)              # isotropic residuals
        np.testing.assert_array_equal(b.J40, 3.0 * b.J22)
        np.testing.assert_array_equal(b.J04, 3.0 * b.J22)
        assert not np.allclose(b.J20, a.J20, rtol=1e-3)
    assert np.all(np.isfinite(shaped.total.c40[shaped.total.valid]))


def test_point_model_one_halo_moments_of_one_mass():
    """With one variance and one concentration for every mass the one-halo sums can be written down by hand."""
    c, sigma = 6.0, 350.0
    model = _point_model(FixedConcentrationNFW(c))
    scheme = _scheme("jeans", sigma, alpha_c=0.2, alpha_s=0.8)
    result = model.galaxy_velocity_moments(POINT_HOD, _halo_moments(HALO_VALUES), scheme)
    moments = profile_shape_moments("jeans", model.profile, r=model.r, logM=model.logM, z=Z, cosmo=COSMO)
    kernels = model._galaxy_pair_kernels(POINT_HOD).one_halo
    var_c, var_s = (0.2 * sigma) ** 2, (0.8 * sigma) ** 2
    cs = var_c + var_s * moments.central_satellite
    np.testing.assert_allclose(result.one_halo.cs.J20, np.trapezoid(kernels.cs.mass_weight * cs, model.logM, axis=0),
                               rtol=1e-12)
    np.testing.assert_allclose(result.one_halo.cs.J22, np.trapezoid(kernels.cs.mass_weight * cs**2, model.logM, axis=0),
                               rtol=1e-12)
    ss = 2.0 * var_s * moments.satellite_mean
    ss_sq = var_s**2 * (2.0 * moments.satellite_square + 2.0 * moments.satellite_product)
    np.testing.assert_allclose(result.one_halo.ss.J20, np.trapezoid(kernels.ss.mass_weight * ss, model.logM, axis=0),
                               rtol=1e-12)
    np.testing.assert_allclose(result.one_halo.ss.J22, np.trapezoid(kernels.ss.mass_weight * ss_sq, model.logM, axis=0),
                               rtol=1e-12)
    # the Jeans dispersion peaks near the scale radius and falls towards the edge: pairs of a central with a satellite
    # well inside the halo are hotter than the halo average, those near the edge colder
    assert np.all(result.one_halo.cs.m20[model.r < 0.1] > var_c + 1.1 * var_s)
    outer = (model.r > 1.2) & (model.r < 1.7) & result.one_halo.cs.valid
    assert outer.sum() >= 2 and np.all(result.one_halo.cs.m20[outer] < var_c + 0.8 * var_s)
    # a second-order halo provider works too, and the shape still acts on the one-halo second moments
    second = model.galaxy_velocity_moments(
        POINT_HOD, _halo_moments({k: HALO_VALUES[k] for k in ("m10", "c20", "c02")}), scheme)
    np.testing.assert_array_equal(second.one_halo.cs.J20, result.one_halo.cs.J20)
    assert second.one_halo.cs.J40 is None


@pytest.mark.parametrize("geometry", ["host_center", "convolved_fourth_order"])
def test_point_model_with_a_flat_shape_is_the_model_without_one(monkeypatch, geometry):
    y = np.geomspace(1e-7, 1e4, 4001)
    monkeypatch.setattr(radial_shape, "_jeans_table", lambda eta: radial_shape._ShapeTable(y, np.ones_like(y)))
    model = _point_model(NFWProfile("duffy08", "200m"), fourier=geometry != "host_center")
    flat = model.galaxy_velocity_moments(POINT_HOD, _halo_moments(HALO_VALUES), _scheme(None), profile_geometry=geometry)
    shaped = model.galaxy_velocity_moments(POINT_HOD, _halo_moments(HALO_VALUES), _scheme("jeans"),
                                           profile_geometry=geometry)
    for term in ("one_halo", "two_halo", "channels"):
        for name in ("cc", "cs", "sc", "ss"):
            a, b = getattr(flat, term).channel(name), getattr(shaped, term).channel(name)
            for field in LOWER + FOURTH:
                np.testing.assert_allclose(getattr(b, field), getattr(a, field), rtol=1e-9,
                                           atol=1e-9 * np.max(np.abs(getattr(a, field))))


def test_models_refuse_what_they_cannot_describe():
    class Gaussian(Profile):
        def c_and_R(self, logM, z, cosmo):
            return np.full(np.size(logM), 5.0), np.full(np.size(logM), 1.0)

        def u_r(self, r, logM, z, cosmo):
            values = (2.0 * np.pi * 0.09) ** -1.5 * np.exp(-0.5 * (np.asarray(r) / 0.3) ** 2)
            return np.broadcast_to(values, (np.size(logM), np.size(r))).copy()

        def u_k(self, k, logM, z, cosmo):
            return np.broadcast_to(np.exp(-0.5 * (np.asarray(k) * 0.3) ** 2), (np.size(logM), np.size(k))).copy()

    class OtherShape(HaloDispersionVelocityBias):
        pass

    other = OtherShape(sigma_median=mock.median_dispersion)
    object.__setattr__(other, "radial_shape", "isothermal")
    # a profile that is not NFW: the Jeans shape and its unit mean are not those of its satellites
    model = _point_model(Gaussian())
    model.galaxy_velocity_moments(POINT_HOD, _halo_moments(HALO_VALUES), _scheme(None))
    with pytest.raises(NotImplementedError, match="needs an annyun.NFWProfile, not Gaussian"):
        model.galaxy_velocity_moments(POINT_HOD, _halo_moments(HALO_VALUES), _scheme("jeans"))
    # a shape the models do not know is an error, not a shape that is left out
    with pytest.raises(ValueError, match="radial_shape must be None or one of"):
        _point_model(NFWProfile()).galaxy_velocity_moments(POINT_HOD, _halo_moments(HALO_VALUES), other)
    inputs = _binned_inputs(HALO_VALUES)
    with pytest.raises(ValueError, match="radial_shape must be None or one of"):
        BinnedHaloModel(inputs, POINT_HOD, cosmo=COSMO, profile=NFWProfile(), dispersions=other,
                        support_occupancy_tolerance=np.inf)
    with pytest.raises(NotImplementedError, match="needs an annyun.NFWProfile, not Gaussian"):
        BinnedHaloModel(inputs, POINT_HOD, cosmo=COSMO, profile=Gaussian(), dispersions=_scheme("jeans"),
                        support_occupancy_tolerance=np.inf)


# ---------------------------------------------------------------------------------------------------------------------
# BinnedHaloModel
# ---------------------------------------------------------------------------------------------------------------------

class CentralsOnly(HOD):
    def N_c(self, logM):
        return np.ones_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))


class FlatCumulative:
    """``n(> log10 M)`` of haloes spread evenly in ``log10 M`` between two masses."""

    def __init__(self, density, lo, hi):
        self.total, self.lo, self.hi = float(density), float(lo), float(hi)

    def n_greater_than(self, logM):
        return self.total * (self.hi - np.asarray(logM, dtype=float)) / (self.hi - self.lo)

    def density(self, logM):
        return np.full(np.shape(logM), self.total / (self.hi - self.lo))


def _binned_inputs(values, *, r=None, lo=13.0, hi=14.6, n_bins=4, density=3.0e-4, xi=None):
    r = np.geomspace(0.05, 60.0, 36) if r is None else np.asarray(r, dtype=float)
    edges = np.linspace(lo, hi, n_bins + 1)
    cumulative = FlatCumulative(density, lo, hi)
    n_edges = cumulative.n_greater_than(edges)
    shape = (n_bins, n_bins, r.size)
    xi_hh = np.zeros(shape) if xi is None else np.broadcast_to(xi(r), shape).copy()
    tables = BinnedHaloPairTables(
        r=r, xi_hh=xi_hh, status=np.full(shape, int(CellStatus.VALID), dtype=np.int64),
        **{name: np.full(shape, float(value)) for name, value in values.items()})
    return BinnedHaloInputs(
        binning=MassBinning(edges=edges, mass_convention="test"), n_bin=n_edges[:-1] - n_edges[1:], tables=tables,
        coverage=BinnedCoverage(logM_min=lo, logM_max=hi, r_min=float(r[0]), r_max=float(r[-1]), gravity="LCDM",
                                redshift=Z),
        cumulative_n=cumulative)


def _binned_model(inputs, dispersions, *, profile=None, geometry="host_center", **kwargs):
    kwargs.setdefault("quadrature_points", 12)
    kwargs.setdefault("one_halo_quadrature_points", 32)
    return BinnedHaloModel(inputs, POINT_HOD, cosmo=COSMO, profile=NFWProfile() if profile is None else profile,
                           dispersions=dispersions, support_occupancy_tolerance=np.inf, profile_geometry=geometry,
                           offset_grid=(1e-4, 50.0, 512), **kwargs)


@pytest.mark.parametrize("geometry,method", [("host_center", "operator"), ("convolved_fourth_order", "operator"),
                                             ("convolved_fourth_order", "lattice")])
def test_binned_model_what_the_shape_changes_and_what_it_leaves(geometry, method):
    c, sigma = 9.0, 400.0
    profile = FixedConcentrationNFW(c)
    inputs = _binned_inputs(HALO_VALUES, xi=lambda r: (r / 6.0) ** -1.6)
    kwargs = dict(profile=profile, geometry=geometry, geometry_method=method)
    flat = _binned_model(inputs, _scheme(None, sigma), **kwargs).galaxy_velocity_moments()
    shaped = _binned_model(inputs, _scheme("jeans", sigma), **kwargs).galaxy_velocity_moments()
    assert shaped.assumptions["satellite_radial_shape"] == "jeans"
    assert "satellite_radial_shape" not in flat.assumptions
    excess = (0.9 * sigma) ** 4 * (float(jeans_shape_fourth_moment(c)) - 1.0)
    for name, satellites in (("cc", 0), ("cs", 1), ("sc", 1), ("ss", 2)):
        a, b = flat.two_halo.channel(name), shaped.two_halo.channel(name)
        for field in LOWER:
            np.testing.assert_array_equal(getattr(b, field), getattr(a, field))
        np.testing.assert_allclose(b.J22 - a.J22, satellites * excess * a.D, rtol=1e-9, atol=1e-11 * np.max(a.J22))
        np.testing.assert_allclose(b.J40 - a.J40, 3.0 * satellites * excess * a.D, rtol=1e-9, atol=1e-11 * np.max(a.J40))
        np.testing.assert_allclose(b.J04 - a.J04, 3.0 * satellites * excess * a.D, rtol=1e-9, atol=1e-11 * np.max(a.J04))
    for name in ("cs", "sc", "ss"):
        a, b = flat.one_halo.channel(name), shaped.one_halo.channel(name)
        np.testing.assert_array_equal(b.D, a.D)
        np.testing.assert_array_equal(b.J02, b.J20)
        np.testing.assert_array_equal(b.J40, 3.0 * b.J22)
        assert not np.allclose(b.J20, a.J20, rtol=1e-3)
    # pair counts, and so xi_gg, do not know about the velocities
    np.testing.assert_array_equal(shaped.total.D, flat.total.D)


def test_binned_model_per_bin_variances_carry_the_shape():
    """One variance per bin with the shape: the same numbers as the scheme evaluated on the mass axis, when that
    scheme has one dispersion for every mass."""
    sigma = 380.0
    inputs = _binned_inputs(HALO_VALUES)
    n_bins = inputs.binning.n_bins
    per_bin = PerBinVelocityDispersions(sigma_c_sq=np.full(n_bins, (0.3 * sigma) ** 2),
                                        sigma_s_sq=np.full(n_bins, (0.9 * sigma) ** 2), radial_shape="jeans")
    a = _binned_model(inputs, per_bin).galaxy_velocity_moments()
    b = _binned_model(inputs, _scheme("jeans", sigma)).galaxy_velocity_moments()
    plain = _binned_model(inputs, PerBinVelocityDispersions(sigma_c_sq=per_bin.sigma_c_sq, sigma_s_sq=per_bin.sigma_s_sq)
                          ).galaxy_velocity_moments()
    for term in ("one_halo", "two_halo"):
        for name in ("cs", "sc", "ss"):
            x, y, z = (getattr(result, term).channel(name) for result in (a, b, plain))
            for field in LOWER + FOURTH:
                np.testing.assert_allclose(getattr(x, field), getattr(y, field), rtol=1e-10,
                                           atol=1e-12 * np.max(np.abs(getattr(y, field))))
            assert not np.allclose(x.J40, z.J40, rtol=1e-4)
    # the fourth-moment factor of each bin is that of its haloes, weighted with their satellites
    model = _binned_model(inputs, per_bin)
    nodes = model._nodes.reshape(n_bins, -1)
    weight = (model._node_weights * model._node_density).reshape(n_bins, -1) * POINT_HOD.N_s(nodes)
    fourth = jeans_shape_fourth_moment(NFWProfile().c_and_R(nodes.ravel(), Z, COSMO)[0]).reshape(n_bins, -1)
    expected = per_bin.sigma_s_sq**2 * (np.sum(weight * fourth, axis=1) / np.sum(weight, axis=1) - 1.0)
    np.testing.assert_allclose(model._satellite_fourth_excess(), expected, rtol=1e-12)
    # a model of centrals only has nothing for the shape to act on
    centrals = BinnedHaloModel(inputs, CentralsOnly(), dispersions=per_bin, support_occupancy_tolerance=np.inf)
    assert centrals._satellite_fourth_excess() is None
    assert np.all(np.isfinite(centrals.galaxy_velocity_moments().total.c40[centrals.r_valid]))


def test_binned_model_with_a_flat_shape_is_the_model_without_one(monkeypatch):
    y = np.geomspace(1e-7, 1e4, 4001)
    monkeypatch.setattr(radial_shape, "_jeans_table", lambda eta: radial_shape._ShapeTable(y, np.ones_like(y)))
    inputs = _binned_inputs(HALO_VALUES, xi=lambda r: (r / 6.0) ** -1.6)
    for geometry in ("host_center", "convolved_fourth_order"):
        kwargs = dict(geometry=geometry, profile=FixedConcentrationNFW(9.0))
        flat = _binned_model(inputs, _scheme(None), **kwargs).galaxy_velocity_moments()
        shaped = _binned_model(inputs, _scheme("jeans"), **kwargs).galaxy_velocity_moments()
        for term in ("one_halo", "two_halo", "channels"):
            for name in ("cc", "cs", "sc", "ss"):
                a, b = getattr(flat, term).channel(name), getattr(shaped, term).channel(name)
                for field in LOWER + FOURTH:
                    np.testing.assert_allclose(getattr(b, field), getattr(a, field), rtol=1e-9,
                                               atol=1e-9 * np.max(np.abs(getattr(a, field))))


def test_binned_and_point_models_agree_on_the_one_halo_moments_with_the_shape():
    """Two routes to the same sums: nodes in mass bins with direct convolutions, and a mass grid with Fourier ones."""
    lo, hi, density = 13.2, 14.8, 2.0e-4
    r = np.geomspace(0.02, 80.0, 120)
    inputs = _binned_inputs({name: 0.0 if name in ("m10", "c30", "c12") else value
                             for name, value in HALO_VALUES.items()}, r=r, lo=lo, hi=hi, n_bins=8, density=density)
    hod = ZhengHOD(logMcut=12.5, logM1=13.7, alpha=1.0, sigma=0.3, kappa=1.0)
    scheme = _scheme("jeans")
    binned = BinnedHaloModel(inputs, hod, cosmo=COSMO, profile=NFWProfile(), dispersions=scheme,
                             support_occupancy_tolerance=np.inf, quadrature_points=16).galaxy_velocity_moments()
    logM = np.linspace(lo, hi, 97)
    point = HaloModel(cosmo=COSMO, z=Z, logM=logM, dn_dlogM=np.full(logM.size, density / (hi - lo)), r=r,
                      xi_hh=np.zeros((logM.size, logM.size, r.size)), profile=NFWProfile()
                      ).galaxy_velocity_moments(hod, _halo_moments(HALO_VALUES), scheme)
    use = (r > 0.05) & (r < 1.0)
    for name in ("cs", "ss"):
        a, b = binned.one_halo.channel(name), point.one_halo.channel(name)
        np.testing.assert_allclose(b.m20[use], a.m20[use], rtol=4e-3)
        np.testing.assert_allclose(b.m40[use], a.m40[use], rtol=8e-3)


# ---------------------------------------------------------------------------------------------------------------------
# against mock galaxies drawn with the same scheme
# ---------------------------------------------------------------------------------------------------------------------

MOCK = dict(n_halo=60_000, box=1024.0, lo=13.2, hi=14.8, bulk_sigma=300.0)
MOCK_HOD = ZhengHOD(logMcut=12.5, logM1=13.7, alpha=1.0, sigma=0.3, kappa=1.0)
R_EDGES = np.geomspace(0.05, 2.2, 11)
EVEN = ("m20", "m02", "m40", "m22", "m04")
ODD = ("m10", "m30", "m12")


def _mock_halos(n_halo=None):
    return mock.uncorrelated_halos(MOCK["n_halo"] if n_halo is None else n_halo, MOCK["box"], 1, MOCK["lo"],
                                   MOCK["hi"], MOCK["bulk_sigma"])


def _mock(scheme, profile, seed=2, n_halo=None):
    halos = _mock_halos(n_halo)
    return populate_hod(halos, MOCK_HOD, profile, COSMO, z=Z, box_size=MOCK["box"], rng=np.random.default_rng(seed),
                        velocity_dispersions=scheme)


def _mock_point_model(profile):
    logM = np.linspace(MOCK["lo"], MOCK["hi"], 81)
    r = np.geomspace(0.01, 80.0, 256)
    density = MOCK["n_halo"] / MOCK["box"] ** 3 / (MOCK["hi"] - MOCK["lo"])
    return HaloModel(cosmo=COSMO, z=Z, logM=logM, dn_dlogM=np.full(logM.size, density), r=r,
                     xi_hh=np.zeros((logM.size, logM.size, r.size)), profile=profile)


def _mock_binned_model(profile, dispersions):
    inputs = _binned_inputs(mock.halo_pair_moments(MOCK["bulk_sigma"]), r=np.geomspace(0.03, 3.0, 60), lo=MOCK["lo"],
                            hi=MOCK["hi"], n_bins=8, density=MOCK["n_halo"] / MOCK["box"] ** 3)
    return BinnedHaloModel(inputs, MOCK_HOD, cosmo=COSMO, profile=profile, dispersions=dispersions,
                           support_occupancy_tolerance=np.inf, quadrature_points=24, one_halo_quadrature_points=32)


def _compare(galaxies, right, wrong):
    """Pulls of the mock's one-halo moments against two models, per pair type and moment, in separation bins."""
    out = {}
    for pair in ("cs", "ss"):
        first, second = mock.one_halo_pairs(galaxies, pair)
        values, errors, counts = mock.measure_moments(galaxies, first, second, MOCK["box"], R_EDGES)
        assert counts.min() > 100
        expected = mock.bin_average(right.one_halo.channel(pair), R_EDGES)
        other = mock.bin_average(wrong.one_halo.channel(pair), R_EDGES)
        for name in EVEN:
            out[pair, name] = ((values[name] - expected[name]) / errors[name],
                               (values[name] - other[name]) / errors[name])
        for name in ODD:
            assert np.all(np.abs(values[name]) < 4.5 * errors[name])       # no mean, no skewness inside one halo
    return out


def _assert_right_and_not_wrong(pulls):
    for (pair, name), (right, wrong) in pulls.items():
        assert np.max(np.abs(right)) < 4.5, (pair, name, right)
        assert np.mean(right**2) < 3.0, (pair, name, right)
        # the other scheme is far from these galaxies: the comparison can tell the two apart
        assert np.mean(wrong**2) > 15.0, (pair, name, wrong)


@pytest.mark.parametrize("eta", [1.0, 0.5])
def test_point_model_against_mock_galaxies_with_the_shape(eta):
    """One-halo central-satellite and satellite-satellite second and fourth moments against separation."""
    profile = NFWProfile("duffy08", "200m", concentration_bias=eta)
    galaxies = _mock(_scheme("jeans"), profile)
    model = _mock_point_model(profile)
    halo = _halo_moments(mock.halo_pair_moments(MOCK["bulk_sigma"]))
    shaped = model.galaxy_velocity_moments(MOCK_HOD, halo, _scheme("jeans"))
    flat = model.galaxy_velocity_moments(MOCK_HOD, halo, _scheme(None))
    _assert_right_and_not_wrong(_compare(galaxies, shaped, flat))


def test_point_model_against_mock_galaxies_without_the_shape():
    """The limit S = 1: the same comparison for galaxies drawn without the shape, which the shape then fails."""
    profile = NFWProfile("duffy08", "200m")
    galaxies = _mock(_scheme(None), profile)
    model = _mock_point_model(profile)
    halo = _halo_moments(mock.halo_pair_moments(MOCK["bulk_sigma"]))
    flat = model.galaxy_velocity_moments(MOCK_HOD, halo, _scheme(None))
    shaped = model.galaxy_velocity_moments(MOCK_HOD, halo, _scheme("jeans"))
    _assert_right_and_not_wrong(_compare(galaxies, flat, shaped))


def test_binned_model_against_mock_galaxies_with_the_shape():
    profile = NFWProfile("duffy08", "200m")
    galaxies = _mock(_scheme("jeans"), profile)
    shaped = _mock_binned_model(profile, _scheme("jeans")).galaxy_velocity_moments()
    flat = _mock_binned_model(profile, _scheme(None)).galaxy_velocity_moments()
    _assert_right_and_not_wrong(_compare(galaxies, shaped, flat))


def test_binned_model_with_per_bin_variances_against_mock_galaxies():
    """Every halo with the same dispersion, so that one variance per mass bin describes the galaxies exactly."""
    sigma = 420.0
    profile = NFWProfile("duffy08", "200m")
    galaxies = _mock(_scheme("jeans", sigma), profile)
    variances = dict(sigma_c_sq=np.full(8, (0.3 * sigma) ** 2), sigma_s_sq=np.full(8, (0.9 * sigma) ** 2))
    shaped = _mock_binned_model(profile, PerBinVelocityDispersions(radial_shape="jeans", **variances))
    flat = _mock_binned_model(profile, PerBinVelocityDispersions(**variances))
    _assert_right_and_not_wrong(_compare(galaxies, shaped.galaxy_velocity_moments(), flat.galaxy_velocity_moments()))


def test_mock_satellites_have_the_fourth_moment_the_two_halo_terms_use():
    """A satellite's own velocity over its halo's satellites: variance sigma_s^2, fourth moment 3 sigma_s^4 <S^4>."""
    profile = NFWProfile("duffy08", "200m", concentration_bias=0.5)
    galaxies = _mock(_scheme("jeans", alpha_s=0.8), profile, n_halo=240_000)
    halos = _mock_halos(240_000)
    satellite = galaxies["gtype"] == 1
    host = galaxies["host_idx"][satellite]
    own = np.concatenate([(galaxies[name][satellite] - halos[name][host]) / (0.8 * galaxies["sigma_h"][satellite])
                          for name in ("vx", "vy", "vz")])
    log_mass = np.tile(np.log10(halos["Mtot"][host]), 3)
    fourth = jeans_shape_fourth_moment(profile.host_c_and_R(log_mass, Z, COSMO)[0], 0.5)
    assert own.size > 2_000_000 and fourth.mean() > 1.03
    error = lambda values: values.std() / np.sqrt(values.size)                                  # noqa: E731
    assert abs(np.mean(own**2) - 1.0) < 4.5 * error(own**2)
    assert abs(np.mean(own**4 / 3.0 - fourth)) < 4.5 * error(own**4 / 3.0)
    assert np.mean(own**4 / 3.0) - 1.0 > 6.0 * error(own**4 / 3.0)         # a Gaussian of the mean variance is excluded


def test_two_halo_fourth_moments_against_mock_galaxies():
    """Pairs of galaxies of two haloes: the second moments are those without the shape, and the fourth moments carry
    the factor ``<S^4>`` on each satellite's own fourth moment.

    Cold haloes with one dispersion and one concentration, so that the factor is a visible part of the fourth moments.
    The haloes are placed at random, which makes the host-centre model exact: the place of a satellite in its halo
    says nothing about the galaxy of the other halo.
    """
    box, n_halo, bulk, sigma, eta = 260.0, 50_000, 40.0, 400.0, 0.5
    profile = FixedConcentrationNFW(12.0, concentration_bias=eta)
    scheme = _scheme("jeans", sigma, alpha_c=0.2, alpha_s=1.0)
    halos = mock.uncorrelated_halos(n_halo, box, 5, MOCK["lo"], MOCK["hi"], bulk)
    galaxies = populate_hod(halos, MOCK_HOD, profile, COSMO, z=Z, box_size=box, rng=np.random.default_rng(6),
                            velocity_dispersions=scheme)
    logM = np.linspace(MOCK["lo"], MOCK["hi"], 33)
    r = np.geomspace(0.01, 80.0, 256)
    model = HaloModel(cosmo=COSMO, z=Z, logM=logM, r=r, xi_hh=np.zeros((logM.size, logM.size, r.size)), profile=profile,
                      dn_dlogM=np.full(logM.size, n_halo / box**3 / (MOCK["hi"] - MOCK["lo"])))
    halo = _halo_moments(mock.halo_pair_moments(bulk))
    shaped = model.galaxy_velocity_moments(MOCK_HOD, halo, scheme)
    flat = model.galaxy_velocity_moments(MOCK_HOD, halo, _scheme(None, sigma, alpha_c=0.2, alpha_s=1.0))
    fourth = float(jeans_shape_fourth_moment(12.0, eta))
    assert fourth > 1.08
    edges = np.array([3.0, 8.0])
    for pair, satellites in (("cs", 1), ("ss", 2)):
        first, second = mock.two_halo_pairs(galaxies, box, edges[-1], pair)
        values, errors, counts = mock.measure_moments(galaxies, first, second, box, edges)
        assert counts.min() > 500_000
        with_factor = mock.bin_average(shaped.two_halo.channel(pair), edges)
        without = mock.bin_average(flat.two_halo.channel(pair), edges)
        # what the model says, written out: Gaussian haloes and centrals, satellites with the fourth moment 3 <S^4>
        variance = 2.0 * bulk**2 + (2 - satellites) * (0.2 * sigma) ** 2 + satellites * sigma**2
        np.testing.assert_allclose(with_factor["m20"], variance, rtol=1e-9)
        np.testing.assert_allclose(with_factor["m22"], variance**2 + satellites * (fourth - 1.0) * sigma**4, rtol=1e-9)
        for name in ("m20", "m02"):
            np.testing.assert_array_equal(with_factor[name], without[name])
            assert np.all(np.abs(values[name] - with_factor[name]) < 4.0 * errors[name]), (pair, name)
        for name in ("m40", "m22", "m04"):
            assert np.all(np.abs(values[name] - with_factor[name]) < 4.0 * errors[name]), (pair, name)
            assert np.all(values[name] - without[name] > 4.0 * errors[name]), (pair, name)      # the factor is seen
        for name in ODD:
            assert np.all(np.abs(values[name]) < 4.5 * errors[name]), (pair, name)
