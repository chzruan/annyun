"""Halo models against mock galaxies whose satellite dispersion follows the Jeans shape of the halo.

The comparison of ``tests/test_radial_shape.py`` with more haloes, so that the errors are a few tenths of a per cent.
Mock galaxies are drawn by ``populate_hod`` with ``HaloDispersionVelocityBias(radial_shape="jeans")`` in haloes placed
at random (``tests/radial_shape_mock.py``); ``HaloModel`` and ``BinnedHaloModel`` are given the same scheme. Printed
for each case, pair type and moment of the relative velocity:

- ``chi2/n`` and the largest pull over the separation bins (jackknife errors over groups of haloes);
- ``all pairs``: mock over model minus one for all pairs of the separation range in one bin, with its error;
- the same two numbers for the model of the other kind (without the shape when the mock has it, and the reverse).

The last block is for pairs of galaxies of two haloes, where the shape enters the fourth moments only, through the
factor ``<S^4>`` on a satellite's own fourth moment: the model with the factor against the same model without it,
for all pairs between 3 and 12 Mpc/h, averaged over several realisations.

Run with (about six minutes and 6 GB with the defaults)

    python benchmarks/validate_radial_shape.py
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from astropy.cosmology import FlatLambdaCDM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from annyun import (  # noqa: E402
    BinnedCoverage,
    BinnedHaloInputs,
    BinnedHaloModel,
    BinnedHaloPairTables,
    CallableHaloPairMoments,
    CellStatus,
    HaloModel,
    MassBinning,
    NFWProfile,
    ZhengHOD,
)
from annyun.populate import populate_hod  # noqa: E402
from annyun.radial_shape import jeans_shape_fourth_moment  # noqa: E402
from annyun.velocity import HaloDispersionVelocityBias  # noqa: E402
from tests import radial_shape_mock as mock  # noqa: E402

COSMO = FlatLambdaCDM(H0=67.74, Om0=0.3089)
Z = 0.25
LO, HI = 13.2, 14.8
HOD = ZhengHOD(logMcut=12.5, logM1=13.7, alpha=1.0, sigma=0.3, kappa=1.0)
EVEN = ("m20", "m02", "m40", "m22", "m04")


class FlatCumulative:
    """``n(> log10 M)`` of haloes spread evenly in ``log10 M`` between two masses."""

    def __init__(self, density):
        self.total = float(density)

    def n_greater_than(self, logM):
        return self.total * (HI - np.asarray(logM, dtype=float)) / (HI - LO)

    def density(self, logM):
        return np.full(np.shape(logM), self.total / (HI - LO))


def scheme(shape, alpha_c=0.3, alpha_s=0.9, sigma=None):
    median = mock.median_dispersion if sigma is None else (lambda log_mass: sigma + 0.0 * np.asarray(log_mass))
    return HaloDispersionVelocityBias(sigma_median=median, alpha_c=alpha_c, alpha_s=alpha_s, radial_shape=shape)


def halo_moments(bulk):
    values = mock.halo_pair_moments(bulk)
    return CallableHaloPairMoments(**{
        name: (lambda r, mass1, mass2, value=value: value + np.zeros_like(r + mass1 + mass2))
        for name, value in values.items()})


def point_model(profile, density, n_mass=129):
    logM = np.linspace(LO, HI, n_mass)
    r = np.geomspace(0.005, 200.0, 512)
    return HaloModel(cosmo=COSMO, z=Z, logM=logM, dn_dlogM=np.full(n_mass, density / (HI - LO)), r=r,
                     xi_hh=np.zeros((n_mass, n_mass, r.size)), profile=profile)


def binned_model(profile, density, dispersions, bulk, n_bins=16):
    r = np.geomspace(0.02, 4.0, 160)
    edges = np.linspace(LO, HI, n_bins + 1)
    cumulative = FlatCumulative(density)
    n_edges = cumulative.n_greater_than(edges)
    shape = (n_bins, n_bins, r.size)
    tables = BinnedHaloPairTables(
        r=r, xi_hh=np.zeros(shape), status=np.full(shape, int(CellStatus.VALID), dtype=np.int64),
        **{name: np.full(shape, float(value)) for name, value in mock.halo_pair_moments(bulk).items()})
    inputs = BinnedHaloInputs(
        binning=MassBinning(edges=edges, mass_convention="benchmark"), n_bin=n_edges[:-1] - n_edges[1:], tables=tables,
        coverage=BinnedCoverage(logM_min=LO, logM_max=HI, r_min=float(r[0]), r_max=float(r[-1]), gravity="LCDM",
                                redshift=Z),
        cumulative_n=cumulative)
    return BinnedHaloModel(inputs, HOD, cosmo=COSMO, profile=profile, dispersions=dispersions,
                           support_occupancy_tolerance=np.inf, quadrature_points=24)


def report(label, values, errors, wide, wide_error, right, wrong, right_wide, wrong_wide, names=EVEN):
    print(f"  {label}")
    for name in names:
        pull = (values[name] - right[name]) / errors[name]
        other = (values[name] - wrong[name]) / errors[name]
        ratio = wide[name][0] / right_wide[name][0] - 1.0
        ratio_other = wide[name][0] / wrong_wide[name][0] - 1.0
        error = wide_error[name][0] / right_wide[name][0]
        print(f"    {name}: chi2/n = {np.mean(pull**2):5.2f}  max |pull| = {np.max(np.abs(pull)):4.2f}  "
              f"all pairs: {100 * ratio:+6.2f} +- {100 * error:4.2f} %   |   other model: chi2/n = "
              f"{np.mean(other**2):8.1f}  all pairs: {100 * ratio_other:+6.2f} %")


def one_halo(args):
    density = args.haloes / args.box**3
    r_edges = np.geomspace(args.r_min, args.r_max, args.bins + 1)
    wide_edges = np.array([args.r_min, args.r_max])
    halos = mock.uncorrelated_halos(args.haloes, args.box, args.seed, LO, HI, 300.0)
    for eta, drawn in ((1.0, "jeans"), (0.5, "jeans"), (1.0, None)):
        profile = NFWProfile("duffy08", "200m", concentration_bias=eta)
        start = time.time()
        galaxies = populate_hod(halos, HOD, profile, COSMO, z=Z, box_size=args.box,
                                rng=np.random.default_rng(args.seed + 1), velocity_dispersions=scheme(drawn))
        other = None if drawn else "jeans"
        point = point_model(profile, density)
        models = {
            "HaloModel": [point.galaxy_velocity_moments(HOD, halo_moments(300.0), scheme(shape))
                          for shape in (drawn, other)],
            "BinnedHaloModel": [binned_model(profile, density, scheme(shape), 300.0).galaxy_velocity_moments()
                                for shape in (drawn, other)],
        }
        print(f"\nOne-halo pairs: mock with radial_shape={drawn!r}, satellite concentration = {eta} x halo "
              f"({int(np.sum(galaxies['gtype'] == 1))} satellites)")
        for pair in ("cs", "ss"):
            first, second = mock.one_halo_pairs(galaxies, pair)
            values, errors, counts = mock.measure_moments(galaxies, first, second, args.box, r_edges)
            wide, wide_error, _ = mock.measure_moments(galaxies, first, second, args.box, wide_edges)
            odd = max(np.max(np.abs(values[name] / errors[name])) for name in ("m10", "m30", "m12"))
            print(f" {pair}: {int(counts.sum())} pairs in {args.bins} bins of {args.r_min} < r < {args.r_max} Mpc/h "
                  f"(fewest {int(counts.min())}); odd moments: max |value/error| = {odd:.2f}")
            for label, (right, wrong) in models.items():
                report(label, values, errors, wide, wide_error,
                       mock.bin_average(right.one_halo.channel(pair), r_edges),
                       mock.bin_average(wrong.one_halo.channel(pair), r_edges),
                       mock.bin_average(right.one_halo.channel(pair), wide_edges),
                       mock.bin_average(wrong.one_halo.channel(pair), wide_edges))
        print(f" ({time.time() - start:.0f} s)")


def two_halo(args):
    """Cold haloes of one dispersion in a small box: the factor <S^4> is a visible part of the fourth moments.

    Several realisations, and errors from their scatter: for pairs of two haloes the jackknife is too cautious, and
    one realisation can sit two standard deviations off in every moment at once (they share the satellites).
    """
    box, n_halo, bulk, sigma, eta = args.two_halo_box, args.two_halo_haloes, 40.0, 400.0, 0.5
    edges = np.array([3.0, 12.0])
    profile = NFWProfile("duffy08", "200m", concentration_bias=eta)
    drawn = scheme("jeans", alpha_c=0.2, alpha_s=1.0, sigma=sigma)
    model = point_model(profile, n_halo / box**3, n_mass=65)
    with_factor = model.galaxy_velocity_moments(HOD, halo_moments(bulk), drawn)
    without = model.galaxy_velocity_moments(HOD, halo_moments(bulk), scheme(None, alpha_c=0.2, alpha_s=1.0, sigma=sigma))
    fourth = jeans_shape_fourth_moment(profile.host_c_and_R(np.array([LO, HI]), Z, COSMO)[0], eta)
    ratios = {pair: {name: [] for name in EVEN} for pair in ("cs", "ss")}
    pairs = {"cs": 0, "ss": 0}
    for realisation in range(args.two_halo_realisations):
        halos = mock.uncorrelated_halos(n_halo, box, args.seed + 100 + realisation, LO, HI, bulk)
        galaxies = populate_hod(halos, HOD, profile, COSMO, z=Z, box_size=box,
                                rng=np.random.default_rng(args.seed + 200 + realisation), velocity_dispersions=drawn)
        for pair in ("cs", "ss"):
            first, second = mock.two_halo_pairs(galaxies, box, edges[-1], pair)
            values, _, counts = mock.measure_moments(galaxies, first, second, box, edges)
            pairs[pair] += int(counts.sum())
            for name in EVEN:
                ratios[pair][name].append(values[name][0])
    print(f"\nPairs in two haloes, 3 < r < 12 Mpc/h, {args.two_halo_realisations} realisations of {n_halo} cold "
          f"haloes (satellite concentration = {eta} x halo, <S^4> = {fourth[1]:.3f} to {fourth[0]:.3f}); errors from "
          "the scatter of the realisations")
    for pair in ("cs", "ss"):
        print(f" {pair}: {pairs[pair]} pairs")
        right = mock.bin_average(with_factor.two_halo.channel(pair), edges)
        wrong = mock.bin_average(without.two_halo.channel(pair), edges)
        for name in EVEN:
            measured = np.array(ratios[pair][name])
            mean, error = measured.mean(), measured.std(ddof=1) / np.sqrt(measured.size)
            print(f"    {name}: mock / model - 1 = {100 * (mean / right[name][0] - 1):+5.2f} +- "
                  f"{100 * error / right[name][0]:4.2f} %   |   without <S^4>: {100 * (mean / wrong[name][0] - 1):+5.2f} %"
                  f"  ({(mean - wrong[name][0]) / error:+.1f} sigma)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--haloes", type=int, default=1_000_000)
    parser.add_argument("--box", type=float, default=1024.0)
    parser.add_argument("--bins", type=int, default=12)
    parser.add_argument("--r-min", type=float, default=0.03)
    parser.add_argument("--r-max", type=float, default=2.4)
    parser.add_argument("--two-halo-haloes", type=int, default=120_000)
    parser.add_argument("--two-halo-box", type=float, default=350.0)
    parser.add_argument("--two-halo-realisations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    one_halo(args)
    two_halo(args)


if __name__ == "__main__":
    main()
