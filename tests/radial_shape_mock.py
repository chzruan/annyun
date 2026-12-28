"""Mock galaxies for the tests of the radial shape of the satellites' dispersion, and what is measured on them.

Haloes are placed at random (no clustering) with a flat distribution in ``log10 M`` and Gaussian bulk velocities, so
the halo ingredients of a model are known exactly: ``xi_hh = 0``, ``dn/dlog10M`` constant, and halo-pair velocity
moments of two independent Gaussians. What is left to test is the description of the galaxies inside their haloes.

Used by ``tests/test_radial_shape.py`` and by ``benchmarks/validate_radial_shape.py`` (the same code with more haloes).
"""

from __future__ import annotations

import numpy as np

MOMENTS = ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
DENSITIES = {name: "J" + name[1:] for name in MOMENTS}


def median_dispersion(log_mass):
    """Median one-dimensional halo dispersion in km/s, rising as the cube root of the mass."""
    return 170.0 * 10.0 ** ((np.asarray(log_mass, dtype=float) - 13.0) / 3.0)


def uncorrelated_halos(n_halo, box, seed, lo=13.2, hi=14.8, bulk_sigma=300.0):
    """Haloes at random places, masses flat in ``log10 M`` between ``lo`` and ``hi``, Gaussian bulk velocities."""
    rng = np.random.default_rng(seed)
    halos = {name: rng.uniform(0.0, box, n_halo) for name in ("x", "y", "z")}
    halos.update({name: rng.normal(0.0, bulk_sigma, n_halo) for name in ("vx", "vy", "vz")})
    halos["Mtot"] = 10.0 ** np.linspace(lo, hi, n_halo)
    return halos


def halo_pair_moments(bulk_sigma):
    """Velocity moments of a pair of haloes with independent Gaussian bulk velocities (any separation and masses)."""
    variance = 2.0 * bulk_sigma**2
    return {"m10": 0.0, "c20": variance, "c02": variance, "c30": 0.0, "c12": 0.0,
            "c40": 3.0 * variance**2, "c22": variance**2, "c04": 3.0 * variance**2}


def one_halo_pairs(galaxies, pair_type):
    """Indices ``(first, second)`` of the galaxy pairs inside one halo: ``"cs"`` (central, satellite) or ``"ss"``
    (each pair of satellites once)."""
    host = np.asarray(galaxies["host_idx"])
    satellite = np.flatnonzero(np.asarray(galaxies["gtype"]) == 1)
    satellite = satellite[np.argsort(host[satellite], kind="stable")]
    if pair_type == "cs":
        central = np.flatnonzero(np.asarray(galaxies["gtype"]) == 0)
        of_host = np.full(int(host.max()) + 1, -1, dtype=np.int64)
        of_host[host[central]] = central
        first = of_host[host[satellite]]
        if np.any(first < 0):
            raise ValueError("a satellite has no central in its halo")
        return first, satellite
    if pair_type != "ss":
        raise ValueError('pair_type must be "cs" or "ss"')
    _, start, size = np.unique(host[satellite], return_index=True, return_counts=True)
    place = np.arange(satellite.size) - np.repeat(start, size)          # place of each satellite in its halo
    partners = np.repeat(size, size) - 1 - place                        # the later satellites of the same halo
    first = np.repeat(np.arange(satellite.size), partners)
    begin = np.cumsum(partners) - partners
    second = first + 1 + np.arange(first.size) - np.repeat(begin, partners)
    return satellite[first], satellite[second]


def two_halo_pairs(galaxies, box, r_max, pair_type):
    """Indices of the pairs of galaxies of different haloes closer than ``r_max`` (periodic box): ``"cs"`` or ``"ss"``."""
    from scipy.spatial import cKDTree

    gtype = np.asarray(galaxies["gtype"])
    host = np.asarray(galaxies["host_idx"])
    position = np.column_stack([galaxies[name] for name in ("x", "y", "z")]) % box
    satellite = np.flatnonzero(gtype == 1)
    tree_s = cKDTree(position[satellite], boxsize=box)
    if pair_type == "ss":
        pairs = tree_s.query_pairs(r_max, output_type="ndarray")
        first, second = satellite[pairs[:, 0]], satellite[pairs[:, 1]]
    elif pair_type == "cs":
        central = np.flatnonzero(gtype == 0)
        found = cKDTree(position[central], boxsize=box).query_ball_tree(tree_s, r_max)
        size = np.fromiter((len(entry) for entry in found), dtype=np.int64, count=central.size)
        first = np.repeat(central, size)
        second = satellite[np.fromiter((j for entry in found for j in entry), dtype=np.int64, count=int(size.sum()))]
    else:
        raise ValueError('pair_type must be "cs" or "ss"')
    different = host[first] != host[second]
    return first[different], second[different]


def measure_moments(galaxies, first, second, box, r_edges, n_groups=40):
    """Moments of the relative velocity of the pairs in separation bins, with jackknife errors.

    The pair runs from ``first`` to ``second``: ``r = x_2 - x_1`` (nearest image), ``dv = v_2 - v_1``, ``v_r`` along the
    separation and two transverse components, both used. Returns ``(values, errors, counts)``: dictionaries of arrays
    over the bins for the names in ``MOMENTS``, and the number of pairs per bin.

    The jackknife leaves out one group of haloes at a time, with every pair that has a galaxy in one of them. Pairs
    that share a galaxy or a halo are not independent, and this is what follows them: it is the jackknife of a mean
    over pairs of objects. Where the scatter of single pairs dominates it gives errors that are too large, by up to
    ``sqrt(2)``, for pairs of two haloes.
    """
    r_edges = np.asarray(r_edges, dtype=float)
    separation = np.column_stack([galaxies[name][second] - galaxies[name][first] for name in ("x", "y", "z")])
    separation = (separation + 0.5 * box) % box - 0.5 * box
    velocity = np.column_stack([galaxies[name][second] - galaxies[name][first] for name in ("vx", "vy", "vz")])
    distance = np.linalg.norm(separation, axis=1)
    keep = (distance > r_edges[0]) & (distance < r_edges[-1])
    separation, velocity, distance = separation[keep], velocity[keep], distance[keep]
    host = np.asarray(galaxies["host_idx"])
    group_1, group_2 = host[first][keep] % n_groups, host[second][keep] % n_groups
    same = group_1 == group_2
    unit = separation / distance[:, None]
    # two unit vectors across the separation
    helper = np.where(np.abs(unit[:, [2]]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    across_1 = np.cross(unit, helper)
    across_1 /= np.linalg.norm(across_1, axis=1)[:, None]
    across_2 = np.cross(unit, across_1)
    v_r = np.einsum("ij,ij->i", velocity, unit)
    v_1 = np.einsum("ij,ij->i", velocity, across_1)
    v_2 = np.einsum("ij,ij->i", velocity, across_2)
    per_pair = {
        "m10": v_r,
        "m20": v_r**2,
        "m02": 0.5 * (v_1**2 + v_2**2),
        "m30": v_r**3,
        "m12": 0.5 * v_r * (v_1**2 + v_2**2),
        "m40": v_r**4,
        "m22": 0.5 * v_r**2 * (v_1**2 + v_2**2),
        "m04": 0.5 * (v_1**4 + v_2**4),
    }
    n_bins = r_edges.size - 1
    which = (np.searchsorted(r_edges, distance) - 1) * n_groups
    cell_1, cell_2 = which + group_1, which + group_2

    def per_group(weights=None):
        """Sums over the pairs of each bin, and over those with a galaxy in each group of haloes."""
        def count(cell, chosen=slice(None)):
            chosen_weights = None if weights is None else weights[chosen]
            return np.bincount(cell[chosen], weights=chosen_weights, minlength=n_bins * n_groups).reshape(
                n_bins, n_groups).astype(float)

        first_in = count(cell_1)
        return first_in.sum(axis=1), first_in + count(cell_2) - count(cell_1, same)

    total, counts = per_group()
    values, errors = {}, {}
    for name, quantity in per_pair.items():
        whole, sums = per_group(quantity)
        with np.errstate(invalid="ignore", divide="ignore"):
            values[name] = whole / total
            left_out = (whole[:, None] - sums) / (total[:, None] - counts)
            errors[name] = np.sqrt((n_groups - 1.0) / n_groups * np.sum((left_out - values[name][:, None]) ** 2, axis=1))
    return values, errors, total


def bin_average(component, r_edges, points=48):
    """A model's moments about zero averaged over the pairs of each separation bin.

    ``component``: a ``PairwiseVelocityMoments`` (its ``r``, pair density ``D`` and moment densities ``J``). The
    densities are read by linear interpolation in ``ln r`` and summed with the weight ``r^2 dr`` of the pairs.
    """
    r_edges = np.asarray(r_edges, dtype=float)
    log_r = np.log(component.r)
    out = {name: np.empty(r_edges.size - 1) for name in MOMENTS}
    for index in range(r_edges.size - 1):
        fine = np.linspace(np.log(r_edges[index]), np.log(r_edges[index + 1]), points)
        weight = np.exp(3.0 * fine)
        pairs = np.trapezoid(weight * np.interp(fine, log_r, component.D), fine)
        for name in MOMENTS:
            density = getattr(component, DENSITIES[name])
            out[name][index] = np.trapezoid(weight * np.interp(fine, log_r, density), fine) / pairs
    return out
