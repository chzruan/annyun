#!/usr/bin/env python3
"""Validate projected DEGRACE halo velocity moments and the NIG closure.

The catalogue paths, mass bins, separation bins, box size, and catalogue
reader come from :mod:`halocat`.  Full pair enumeration is impractical for
the fiducial low-mass samples, so this script samples uniformly selected
``object 1`` anchors and retains their periodic neighbours.  Conditional
moments remain pair weighted because every retained neighbour contributes
one raw-moment sample.

For each leave-one-box-out fold the script:

1. stacks radial/transverse raw moment sums from the training boxes;
2. recentres them with annyun's production moment code;
3. projects them to each signed LOS orientation bin;
4. matches an NIG distribution without clipping infeasible moments; and
5. scores NIG and Gaussian PDFs against the held-out LOS histograms.

Run the requested fiducial validation with

    micromamba run -n cosemu python3 \
        scripts/validate_degrace_velocity_nig.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from annyun.velocity_moments import moments_from_densities
from annyun.velocity_pdf import (
    NIGParameters,
    gaussian_pdf,
    nig_parameters_from_moments,
    nig_pdf,
)
from halocat import config as hc_config
from halocat.io import read_catalogue


TENSOR_FIELDS = (
    "count",
    "sum_vr",
    "sum_vr2",
    "sum_vt2",
    "sum_vr3",
    "sum_vr_vt2",
    "sum_vr4",
    "sum_vr2_vt2",
    "sum_vt4",
)
LOS_FIELDS = ("count", "sum_v", "sum_v2", "sum_v3", "sum_v4")


def _mass_pairs(n_mass: int) -> tuple[tuple[int, int], ...]:
    return tuple((i, j) for i in range(n_mass) for j in range(i, n_mass))


def _pair_lookup(n_mass: int) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    pairs = _mass_pairs(n_mass)
    lookup = np.full((n_mass, n_mass), -1, dtype=int)
    for index, (mass1, mass2) in enumerate(pairs):
        lookup[mass1, mass2] = index
    return lookup, pairs


def _validate_edges(name: str, values: np.ndarray) -> np.ndarray:
    edges = np.asarray(values, dtype=float)
    if (
        edges.ndim != 1
        or edges.size < 2
        or np.any(~np.isfinite(edges))
        or np.any(np.diff(edges) <= 0.0)
    ):
        raise ValueError(f"{name} must be a finite, strictly increasing 1D grid")
    return edges


def _catalogue_path(
    gravity: str,
    redshift: float,
    imodel: int,
    ibox: int,
) -> Path:
    snapnum = hc_config.snapnum_for_redshift(redshift, imodel)
    return Path(
        hc_config.get_catalogue_path(gravity, imodel, ibox, snapnum)
    )


def _load_catalogue_mass_sample(
    *,
    path: Path,
    mass_edges: np.ndarray,
    box_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one catalogue through halocat and retain the requested mass range."""
    columns = ["x", "y", "z", "vx", "vy", "vz", hc_config.MASS_COLUMN]
    data = read_catalogue(str(path), columns=columns)
    mass = np.asarray(data[hc_config.MASS_COLUMN], dtype=float)
    if np.any(~np.isfinite(mass)) or np.any(mass <= 0.0):
        raise ValueError(f"{path} contains invalid halo masses")
    log_mass = np.log10(mass)
    selected = (log_mass >= mass_edges[0]) & (log_mass < mass_edges[-1])
    mass_bin = np.searchsorted(mass_edges, log_mass[selected], side="right") - 1
    position = np.column_stack(
        [np.asarray(data[name], dtype=float)[selected] for name in ("x", "y", "z")]
    )
    velocity = np.column_stack(
        [
            np.asarray(data[name], dtype=float)[selected]
            for name in ("vx", "vy", "vz")
        ]
    )
    if np.any(~np.isfinite(position)) or np.any(~np.isfinite(velocity)):
        raise ValueError(f"{path} contains non-finite positions or velocities")
    position = np.mod(position, box_size)
    counts = np.bincount(mass_bin, minlength=mass_edges.size - 1)
    del data, mass, log_mass, selected
    gc.collect()
    return position, velocity, mass_bin, counts


def _bincount_add(
    destination: np.ndarray,
    index: np.ndarray,
    weights: np.ndarray | None = None,
) -> None:
    destination += np.bincount(
        index,
        weights=weights,
        minlength=destination.size,
    )


def _accumulate_pairs(
    *,
    tensor_sums: np.ndarray,
    los_sums: np.ndarray,
    histogram: np.ndarray,
    overflow: np.ndarray,
    pair_index: np.ndarray,
    separation: np.ndarray,
    radial_velocity: np.ndarray,
    transverse_velocity: np.ndarray,
    mu_abs: np.ndarray,
    los_velocity: np.ndarray,
    r_edges: np.ndarray,
    mu_edges: np.ndarray,
    velocity_edges: np.ndarray,
) -> None:
    n_radius = r_edges.size - 1
    n_mu = mu_edges.size - 1
    n_velocity = velocity_edges.size - 1
    radius_bin = np.searchsorted(r_edges, separation, side="right") - 1
    mu_bin = np.searchsorted(mu_edges, mu_abs, side="right") - 1
    mu_bin = np.minimum(mu_bin, n_mu - 1)
    valid = (
        (radius_bin >= 0)
        & (radius_bin < n_radius)
        & (mu_bin >= 0)
        & (mu_bin < n_mu)
    )
    if not np.any(valid):
        return
    pair_index = pair_index[valid]
    radius_bin = radius_bin[valid]
    mu_bin = mu_bin[valid]
    radial_velocity = radial_velocity[valid]
    transverse_velocity = transverse_velocity[valid]
    los_velocity = los_velocity[valid]

    tensor_index = pair_index * n_radius + radius_bin
    tensor_flat = tensor_sums.reshape(-1, len(TENSOR_FIELDS))
    tensor_weights = (
        None,
        radial_velocity,
        radial_velocity**2,
        transverse_velocity**2,
        radial_velocity**3,
        radial_velocity * transverse_velocity**2,
        radial_velocity**4,
        radial_velocity**2 * transverse_velocity**2,
        transverse_velocity**4,
    )
    for column, weights in enumerate(tensor_weights):
        _bincount_add(tensor_flat[:, column], tensor_index, weights)

    los_index = (pair_index * n_radius + radius_bin) * n_mu + mu_bin
    los_flat = los_sums.reshape(-1, len(LOS_FIELDS))
    los_weights = (
        None,
        los_velocity,
        los_velocity**2,
        los_velocity**3,
        los_velocity**4,
    )
    for column, weights in enumerate(los_weights):
        _bincount_add(los_flat[:, column], los_index, weights)

    velocity_bin = np.searchsorted(
        velocity_edges,
        los_velocity,
        side="right",
    ) - 1
    inside = (velocity_bin >= 0) & (velocity_bin < n_velocity)
    histogram_flat = histogram.reshape(-1)
    if np.any(inside):
        combined = los_index[inside] * n_velocity + velocity_bin[inside]
        _bincount_add(histogram_flat, combined)
    if np.any(~inside):
        _bincount_add(overflow.reshape(-1), los_index[~inside])


def _sample_catalogue_arrays(
    *,
    position: np.ndarray,
    velocity: np.ndarray,
    mass_bin: np.ndarray,
    box_size: float,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
    mu_edges: np.ndarray,
    velocity_edges: np.ndarray,
    anchors_per_mass_bin: int,
    max_neighbors_per_anchor: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Accumulate sampled raw moments and LOS histograms from one catalogue."""
    n_mass = mass_edges.size - 1
    lookup, pairs = _pair_lookup(n_mass)
    n_radius = r_edges.size - 1
    n_mu = mu_edges.size - 1
    n_velocity = velocity_edges.size - 1
    tensor_sums = np.zeros((len(pairs), n_radius, len(TENSOR_FIELDS)))
    los_sums = np.zeros((len(pairs), n_radius, n_mu, len(LOS_FIELDS)))
    histogram = np.zeros(
        (len(pairs), n_radius, n_mu, n_velocity),
        dtype=np.int64,
    )
    overflow = np.zeros((len(pairs), n_radius, n_mu), dtype=np.int64)
    anchor_counts = np.zeros(n_mass, dtype=int)
    rng = np.random.default_rng(seed)
    tree = cKDTree(position, boxsize=box_size)
    maximum_radius = float(r_edges[-1])

    for mass1 in range(n_mass):
        candidates = np.flatnonzero(mass_bin == mass1)
        size = min(anchors_per_mass_bin, candidates.size)
        if size == 0:
            continue
        anchors = rng.choice(candidates, size=size, replace=False)
        anchor_counts[mass1] = size
        for anchor in anchors:
            neighbor = np.asarray(
                tree.query_ball_point(position[anchor], maximum_radius),
                dtype=int,
            )
            if neighbor.size > max_neighbors_per_anchor:
                neighbor = rng.choice(
                    neighbor,
                    size=max_neighbors_per_anchor,
                    replace=False,
                )
            mass2 = mass_bin[neighbor]
            keep = mass2 >= mass1
            neighbor = neighbor[keep]
            mass2 = mass2[keep]
            if neighbor.size == 0:
                continue
            displacement = position[neighbor] - position[anchor]
            displacement -= box_size * np.round(displacement / box_size)
            separation = np.linalg.norm(displacement, axis=1)
            keep = (separation > 0.0) & (separation < maximum_radius)
            if not np.any(keep):
                continue
            neighbor = neighbor[keep]
            mass2 = mass2[keep]
            displacement = displacement[keep]
            separation = separation[keep]
            delta_velocity = velocity[neighbor] - velocity[anchor]
            radial_unit = displacement / separation[:, None]
            radial_velocity = np.einsum(
                "ij,ij->i",
                delta_velocity,
                radial_unit,
            )

            sin_theta = np.sqrt(radial_unit[:, 0] ** 2 + radial_unit[:, 1] ** 2)
            transverse_unit = np.zeros_like(radial_unit)
            regular = sin_theta > 1.0e-14
            transverse_unit[regular, 0] = (
                radial_unit[regular, 2]
                * radial_unit[regular, 0]
                / sin_theta[regular]
            )
            transverse_unit[regular, 1] = (
                radial_unit[regular, 2]
                * radial_unit[regular, 1]
                / sin_theta[regular]
            )
            transverse_unit[regular, 2] = -sin_theta[regular]
            transverse_unit[~regular, 0] = 1.0
            transverse_velocity = np.einsum(
                "ij,ij->i",
                delta_velocity,
                transverse_unit,
            )

            mu_signed = radial_unit[:, 2]
            orientation = np.where(mu_signed < 0.0, -1.0, 1.0)
            mu_abs = np.abs(mu_signed)
            los_velocity = orientation * delta_velocity[:, 2]
            pair_index = lookup[mass1, mass2]
            if np.any(pair_index < 0):
                raise RuntimeError("mass-pair lookup failed")
            _accumulate_pairs(
                tensor_sums=tensor_sums,
                los_sums=los_sums,
                histogram=histogram,
                overflow=overflow,
                pair_index=pair_index,
                separation=separation,
                radial_velocity=radial_velocity,
                transverse_velocity=transverse_velocity,
                mu_abs=mu_abs,
                los_velocity=los_velocity,
                r_edges=r_edges,
                mu_edges=mu_edges,
                velocity_edges=velocity_edges,
            )

    return {
        "tensor_sums": tensor_sums,
        "los_sums": los_sums,
        "histogram": histogram,
        "overflow": overflow,
        "anchor_counts": anchor_counts,
        "pair_indices": np.asarray(pairs, dtype=int),
    }


def _cache_signature(
    *,
    path: Path,
    ibox: int,
    args: argparse.Namespace,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
    mu_edges: np.ndarray,
    velocity_edges: np.ndarray,
) -> dict[str, Any]:
    stat = path.stat()
    return {
        "format": 1,
        "catalogue": str(path),
        "catalogue_size": stat.st_size,
        "catalogue_mtime_ns": stat.st_mtime_ns,
        "ibox": ibox,
        "box_size": float(hc_config.BOX_SIZE),
        "mass_edges": mass_edges.tolist(),
        "r_edges": r_edges.tolist(),
        "mu_edges": mu_edges.tolist(),
        "velocity_edges": velocity_edges.tolist(),
        "anchors_per_mass_bin": args.anchors_per_mass_bin,
        "max_neighbors_per_anchor": args.max_neighbors_per_anchor,
        "seed": args.seed + ibox,
    }


def _load_or_sample_box(
    *,
    ibox: int,
    args: argparse.Namespace,
    output_dir: Path,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
    mu_edges: np.ndarray,
    velocity_edges: np.ndarray,
) -> dict[str, np.ndarray]:
    path = _catalogue_path(args.gravity, args.redshift, args.imodel, ibox)
    if not path.exists():
        raise FileNotFoundError(path)
    signature = _cache_signature(
        path=path,
        ibox=ibox,
        args=args,
        mass_edges=mass_edges,
        r_edges=r_edges,
        mu_edges=mu_edges,
        velocity_edges=velocity_edges,
    )
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"sampled_pairs_box_{ibox}.npz"
    if cache_path.exists() and not args.overwrite_cache:
        with np.load(cache_path, allow_pickle=False) as cached:
            stored = json.loads(str(cached["signature_json"].item()))
            if stored == signature:
                print(f"box {ibox}: loading {cache_path}", flush=True)
                return {
                    name: cached[name].copy()
                    for name in (
                        "tensor_sums",
                        "los_sums",
                        "histogram",
                        "overflow",
                        "anchor_counts",
                        "pair_indices",
                    )
                }
        print(f"box {ibox}: cache signature changed; resampling", flush=True)

    print(f"box {ibox}: loading {path} through halocat", flush=True)
    position, velocity, mass_bin, halo_counts = _load_catalogue_mass_sample(
        path=path,
        mass_edges=mass_edges,
        box_size=float(hc_config.BOX_SIZE),
    )
    print(
        f"box {ibox}: retained {position.shape[0]:,} haloes; "
        f"mass-bin counts={halo_counts.tolist()}",
        flush=True,
    )
    sampled = _sample_catalogue_arrays(
        position=position,
        velocity=velocity,
        mass_bin=mass_bin,
        box_size=float(hc_config.BOX_SIZE),
        mass_edges=mass_edges,
        r_edges=r_edges,
        mu_edges=mu_edges,
        velocity_edges=velocity_edges,
        anchors_per_mass_bin=args.anchors_per_mass_bin,
        max_neighbors_per_anchor=args.max_neighbors_per_anchor,
        seed=args.seed + ibox,
    )
    sampled_pairs = int(np.sum(sampled["tensor_sums"][..., 0]))
    print(f"box {ibox}: accumulated {sampled_pairs:,} sampled pairs", flush=True)
    del position, velocity, mass_bin
    gc.collect()

    temporary = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        signature_json=json.dumps(signature, sort_keys=True),
        halo_counts=halo_counts,
        **sampled,
    )
    os.replace(temporary, cache_path)
    return sampled


def _moments_from_tensor_sums(sums: np.ndarray):
    """Use annyun's production raw-density conversion for sampled pairs."""
    return moments_from_densities(
        sums[..., 0],
        sums[..., 1],
        sums[..., 2],
        sums[..., 3],
        J30=sums[..., 4],
        J12=sums[..., 5],
        J40=sums[..., 6],
        J22=sums[..., 7],
        J04=sums[..., 8],
        tolerance=1.0e-10,
        pair_channel="halo_mass_bin",
        halo_term="2h",
        assumptions={"estimator": "uniform_anchor_periodic_neighbor_sample"},
    )


def _central_los_moments(sums: np.ndarray) -> dict[str, np.ndarray]:
    count = sums[..., 0]
    valid = count > 0.0
    raw = [np.full(count.shape, np.nan) for _ in range(4)]
    for order in range(4):
        np.divide(
            sums[..., order + 1],
            count,
            out=raw[order],
            where=valid,
        )
    mean, m2, m3, m4 = raw
    return {
        "count": count,
        "mean": mean,
        "c2": m2 - mean**2,
        "c3": m3 - 3.0 * mean * m2 + 2.0 * mean**3,
        "c4": (
            m4
            - 4.0 * mean * m3
            + 6.0 * mean**2 * m2
            - 3.0 * mean**4
        ),
    }


def _project_training_tensor(
    tensor_sums: np.ndarray,
    mu_centers: np.ndarray,
) -> tuple[Any, dict[str, np.ndarray]]:
    result = _moments_from_tensor_sums(tensor_sums)
    los = result.project_los(mu_centers)

    def canonical(values: np.ndarray) -> np.ndarray:
        return np.moveaxis(np.asarray(values), 0, -1)

    projected = {
        "mean": canonical(los.mean),
        "c2": canonical(los.c2),
        "c3": canonical(los.c3),
        "c4": canonical(los.c4),
    }
    return result, projected


def _expand_parameters(parameters: NIGParameters) -> NIGParameters:
    """Append a velocity axis to a row of independent NIG parameters."""
    return NIGParameters(
        **{
            name: np.asarray(getattr(parameters, name))[:, None]
            for name in (
                "alpha",
                "beta",
                "delta",
                "location",
                "mean",
                "variance",
                "gamma1",
                "gamma2",
                "nig",
                "gaussian",
                "fallback",
            )
        }
    )


def _score_fold(
    *,
    ibox: int,
    train_tensor: np.ndarray,
    heldout_los: np.ndarray,
    heldout_histogram: np.ndarray,
    heldout_overflow: np.ndarray,
    pair_indices: np.ndarray,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
    mu_edges: np.ndarray,
    velocity_edges: np.ndarray,
    min_train_pairs: int,
    min_test_pairs: int,
) -> list[dict[str, Any]]:
    mu_centers = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    _, projected = _project_training_tensor(train_tensor, mu_centers)
    empirical = _central_los_moments(heldout_los)
    training_count = np.broadcast_to(
        train_tensor[..., 0, None],
        projected["c2"].shape,
    )
    histogram_count = np.sum(heldout_histogram, axis=-1)
    valid = (
        (training_count >= min_train_pairs)
        & (histogram_count >= min_test_pairs)
        & np.isfinite(projected["mean"])
        & np.isfinite(projected["c2"])
        & np.isfinite(projected["c3"])
        & np.isfinite(projected["c4"])
        & (projected["c2"] > 0.0)
        & np.isfinite(empirical["c2"])
        & (empirical["c2"] > 0.0)
    )
    flat_index = np.flatnonzero(valid.ravel())
    if flat_index.size == 0:
        return []
    flattened = {
        name: values.ravel()[flat_index]
        for name, values in projected.items()
    }
    parameters = nig_parameters_from_moments(
        mean=flattened["mean"],
        c2=flattened["c2"],
        c3=flattened["c3"],
        c4=flattened["c4"],
        invalid="gaussian",
    )
    velocity_centers = 0.5 * (velocity_edges[:-1] + velocity_edges[1:])
    velocity_grid = velocity_centers[None, :]
    gaussian_density = gaussian_pdf(
        velocity_grid,
        mean=flattened["mean"][:, None],
        variance=flattened["c2"][:, None],
    )
    closure_density = nig_pdf(velocity_grid, _expand_parameters(parameters))
    observed = heldout_histogram.reshape(-1, heldout_histogram.shape[-1])[
        flat_index
    ].astype(float)
    observed_count = np.sum(observed, axis=1)
    tiny = np.finfo(float).tiny
    gaussian_nll = -np.sum(
        observed * np.log(np.maximum(gaussian_density, tiny)),
        axis=1,
    ) / observed_count
    closure_nll = -np.sum(
        observed * np.log(np.maximum(closure_density, tiny)),
        axis=1,
    ) / observed_count
    bin_width = np.diff(velocity_edges)[None, :]
    gaussian_probability = gaussian_density * bin_width
    closure_probability = closure_density * bin_width
    gaussian_probability /= np.sum(gaussian_probability, axis=1)[:, None]
    closure_probability /= np.sum(closure_probability, axis=1)[:, None]
    empirical_probability = observed / observed_count[:, None]
    gaussian_tv = 0.5 * np.sum(
        np.abs(empirical_probability - gaussian_probability),
        axis=1,
    )
    closure_tv = 0.5 * np.sum(
        np.abs(empirical_probability - closure_probability),
        axis=1,
    )

    shape = valid.shape
    empirical_flat = {
        name: values.ravel()[flat_index]
        for name, values in empirical.items()
    }
    overflow_flat = heldout_overflow.ravel()[flat_index]
    train_flat = training_count.ravel()[flat_index]
    rows: list[dict[str, Any]] = []
    for row, source_index in enumerate(flat_index):
        pair, radius, mu = np.unravel_index(source_index, shape)
        mass1, mass2 = pair_indices[pair]
        predicted_skew = parameters.gamma1[row]
        predicted_excess = parameters.gamma2[row]
        empirical_skew = (
            empirical_flat["c3"][row] / empirical_flat["c2"][row] ** 1.5
        )
        empirical_excess = (
            empirical_flat["c4"][row] / empirical_flat["c2"][row] ** 2
            - 3.0
        )
        rows.append(
            {
                "ibox": ibox,
                "mass1": int(mass1),
                "mass2": int(mass2),
                "logM1_lo": mass_edges[mass1],
                "logM1_hi": mass_edges[mass1 + 1],
                "logM2_lo": mass_edges[mass2],
                "logM2_hi": mass_edges[mass2 + 1],
                "r_lo": r_edges[radius],
                "r_hi": r_edges[radius + 1],
                "r_center": 0.5 * (r_edges[radius] + r_edges[radius + 1]),
                "mu_lo": mu_edges[mu],
                "mu_hi": mu_edges[mu + 1],
                "mu_center": 0.5 * (mu_edges[mu] + mu_edges[mu + 1]),
                "n_train": int(train_flat[row]),
                "n_test_hist": int(observed_count[row]),
                "n_test_overflow": int(overflow_flat[row]),
                "nig_feasible": bool(parameters.nig[row]),
                "gaussian_limit": bool(
                    parameters.gaussian[row] and not parameters.fallback[row]
                ),
                "gaussian_fallback": bool(parameters.fallback[row]),
                "predicted_mean": flattened["mean"][row],
                "predicted_c2": flattened["c2"][row],
                "predicted_skewness": predicted_skew,
                "predicted_excess_kurtosis": predicted_excess,
                "nig_boundary": (5.0 / 3.0) * predicted_skew**2,
                "empirical_mean": empirical_flat["mean"][row],
                "empirical_c2": empirical_flat["c2"][row],
                "empirical_skewness": empirical_skew,
                "empirical_excess_kurtosis": empirical_excess,
                "mean_bias_sigma": (
                    (flattened["mean"][row] - empirical_flat["mean"][row])
                    / np.sqrt(empirical_flat["c2"][row])
                ),
                "variance_fractional_error": (
                    flattened["c2"][row] / empirical_flat["c2"][row] - 1.0
                ),
                "skewness_error": predicted_skew - empirical_skew,
                "excess_kurtosis_error": predicted_excess - empirical_excess,
                "gaussian_nll": gaussian_nll[row],
                "closure_nll": closure_nll[row],
                "delta_nll_gaussian_minus_closure": (
                    gaussian_nll[row] - closure_nll[row]
                ),
                "gaussian_tv": gaussian_tv[row],
                "closure_tv": closure_tv[row],
                "delta_tv_gaussian_minus_closure": (
                    gaussian_tv[row] - closure_tv[row]
                ),
            }
        )
    return rows


def _weighted_mean(rows: list[dict[str, Any]], name: str, mask=None) -> float:
    values = np.asarray([row[name] for row in rows], dtype=float)
    weights = np.asarray([row["n_test_hist"] for row in rows], dtype=float)
    valid = np.isfinite(values) & (weights > 0.0)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if not np.any(valid):
        return float("nan")
    return float(np.sum(weights[valid] * values[valid]) / np.sum(weights[valid]))


def _subset_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return sampled-pair-weighted diagnostics for a selected row subset."""
    if not rows:
        return {
            "evaluated_cells": 0,
            "sampled_pairs": 0,
            "nig_feasible_cell_fraction": None,
            "nig_feasible_sampled_pair_fraction": None,
            "mean_delta_nll_on_finite_nig": None,
            "mean_delta_tv_on_finite_nig": None,
            "sampled_pair_fraction_nig_better": None,
        }
    weights = np.asarray([row["n_test_hist"] for row in rows], dtype=float)
    feasible = np.asarray([row["nig_feasible"] for row in rows], dtype=bool)
    delta_nll = np.asarray(
        [row["delta_nll_gaussian_minus_closure"] for row in rows],
        dtype=float,
    )
    total_weight = float(np.sum(weights))
    feasible_weight = float(np.sum(weights[feasible]))
    return {
        "evaluated_cells": len(rows),
        "sampled_pairs": int(total_weight),
        "nig_feasible_cell_fraction": float(np.mean(feasible)),
        "nig_feasible_sampled_pair_fraction": (
            feasible_weight / total_weight if total_weight > 0.0 else np.nan
        ),
        "mean_delta_nll_on_finite_nig": _weighted_mean(
            rows,
            "delta_nll_gaussian_minus_closure",
            feasible,
        ),
        "mean_delta_tv_on_finite_nig": _weighted_mean(
            rows,
            "delta_tv_gaussian_minus_closure",
            feasible,
        ),
        "sampled_pair_fraction_nig_better": (
            float(np.sum(weights[feasible & (delta_nll > 0.0)]) / feasible_weight)
            if feasible_weight > 0.0
            else np.nan
        ),
    }


def _summarize(rows: list[dict[str, Any]], configuration: dict[str, Any]) -> dict:
    weights = np.asarray([row["n_test_hist"] for row in rows], dtype=float)
    feasible = np.asarray([row["nig_feasible"] for row in rows], dtype=bool)
    fallback = np.asarray([row["gaussian_fallback"] for row in rows], dtype=bool)
    delta_nll = np.asarray(
        [row["delta_nll_gaussian_minus_closure"] for row in rows],
        dtype=float,
    )
    total_weight = float(np.sum(weights))
    summary = {
        "configuration": configuration,
        "evaluated_cells": len(rows),
        "heldout_histogram_pairs": int(total_weight),
        "nig_feasible_cell_fraction": float(np.mean(feasible)) if rows else np.nan,
        "nig_feasible_pair_fraction": (
            float(np.sum(weights[feasible]) / total_weight)
            if total_weight > 0.0
            else np.nan
        ),
        "gaussian_fallback_pair_fraction": (
            float(np.sum(weights[fallback]) / total_weight)
            if total_weight > 0.0
            else np.nan
        ),
        "mean_delta_nll_gaussian_minus_closure": _weighted_mean(
            rows,
            "delta_nll_gaussian_minus_closure",
        ),
        "mean_delta_nll_on_finite_nig": _weighted_mean(
            rows,
            "delta_nll_gaussian_minus_closure",
            feasible,
        ),
        "pair_fraction_nig_better_than_gaussian": (
            float(np.sum(weights[feasible & (delta_nll > 0.0)]) / np.sum(weights[feasible]))
            if np.sum(weights[feasible]) > 0.0
            else np.nan
        ),
        "mean_delta_tv_gaussian_minus_closure": _weighted_mean(
            rows,
            "delta_tv_gaussian_minus_closure",
        ),
        "mean_absolute_projection_mean_bias_sigma": _weighted_mean(
            [{**row, "value": abs(row["mean_bias_sigma"])} for row in rows],
            "value",
        ),
        "mean_absolute_projection_variance_fractional_error": _weighted_mean(
            [
                {**row, "value": abs(row["variance_fractional_error"])}
                for row in rows
            ],
            "value",
        ),
        "velocity_histogram_overflow_pairs": int(
            sum(row["n_test_overflow"] for row in rows)
        ),
    }
    summary["by_box"] = {
        str(ibox): _subset_summary([row for row in rows if row["ibox"] == ibox])
        for ibox in configuration["iboxes"]
    }
    pair_labels = sorted({(row["mass1"], row["mass2"]) for row in rows})
    summary["by_mass_pair"] = {
        f"M{mass1}_M{mass2}": _subset_summary(
            [
                row
                for row in rows
                if row["mass1"] == mass1 and row["mass2"] == mass2
            ]
        )
        for mass1, mass2 in pair_labels
    }
    radius_ranges = (
        (0.0, 15.0),
        (15.0, 30.0),
        (30.0, 60.0),
        (60.0, 100.0),
        (100.0, 150.0),
    )
    summary["by_radius_range"] = {
        f"{lower:g}-{upper:g}": _subset_summary(
            [
                row
                for row in rows
                if row["r_center"] >= lower and row["r_center"] < upper
            ]
        )
        for lower, upper in radius_ranges
    }
    mu_edges = configuration["mu_edges"]
    summary["by_mu_bin"] = {
        f"{lower:g}-{upper:g}": _subset_summary(
            [
                row
                for row in rows
                if np.isclose(row["mu_lo"], lower)
                and np.isclose(row["mu_hi"], upper)
            ]
        )
        for lower, upper in zip(mu_edges[:-1], mu_edges[1:])
    }
    return summary


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("validation produced no scoreable cells")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_stacked_moments(
    *,
    path: Path,
    tensor_sums: np.ndarray,
    pair_indices: np.ndarray,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
) -> None:
    result = _moments_from_tensor_sums(tensor_sums)
    n_mass = mass_edges.size - 1
    n_radius = r_edges.size - 1
    fields: dict[str, np.ndarray] = {}
    for name in ("D", "m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04"):
        triangular = np.asarray(getattr(result, name))
        full = np.full((n_mass, n_mass, n_radius), np.nan)
        for pair, (mass1, mass2) in enumerate(pair_indices):
            full[mass1, mass2] = triangular[pair]
            full[mass2, mass1] = triangular[pair]
        fields[name] = full
    np.savez_compressed(
        path,
        r=0.5 * (r_edges[:-1] + r_edges[1:]),
        r_edges=r_edges,
        logM=0.5 * (mass_edges[:-1] + mass_edges[1:]),
        mass_edges=mass_edges,
        **fields,
    )


def _plot_summary(path: Path, rows: list[dict[str, Any]], r_edges: np.ndarray) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; skipping summary plot", flush=True)
        return
    centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    feasible_fraction = np.full(centers.shape, np.nan)
    delta_nll = np.full(centers.shape, np.nan)
    delta_tv = np.full(centers.shape, np.nan)
    for index, center in enumerate(centers):
        selected = [row for row in rows if np.isclose(row["r_center"], center)]
        if not selected:
            continue
        weights = np.asarray([row["n_test_hist"] for row in selected], dtype=float)
        feasible = np.asarray([row["nig_feasible"] for row in selected], dtype=bool)
        feasible_fraction[index] = np.sum(weights[feasible]) / np.sum(weights)
        delta_nll[index] = _weighted_mean(
            selected,
            "delta_nll_gaussian_minus_closure",
            feasible,
        )
        delta_tv[index] = _weighted_mean(
            selected,
            "delta_tv_gaussian_minus_closure",
            feasible,
        )
    figure, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(centers, feasible_fraction, marker="o", ms=3)
    axes[0].set_ylabel("NIG-feasible pair fraction")
    axes[0].set_ylim(-0.02, 1.02)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].plot(centers, delta_nll, marker="o", ms=3)
    axes[1].set_ylabel(r"NLL$_G$ - NLL$_{NIG}$ [nat/pair]")
    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].plot(centers, delta_tv, marker="o", ms=3)
    axes[2].set_ylabel(r"TV$_G$ - TV$_{NIG}$")
    axes[2].set_xlabel(r"$r$ [$h^{-1}$ Mpc]")
    figure.suptitle("DEGRACE leave-one-box-out velocity-PDF validation")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gravity", default="LCDM")
    parser.add_argument("--redshift", type=float, default=0.25)
    parser.add_argument("--imodel", type=int, default=0)
    parser.add_argument("--ibox-start", type=int, default=1)
    parser.add_argument("--ibox-end", type=int, default=10)
    parser.add_argument("--anchors-per-mass-bin", type=int, default=64)
    parser.add_argument("--max-neighbors-per-anchor", type=int, default=30000)
    parser.add_argument("--n-mu", type=int, default=8)
    parser.add_argument("--velocity-min", type=float, default=-4000.0)
    parser.add_argument("--velocity-max", type=float, default=4000.0)
    parser.add_argument("--velocity-bin-width", type=float, default=25.0)
    parser.add_argument("--min-train-pairs", type=int, default=1000)
    parser.add_argument("--min-test-pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=260716)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.ibox_end < args.ibox_start:
        parser.error("--ibox-end must be >= --ibox-start")
    if args.anchors_per_mass_bin <= 0:
        parser.error("--anchors-per-mass-bin must be positive")
    if args.max_neighbors_per_anchor <= 0:
        parser.error("--max-neighbors-per-anchor must be positive")
    if args.n_mu <= 0:
        parser.error("--n-mu must be positive")
    if args.velocity_max <= args.velocity_min or args.velocity_bin_width <= 0.0:
        parser.error("velocity limits and bin width are invalid")
    if args.min_train_pairs <= 0 or args.min_test_pairs <= 0:
        parser.error("minimum pair counts must be positive")
    return args


def main() -> None:
    args = _parse_args()
    iboxes = list(range(args.ibox_start, args.ibox_end + 1))
    if len(iboxes) < 2:
        raise ValueError("leave-one-box-out validation requires at least two boxes")
    mass_edges = _validate_edges(
        "mass_edges",
        np.asarray(hc_config.MASS_BIN_EDGES, dtype=float),
    )
    r_edges = _validate_edges("r_edges", np.asarray(hc_config.VEL_R_EDGES))
    mu_edges = np.linspace(0.0, 1.0, args.n_mu + 1)
    n_velocity = int(
        np.ceil((args.velocity_max - args.velocity_min) / args.velocity_bin_width)
    )
    velocity_edges = np.linspace(
        args.velocity_min,
        args.velocity_max,
        n_velocity + 1,
    )
    if args.output_dir is None:
        args.output_dir = Path("validation") / "degrace_velocity_nig" / (
            f"{args.gravity}_z{args.redshift:.2f}_m{args.imodel}_"
            f"b{args.ibox_start}-{args.ibox_end}"
        )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    boxes = []
    pair_indices = None
    for ibox in iboxes:
        sampled = _load_or_sample_box(
            ibox=ibox,
            args=args,
            output_dir=output_dir,
            mass_edges=mass_edges,
            r_edges=r_edges,
            mu_edges=mu_edges,
            velocity_edges=velocity_edges,
        )
        if pair_indices is None:
            pair_indices = sampled["pair_indices"]
        elif not np.array_equal(pair_indices, sampled["pair_indices"]):
            raise ValueError("mass-pair ordering differs between cached boxes")
        boxes.append(sampled)
    tensor_by_box = np.asarray([box["tensor_sums"] for box in boxes])
    los_by_box = np.asarray([box["los_sums"] for box in boxes])
    histogram_by_box = np.asarray([box["histogram"] for box in boxes])
    overflow_by_box = np.asarray([box["overflow"] for box in boxes])
    total_tensor = np.sum(tensor_by_box, axis=0)

    rows: list[dict[str, Any]] = []
    for index, ibox in enumerate(iboxes):
        print(f"scoring leave-one-out box {ibox}", flush=True)
        rows.extend(
            _score_fold(
                ibox=ibox,
                train_tensor=total_tensor - tensor_by_box[index],
                heldout_los=los_by_box[index],
                heldout_histogram=histogram_by_box[index],
                heldout_overflow=overflow_by_box[index],
                pair_indices=pair_indices,
                mass_edges=mass_edges,
                r_edges=r_edges,
                mu_edges=mu_edges,
                velocity_edges=velocity_edges,
                min_train_pairs=args.min_train_pairs,
                min_test_pairs=args.min_test_pairs,
            )
        )
    configuration = {
        "gravity": args.gravity,
        "redshift": args.redshift,
        "imodel": args.imodel,
        "iboxes": iboxes,
        "anchors_per_mass_bin": args.anchors_per_mass_bin,
        "max_neighbors_per_anchor": args.max_neighbors_per_anchor,
        "mass_edges": mass_edges.tolist(),
        "r_edges": r_edges.tolist(),
        "mu_edges": mu_edges.tolist(),
        "velocity_edges": velocity_edges.tolist(),
        "min_train_pairs": args.min_train_pairs,
        "min_test_pairs": args.min_test_pairs,
        "seed": args.seed,
        "catalogue_loader": "halocat.io.read_catalogue",
        "pair_estimator": "uniform_anchor_periodic_neighbor_sample",
        "validation": "leave_one_box_out",
    }
    summary = _summarize(rows, configuration)
    pooled = _moments_from_tensor_sums(total_tensor)
    valid_pooled = np.asarray(pooled.valid, dtype=bool)
    summary["sampled_tensor_pairs"] = int(np.sum(total_tensor[..., 0]))
    summary["stacked_moment_diagnostics"] = {
        "valid_mass_pair_radius_bins": int(np.count_nonzero(valid_pooled)),
        "total_mass_pair_radius_bins": int(valid_pooled.size),
        "fraction_with_negative_m10": float(
            np.mean(np.asarray(pooled.m10)[valid_pooled] < 0.0)
        ),
        "m10_min_km_per_s": float(np.nanmin(pooled.m10)),
        "m10_max_km_per_s": float(np.nanmax(pooled.m10)),
        "c20_min_km2_per_s2": float(np.nanmin(pooled.c20)),
        "c02_min_km2_per_s2": float(np.nanmin(pooled.c02)),
        "c40_min_km4_per_s4": float(np.nanmin(pooled.c40)),
        "c22_min_km4_per_s4": float(np.nanmin(pooled.c22)),
        "c04_min_km4_per_s4": float(np.nanmin(pooled.c04)),
    }
    _write_rows(output_dir / "leave_one_box_out_cells.csv", rows)
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    _write_stacked_moments(
        path=output_dir / "stacked_halo_moments.npz",
        tensor_sums=total_tensor,
        pair_indices=pair_indices,
        mass_edges=mass_edges,
        r_edges=r_edges,
    )
    if not args.no_plots:
        _plot_summary(output_dir / "summary.png", rows, r_edges)
    print(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False),
        flush=True,
    )
    print(f"wrote validation products to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
