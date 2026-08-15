#!/usr/bin/env python3
"""Populate DEGRACE haloes with HOD galaxies and validate velocity moments.

This is an end-to-end mock-versus-halo-model closure test.  It uses the
DEGRACE halo-pair caches made by ``validate_degrace_velocity_nig.py`` as
empirical inputs for ``1 + xi_hh`` and for the conditional halo velocity
moments.  It then independently

* draws a Zheng HOD realization in every halo catalogue;
* samples an NFW satellite position and independent Gaussian central/satellite
  residual velocities;
* measures ordered ``cc``, ``cs``, ``sc``, and ``ss`` pair moments through
  fourth order; and
* compares them with :meth:`annyun.HaloModel.galaxy_velocity_moments`.

The two-halo comparison uses the documented fast host-centre, point-profile
approximation and is scored only above the configurable minimum separation.
Within-host moments are measured by exact enumeration and compared with the
analytic isotropic-Gaussian relations; no halo bulk velocity is added there.

Run the requested fiducial validation with

    micromamba run -n cosemu python3 \
        scripts/validate_degrace_hod_velocity_moments.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from annyun import HaloModel
from annyun._consistency import _fiducial_cosmo
from annyun.hod import HOD, ZhengHOD
from annyun.populate import populate_hod
from annyun.profiles import NFWProfile
from annyun.velocity_moments import (
    GaussianVelocityBias,
    TabulatedHaloPairMoments,
    moments_from_densities,
)
from halocat import config as hc_config
from halocat.io import read_catalogue


CHANNELS = ("cc", "cs", "sc", "ss")
TERMS = ("1h", "2h")
TENSOR_FIELDS = (
    "D",
    "J10",
    "J20",
    "J02",
    "J30",
    "J12",
    "J40",
    "J22",
    "J04",
)
MOMENT_FIELDS = (
    "D",
    "m10",
    "c20",
    "c02",
    "c30",
    "c12",
    "c40",
    "c22",
    "c04",
)
HOD_FIELDS = ("N_c", "N_s", "NcNs", "NsNs_minus_1")


def _validate_edges(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if (
        array.ndim != 1
        or array.size < 2
        or np.any(~np.isfinite(array))
        or np.any(np.diff(array) <= 0.0)
    ):
        raise ValueError(f"{name} must be a finite, strictly increasing 1D grid")
    return array


def _shell_volumes(r_edges: np.ndarray) -> np.ndarray:
    edges = _validate_edges("r_edges", r_edges)
    return (4.0 * np.pi / 3.0) * (edges[1:] ** 3 - edges[:-1] ** 3)


def _catalogue_path(gravity: str, redshift: float, imodel: int, ibox: int) -> Path:
    snapnum = hc_config.snapnum_for_redshift(redshift, imodel)
    return Path(hc_config.get_catalogue_path(gravity, imodel, ibox, snapnum))


def _pair_values(
    displacement: np.ndarray,
    delta_velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return separation, radial velocity, and one signed transverse component."""
    separation = np.linalg.norm(displacement, axis=1)
    valid = separation > 0.0
    displacement = displacement[valid]
    delta_velocity = delta_velocity[valid]
    separation = separation[valid]
    radial_unit = displacement / separation[:, None]
    radial_velocity = np.einsum("ij,ij->i", delta_velocity, radial_unit)

    sin_theta = np.hypot(radial_unit[:, 0], radial_unit[:, 1])
    transverse_unit = np.zeros_like(radial_unit)
    regular = sin_theta > 1.0e-14
    transverse_unit[regular, 0] = (
        radial_unit[regular, 2] * radial_unit[regular, 0] / sin_theta[regular]
    )
    transverse_unit[regular, 1] = (
        radial_unit[regular, 2] * radial_unit[regular, 1] / sin_theta[regular]
    )
    transverse_unit[regular, 2] = -sin_theta[regular]
    transverse_unit[~regular, 0] = 1.0
    transverse_velocity = np.einsum(
        "ij,ij->i", delta_velocity, transverse_unit
    )
    return separation, radial_velocity, transverse_velocity


def _accumulate_raw(
    destination: np.ndarray,
    *,
    separation: np.ndarray,
    radial_velocity: np.ndarray,
    transverse_velocity: np.ndarray,
    r_edges: np.ndarray,
    factor: float = 1.0,
) -> None:
    radius_bin = np.searchsorted(r_edges, separation, side="right") - 1
    valid = (radius_bin >= 0) & (radius_bin < destination.shape[0])
    if not np.any(valid):
        return
    radius_bin = radius_bin[valid]
    radial_velocity = radial_velocity[valid]
    transverse_velocity = transverse_velocity[valid]
    weights = (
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
    for field, weight in enumerate(weights):
        values = np.bincount(
            radius_bin,
            weights=weight,
            minlength=destination.shape[0],
        )
        destination[:, field] += factor * values


def _measure_one_halo_raw(
    galaxies: dict[str, np.ndarray],
    *,
    box_size: float,
    r_edges: np.ndarray,
) -> np.ndarray:
    """Exactly enumerate ordered same-host ``cs``, ``sc``, and ``ss`` pairs."""
    n_radius = r_edges.size - 1
    output = np.zeros((len(CHANNELS), n_radius, len(TENSOR_FIELDS)))
    position = np.column_stack([galaxies[name] for name in ("x", "y", "z")])
    velocity = np.column_stack([galaxies[name] for name in ("vx", "vy", "vz")])
    gtype = np.asarray(galaxies["gtype"], dtype=np.int8)
    host = np.asarray(galaxies["host_idx"], dtype=np.int64)
    n_host = int(host.max(initial=-1)) + 1

    central_index = np.full(n_host, -1, dtype=np.int64)
    centrals = np.flatnonzero(gtype == 0)
    central_index[host[centrals]] = centrals
    satellites = np.flatnonzero(gtype == 1)
    central_for_satellite = central_index[host[satellites]]
    if np.any(central_for_satellite < 0):
        raise ValueError("a satellite without a same-host central was generated")

    displacement = position[satellites] - position[central_for_satellite]
    displacement -= box_size * np.round(displacement / box_size)
    delta_velocity = velocity[satellites] - velocity[central_for_satellite]
    separation, radial, transverse = _pair_values(displacement, delta_velocity)
    for channel in (1, 2):
        _accumulate_raw(
            output[channel],
            separation=separation,
            radial_velocity=radial,
            transverse_velocity=transverse,
            r_edges=r_edges,
        )

    if satellites.size:
        order = np.argsort(host[satellites], kind="stable")
        sorted_satellites = satellites[order]
        sorted_hosts = host[sorted_satellites]
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_hosts)) + 1, satellites.size]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            count = int(stop - start)
            if count < 2:
                continue
            group = sorted_satellites[start:stop]
            first, second = np.triu_indices(count, k=1)
            displacement = position[group[second]] - position[group[first]]
            displacement -= box_size * np.round(displacement / box_size)
            delta_velocity = velocity[group[second]] - velocity[group[first]]
            separation, radial, transverse = _pair_values(
                displacement, delta_velocity
            )
            _accumulate_raw(
                output[3],
                separation=separation,
                radial_velocity=radial,
                transverse_velocity=transverse,
                r_edges=r_edges,
                factor=2.0,
            )
    return output


def _measure_two_halo_raw(
    galaxies: dict[str, np.ndarray],
    *,
    box_size: float,
    r_edges: np.ndarray,
    anchors_per_type: int,
    max_neighbors_per_anchor: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ordered cross-host galaxy pairs from uniform type-specific anchors."""
    n_radius = r_edges.size - 1
    output = np.zeros((len(CHANNELS), n_radius, len(TENSOR_FIELDS)))
    position = np.column_stack([galaxies[name] for name in ("x", "y", "z")])
    velocity = np.column_stack([galaxies[name] for name in ("vx", "vy", "vz")])
    gtype = np.asarray(galaxies["gtype"], dtype=np.int8)
    host = np.asarray(galaxies["host_idx"], dtype=np.int64)
    tree = cKDTree(position, boxsize=box_size)
    rng = np.random.default_rng(seed)
    anchor_counts = np.zeros(2, dtype=int)
    maximum_radius = float(r_edges[-1])

    for type1 in (0, 1):
        candidates = np.flatnonzero(gtype == type1)
        size = min(int(anchors_per_type), candidates.size)
        if size == 0:
            continue
        anchors = rng.choice(candidates, size=size, replace=False)
        anchor_counts[type1] = size
        for anchor in anchors:
            neighbor = np.asarray(
                tree.query_ball_point(position[anchor], maximum_radius), dtype=int
            )
            if neighbor.size > max_neighbors_per_anchor:
                raise RuntimeError(
                    f"anchor has {neighbor.size} neighbours, exceeding "
                    f"max_neighbors_per_anchor={max_neighbors_per_anchor}; "
                    "increase the limit rather than silently subsampling"
                )
            keep = host[neighbor] != host[anchor]
            neighbor = neighbor[keep]
            if neighbor.size == 0:
                continue
            displacement = position[neighbor] - position[anchor]
            displacement -= box_size * np.round(displacement / box_size)
            delta_velocity = velocity[neighbor] - velocity[anchor]
            separation, radial, transverse = _pair_values(
                displacement, delta_velocity
            )
            # _pair_values can only remove exact zero-separation pairs. Apply
            # the same mask to the neighbour types without guessing axes.
            nonzero = np.linalg.norm(displacement, axis=1) > 0.0
            type2 = gtype[neighbor][nonzero]
            for neighbor_type in (0, 1):
                selected = type2 == neighbor_type
                channel = 2 * type1 + neighbor_type
                _accumulate_raw(
                    output[channel],
                    separation=separation[selected],
                    radial_velocity=radial[selected],
                    transverse_velocity=transverse[selected],
                    r_edges=r_edges,
                )
    return output, anchor_counts


def _raw_to_density(
    one_halo_raw: np.ndarray,
    two_halo_raw: np.ndarray,
    *,
    number_by_type: np.ndarray,
    anchor_counts: np.ndarray,
    box_size: float,
    r_edges: np.ndarray,
) -> np.ndarray:
    """Convert counts and moment sums to ordered physical density fields."""
    shell_volume = _shell_volumes(r_edges)
    output = np.zeros((len(TERMS), len(CHANNELS), shell_volume.size, len(TENSOR_FIELDS)))
    output[0] = one_halo_raw / (box_size**3 * shell_volume[None, :, None])
    for channel in range(len(CHANNELS)):
        type1 = channel // 2
        if anchor_counts[type1] == 0:
            continue
        anchor_weight = (
            number_by_type[type1]
            / box_size**3
            / float(anchor_counts[type1])
        )
        output[1, channel] = (
            two_halo_raw[channel]
            * anchor_weight
            / shell_volume[:, None]
        )
    if np.any(~np.isfinite(output)) or np.any(output[..., 0] < 0.0):
        raise ValueError("measured pair-density fields are invalid")
    return output


def _density_moments(density: np.ndarray) -> dict[str, np.ndarray]:
    result = moments_from_densities(
        density[..., 0],
        density[..., 1],
        density[..., 2],
        density[..., 3],
        J30=density[..., 4],
        J12=density[..., 5],
        J40=density[..., 6],
        J22=density[..., 7],
        J04=density[..., 8],
        tolerance=1.0e-9,
        allow_signed_density=True,
        pair_channel="degrace_mock",
        halo_term="measured",
        assumptions={"estimator": "periodic_ordered_pair_density"},
    )
    return {name: np.asarray(getattr(result, name)) for name in MOMENT_FIELDS}


def _jackknife_moments(
    density_by_box: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    n_box = density_by_box.shape[0]
    mean_density = density_by_box.mean(axis=0)
    mean = _density_moments(mean_density)
    if n_box < 2:
        return mean, {name: np.full_like(value, np.nan) for name, value in mean.items()}
    total = density_by_box.sum(axis=0)
    leave_one_out = [
        _density_moments((total - density_by_box[index]) / (n_box - 1))
        for index in range(n_box)
    ]
    sem = {}
    for name, value in mean.items():
        samples = np.stack([sample[name] for sample in leave_one_out])
        difference = samples - value
        sem[name] = np.sqrt((n_box - 1.0) / n_box * np.nansum(difference**2, axis=0))
    return mean, sem


def _jackknife_sem_from_leave_one_out(
    mean: dict[str, np.ndarray],
    leave_one_out_density: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calculate delete-one-box errors for precomputed theory densities."""
    n_box = leave_one_out_density.shape[0]
    if n_box < 2:
        return {name: np.full_like(value, np.nan) for name, value in mean.items()}
    samples = [_density_moments(value) for value in leave_one_out_density]
    return {
        name: np.sqrt(
            (n_box - 1.0)
            / n_box
            * np.nansum(
                (np.stack([sample[name] for sample in samples]) - value) ** 2,
                axis=0,
            )
        )
        for name, value in mean.items()
    }


@dataclass(frozen=True)
class _BinnedHOD(HOD):
    """Exact per-bin occupation averages used by the discrete validation grid."""

    logM: np.ndarray
    values: np.ndarray

    def _field(self, logM: np.ndarray, field: int) -> np.ndarray:
        requested = np.asarray(logM, dtype=float)
        if requested.shape != self.logM.shape or not np.allclose(
            requested, self.logM, rtol=0.0, atol=1.0e-12
        ):
            raise ValueError("binned validation HOD does not interpolate or extrapolate")
        return self.values[field]

    def N_c(self, logM):
        return self._field(logM, 0)

    def N_s(self, logM):
        return self._field(logM, 1)

    def NcNs(self, logM):
        return self._field(logM, 2)

    def NsNs_minus_1(self, logM):
        return self._field(logM, 3)


def _trapezoid_weights(coordinate: np.ndarray) -> np.ndarray:
    coordinate = np.asarray(coordinate, dtype=float)
    weights = np.empty_like(coordinate)
    weights[0] = 0.5 * (coordinate[1] - coordinate[0])
    weights[-1] = 0.5 * (coordinate[-1] - coordinate[-2])
    if coordinate.size > 2:
        weights[1:-1] = 0.5 * (coordinate[2:] - coordinate[:-2])
    return weights


def _halo_inputs(
    halo_caches: list[dict[str, np.ndarray]],
    galaxy_caches: list[dict[str, np.ndarray]],
    *,
    selected_boxes: np.ndarray,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
    box_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Assemble explicit dn/dlogM, actual pair factor, halo moments, and HOD."""
    n_mass = mass_edges.size - 1
    log_mass = 0.5 * (mass_edges[:-1] + mass_edges[1:])
    halo_counts_by_box = np.stack(
        [halo_caches[index]["halo_counts"] for index in selected_boxes]
    )
    halo_counts = halo_counts_by_box.sum(axis=0)
    number_density = halo_counts / (selected_boxes.size * box_size**3)
    dn_dlogM = number_density / _trapezoid_weights(log_mass)

    pair_indices = halo_caches[int(selected_boxes[0])]["pair_indices"]
    tensor = np.stack(
        [halo_caches[index]["tensor_sums"] for index in selected_boxes]
    )
    tensor_sum = tensor.sum(axis=0)
    shell_volume = _shell_volumes(r_edges)
    pair_factor = np.zeros((n_mass, n_mass, shell_volume.size))
    fields = {
        name: np.zeros_like(pair_factor)
        for name in ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")
    }
    pair_moments = _density_moments(tensor_sum[None, ...])

    for pair, (mass1, mass2) in enumerate(pair_indices):
        mass1 = int(mass1)
        mass2 = int(mass2)
        denominator = np.zeros(shell_volume.size)
        for local, box_index in enumerate(selected_boxes):
            anchors = halo_caches[int(box_index)]["anchor_counts"][mass1]
            possible = halo_counts_by_box[local, mass2]
            if mass1 == mass2:
                possible = max(int(possible) - 1, 0)
            denominator += anchors * possible / box_size**3 * shell_volume
        np.divide(
            tensor_sum[pair, :, 0],
            denominator,
            out=pair_factor[mass1, mass2],
            where=denominator > 0.0,
        )
        pair_factor[mass2, mass1] = pair_factor[mass1, mass2]
        for name in fields:
            values = pair_moments[name][0, pair]
            values = np.where(np.isfinite(values), values, 0.0)
            fields[name][mass1, mass2] = values
            fields[name][mass2, mass1] = values

    hod_sum = np.stack(
        [galaxy_caches[index]["hod_sums"] for index in selected_boxes]
    ).sum(axis=0)
    hod_values = np.divide(
        hod_sum,
        halo_counts[None, :],
        out=np.zeros_like(hod_sum),
        where=halo_counts[None, :] > 0,
    )
    if np.any(pair_factor < 0.0) or np.any(~np.isfinite(pair_factor)):
        raise ValueError("empirical halo pair factor must be finite and non-negative")
    return log_mass, dn_dlogM, pair_factor, fields, hod_values


def _theory_density(
    halo_caches: list[dict[str, np.ndarray]],
    galaxy_caches: list[dict[str, np.ndarray]],
    *,
    selected_boxes: np.ndarray,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
    box_size: float,
    cosmo,
    redshift: float,
    profile: NFWProfile,
    sigma_vir: float,
    alpha_c: float,
    alpha_s: float,
) -> np.ndarray:
    log_mass, dn_dlogM, pair_factor, halo_fields, hod_values = _halo_inputs(
        halo_caches,
        galaxy_caches,
        selected_boxes=selected_boxes,
        mass_edges=mass_edges,
        r_edges=r_edges,
        box_size=box_size,
    )
    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="r is not log-spaced; mcfit expects log spacing",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore", message="input must be log-spaced", category=UserWarning
        )
        warnings.filterwarnings(
            "ignore", message="use backend='jax' if desired", category=UserWarning
        )
        model = HaloModel(
            cosmo=cosmo,
            z=redshift,
            logM=log_mass,
            dn_dlogM=dn_dlogM,
            r=r,
            xi_hh=pair_factor - 1.0,
            profile=profile,
            two_halo_profile="point",
        )
    provider = TabulatedHaloPairMoments(
        r=r,
        logM=log_mass,
        **halo_fields,
    )
    velocity_bias = GaussianVelocityBias(
        sigma_vir=lambda value: np.full_like(value, sigma_vir),
        alpha_c=alpha_c,
        alpha_s=alpha_s,
    )
    result = model.galaxy_velocity_moments(
        _BinnedHOD(logM=log_mass, values=hod_values),
        provider,
        velocity_bias,
        profile_geometry="host_center",
        numerical_tolerance=1.0e-9,
    )
    output = np.zeros((len(TERMS), len(CHANNELS), r.size, len(TENSOR_FIELDS)))
    for term_index, term_name in enumerate(("one_halo", "two_halo")):
        channels = getattr(result, term_name)
        for channel_index, channel_name in enumerate(CHANNELS):
            channel = channels.channel(channel_name)
            for field_index, field_name in enumerate(TENSOR_FIELDS):
                output[term_index, channel_index, :, field_index] = getattr(
                    channel, field_name
                )
    return output


def _load_halo_cache(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"missing halo-pair cache {path}; first run "
            "scripts/validate_degrace_velocity_nig.py"
        )
    with np.load(path, allow_pickle=False) as cached:
        signature = json.loads(str(cached["signature_json"].item()))
        values = {
            name: cached[name].copy()
            for name in (
                "halo_counts",
                "tensor_sums",
                "anchor_counts",
                "pair_indices",
            )
        }
    return values, signature


def _population_signature(
    *,
    path: Path,
    ibox: int,
    args: argparse.Namespace,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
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
        "anchors_per_type": args.anchors_per_type,
        "max_neighbors_per_anchor": args.max_neighbors_per_anchor,
        "hod": {
            "logMcut": args.logMcut,
            "logM1": args.logM1,
            "alpha": args.alpha,
            "sigma": args.sigma,
            "kappa": args.kappa,
        },
        "velocity_bias": {
            "sigma_vir": args.sigma_vir,
            "alpha_c": args.alpha_c,
            "alpha_s": args.alpha_s,
        },
        "profile": {"name": "NFWProfile", "c_model": "duffy08", "halo_def": "200m"},
        "population_seed": args.seed + ibox,
        "pair_seed": args.seed + 100_000 + ibox,
    }


def _load_catalogue(
    path: Path,
    *,
    mass_edges: np.ndarray,
    box_size: float,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    columns = ["x", "y", "z", "vx", "vy", "vz", hc_config.MASS_COLUMN]
    data = read_catalogue(str(path), columns=columns)
    mass = np.asarray(data[hc_config.MASS_COLUMN], dtype=float)
    if np.any(~np.isfinite(mass)) or np.any(mass <= 0.0):
        raise ValueError(f"{path} contains invalid halo masses")
    log_mass_all = np.log10(mass)
    selected = (log_mass_all >= mass_edges[0]) & (log_mass_all < mass_edges[-1])
    log_mass = log_mass_all[selected]
    halos = {
        name: np.asarray(data[name], dtype=float)[selected]
        for name in ("x", "y", "z", "vx", "vy", "vz")
    }
    halos["x"] %= box_size
    halos["y"] %= box_size
    halos["z"] %= box_size
    halos["Mtot"] = mass[selected]
    if any(np.any(~np.isfinite(value)) for value in halos.values()):
        raise ValueError(f"{path} contains non-finite selected halo fields")
    del data, mass, log_mass_all, selected
    gc.collect()
    return halos, log_mass


def _hod_bin_sums(
    hod: ZhengHOD,
    log_mass: np.ndarray,
    mass_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mass_bin = np.searchsorted(mass_edges, log_mass, side="right") - 1
    n_mass = mass_edges.size - 1
    counts = np.bincount(mass_bin, minlength=n_mass).astype(np.int64)
    fields = (
        hod.N_c(log_mass),
        hod.N_s(log_mass),
        hod.NcNs(log_mass),
        hod.NsNs_minus_1(log_mass),
    )
    sums = np.stack(
        [np.bincount(mass_bin, weights=value, minlength=n_mass) for value in fields]
    )
    return counts, sums


def _load_or_populate_and_measure(
    *,
    ibox: int,
    args: argparse.Namespace,
    output_dir: Path,
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
    hod: ZhengHOD,
    profile: NFWProfile,
    cosmo,
) -> dict[str, np.ndarray]:
    path = _catalogue_path(args.gravity, args.redshift, args.imodel, ibox)
    if not path.exists():
        raise FileNotFoundError(path)
    signature = _population_signature(
        path=path,
        ibox=ibox,
        args=args,
        mass_edges=mass_edges,
        r_edges=r_edges,
    )
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    measured_path = cache_dir / f"galaxy_pair_sums_box_{ibox}.npz"
    if measured_path.exists() and not args.overwrite_cache:
        with np.load(measured_path, allow_pickle=False) as cached:
            stored = json.loads(str(cached["signature_json"].item()))
            if stored == signature:
                print(f"box {ibox}: loading {measured_path}", flush=True)
                return {
                    name: cached[name].copy()
                    for name in (
                        "density_sums",
                        "raw_pair_counts",
                        "halo_counts",
                        "hod_sums",
                        "number_by_type",
                        "anchor_counts",
                    )
                }

    galaxy_path = cache_dir / f"hod_galaxies_box_{ibox}.npz"
    galaxies = None
    halo_counts = None
    hod_sums = None
    if galaxy_path.exists() and not args.overwrite_cache:
        with np.load(galaxy_path, allow_pickle=False) as cached:
            stored = json.loads(str(cached["signature_json"].item()))
            if stored == signature:
                print(f"box {ibox}: loading populated catalogue {galaxy_path}", flush=True)
                galaxies = {
                    name: cached[name].copy()
                    for name in ("x", "y", "z", "vx", "vy", "vz", "gtype", "host_idx")
                }
                halo_counts = cached["halo_counts"].copy()
                hod_sums = cached["hod_sums"].copy()

    if galaxies is None:
        print(f"box {ibox}: loading {path} through halocat", flush=True)
        halos, log_mass = _load_catalogue(
            path, mass_edges=mass_edges, box_size=float(hc_config.BOX_SIZE)
        )
        halo_counts, hod_sums = _hod_bin_sums(hod, log_mass, mass_edges)
        velocity_bias = GaussianVelocityBias(
            sigma_vir=lambda value: np.full_like(value, args.sigma_vir),
            alpha_c=args.alpha_c,
            alpha_s=args.alpha_s,
        )
        galaxies = populate_hod(
            halos,
            hod,
            profile,
            cosmo,
            z=args.redshift,
            box_size=float(hc_config.BOX_SIZE),
            rng=np.random.default_rng(args.seed + ibox),
            velocity_dispersions=velocity_bias,
        )
        print(
            f"box {ibox}: populated {galaxies['gtype'].size:,} galaxies "
            f"({np.count_nonzero(galaxies['gtype'] == 0):,} centrals, "
            f"{np.count_nonzero(galaxies['gtype'] == 1):,} satellites)",
            flush=True,
        )
        del halos, log_mass
        gc.collect()
        if not args.no_save_catalogues:
            temporary = galaxy_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                signature_json=json.dumps(signature, sort_keys=True),
                halo_counts=halo_counts,
                hod_sums=hod_sums,
                **galaxies,
            )
            os.replace(temporary, galaxy_path)

    one_halo_raw = _measure_one_halo_raw(
        galaxies,
        box_size=float(hc_config.BOX_SIZE),
        r_edges=r_edges,
    )
    two_halo_raw, anchor_counts = _measure_two_halo_raw(
        galaxies,
        box_size=float(hc_config.BOX_SIZE),
        r_edges=r_edges,
        anchors_per_type=args.anchors_per_type,
        max_neighbors_per_anchor=args.max_neighbors_per_anchor,
        seed=args.seed + 100_000 + ibox,
    )
    number_by_type = np.bincount(galaxies["gtype"], minlength=2).astype(int)
    density_sums = _raw_to_density(
        one_halo_raw,
        two_halo_raw,
        number_by_type=number_by_type,
        anchor_counts=anchor_counts,
        box_size=float(hc_config.BOX_SIZE),
        r_edges=r_edges,
    )
    raw_pair_counts = np.stack([one_halo_raw[..., 0], two_halo_raw[..., 0]])
    print(
        f"box {ibox}: exact 1h pairs={int(one_halo_raw[..., 0].sum()):,}; "
        f"sampled 2h pairs={int(two_halo_raw[..., 0].sum()):,}",
        flush=True,
    )
    values = {
        "density_sums": density_sums,
        "raw_pair_counts": raw_pair_counts,
        "halo_counts": np.asarray(halo_counts),
        "hod_sums": np.asarray(hod_sums),
        "number_by_type": number_by_type,
        "anchor_counts": anchor_counts,
    }
    temporary = measured_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        signature_json=json.dumps(signature, sort_keys=True),
        **values,
    )
    os.replace(temporary, measured_path)
    return values


def _theory_jackknife(
    halo_caches: list[dict[str, np.ndarray]],
    galaxy_caches: list[dict[str, np.ndarray]],
    **kwargs,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    all_boxes = np.arange(len(halo_caches))
    density = _theory_density(
        halo_caches, galaxy_caches, selected_boxes=all_boxes, **kwargs
    )
    mean = _density_moments(density)
    if all_boxes.size < 2:
        empty = np.empty((0, *density.shape))
        return (
            mean,
            {name: np.full_like(value, np.nan) for name, value in mean.items()},
            density,
            empty,
        )
    leave_one_out = []
    leave_one_out_density = []
    for index in all_boxes:
        selected = all_boxes[all_boxes != index]
        fold_density = _theory_density(
            halo_caches, galaxy_caches, selected_boxes=selected, **kwargs
        )
        leave_one_out_density.append(fold_density)
        leave_one_out.append(_density_moments(fold_density))
    sem = {}
    for name, value in mean.items():
        samples = np.stack([sample[name] for sample in leave_one_out])
        sem[name] = np.sqrt(
            (all_boxes.size - 1.0)
            / all_boxes.size
            * np.nansum((samples - value) ** 2, axis=0)
        )
    return mean, sem, density, np.stack(leave_one_out_density)


def _comparison_rows(
    *,
    r: np.ndarray,
    measured: dict[str, np.ndarray],
    measured_sem: dict[str, np.ndarray],
    theory: dict[str, np.ndarray],
    theory_sem: dict[str, np.ndarray],
    raw_pair_counts: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for term_index, term in enumerate(TERMS):
        for channel_index, channel in enumerate(CHANNELS):
            for radius_index, separation in enumerate(r):
                count = int(raw_pair_counts[:, term_index, channel_index, radius_index].sum())
                for name in MOMENT_FIELDS:
                    observed = measured[name][term_index, channel_index, radius_index]
                    expected = theory[name][term_index, channel_index, radius_index]
                    mock_error = measured_sem[name][term_index, channel_index, radius_index]
                    input_error = theory_sem[name][term_index, channel_index, radius_index]
                    combined_error = np.hypot(mock_error, input_error)
                    difference = observed - expected
                    z_score = (
                        difference / combined_error
                        if np.isfinite(combined_error) and combined_error > 0.0
                        else np.nan
                    )
                    scale = max(abs(observed), abs(expected), 1.0e-300)
                    rows.append(
                        {
                            "halo_term": term,
                            "pair_channel": channel,
                            "r": float(separation),
                            "raw_pair_count": count,
                            "field": name,
                            "measured": float(observed),
                            "theory": float(expected),
                            "measured_jackknife_sem": float(mock_error),
                            "halo_input_jackknife_sem": float(input_error),
                            "combined_sem": float(combined_error),
                            "difference": float(difference),
                            "relative_difference": float(difference / scale),
                            "z_score": float(z_score),
                            "within_2sigma": bool(np.isfinite(z_score) and abs(z_score) <= 2.0),
                        }
                    )
    return rows


def _combined_comparison_rows(
    *,
    halo_term: str,
    pair_channel: str,
    r: np.ndarray,
    measured: dict[str, np.ndarray],
    measured_sem: dict[str, np.ndarray],
    theory: dict[str, np.ndarray],
    theory_sem: dict[str, np.ndarray],
    raw_pair_counts: np.ndarray,
) -> list[dict[str, Any]]:
    """Build closure rows after combining raw channel/term densities."""
    rows = []
    for radius_index, separation in enumerate(r):
        count = int(raw_pair_counts[:, radius_index].sum())
        for name in MOMENT_FIELDS:
            observed = measured[name][radius_index]
            expected = theory[name][radius_index]
            mock_error = measured_sem[name][radius_index]
            input_error = theory_sem[name][radius_index]
            combined_error = np.hypot(mock_error, input_error)
            difference = observed - expected
            z_score = (
                difference / combined_error
                if np.isfinite(combined_error) and combined_error > 0.0
                else np.nan
            )
            scale = max(abs(observed), abs(expected), 1.0e-300)
            rows.append(
                {
                    "halo_term": halo_term,
                    "pair_channel": pair_channel,
                    "r": float(separation),
                    "raw_pair_count": count,
                    "field": name,
                    "measured": float(observed),
                    "theory": float(expected),
                    "measured_jackknife_sem": float(mock_error),
                    "halo_input_jackknife_sem": float(input_error),
                    "combined_sem": float(combined_error),
                    "difference": float(difference),
                    "relative_difference": float(difference / scale),
                    "z_score": float(z_score),
                    "within_2sigma": bool(np.isfinite(z_score) and abs(z_score) <= 2.0),
                }
            )
    return rows


def _summarize(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    boxes: list[int],
    mass_edges: np.ndarray,
    r_edges: np.ndarray,
    galaxy_caches: list[dict[str, np.ndarray]],
) -> dict[str, Any]:
    score_fields = {"m10", "c20", "c02"}
    higher_fields = {"c30", "c12", "c40", "c22", "c04"}

    def selected(fields: set[str]) -> list[dict[str, Any]]:
        return [
            row
            for row in rows
            if row["halo_term"] == "2h"
            and row["pair_channel"] in CHANNELS
            and args.comparison_r_min <= row["r"] <= args.comparison_r_max
            and row["field"] in fields
            and row["raw_pair_count"] >= args.minimum_pairs
            and np.isfinite(row["z_score"])
        ]

    core = selected(score_fields)
    higher = selected(higher_fields)
    one_halo = [
        row
        for row in rows
        if row["halo_term"] == "1h"
        and row["pair_channel"] in {"cs", "sc", "ss"}
        and row["field"] in score_fields | higher_fields
        and row["raw_pair_count"] >= args.minimum_one_halo_pairs
        and np.isfinite(row["z_score"])
    ]
    all_galaxy_two_halo = [
        row
        for row in rows
        if row["halo_term"] == "2h"
        and row["pair_channel"] == "all"
        and args.comparison_r_min <= row["r"] <= args.comparison_r_max
        and row["field"] in score_fields | higher_fields
        and row["raw_pair_count"] >= args.minimum_pairs
        and np.isfinite(row["z_score"])
    ]
    pair_density = [
        row
        for row in rows
        if row["halo_term"] == "2h"
        and row["pair_channel"] in (*CHANNELS, "all")
        and args.comparison_r_min <= row["r"] <= args.comparison_r_max
        and row["field"] == "D"
        and row["raw_pair_count"] >= args.minimum_pairs
        and np.isfinite(row["z_score"])
    ]

    def statistics(values: list[dict[str, Any]]) -> dict[str, Any]:
        if not values:
            return {"cells": 0, "fraction_within_2sigma": None, "median_abs_z": None}
        absolute_z = np.abs([row["z_score"] for row in values])
        return {
            "cells": len(values),
            "fraction_within_2sigma": float(np.mean(absolute_z <= 2.0)),
            "median_abs_z": float(np.median(absolute_z)),
            "maximum_abs_z": float(np.max(absolute_z)),
        }

    number_by_type = np.stack([cache["number_by_type"] for cache in galaxy_caches])
    return {
        "configuration": {
            "gravity": args.gravity,
            "redshift": args.redshift,
            "imodel": args.imodel,
            "boxes": boxes,
            "box_size_mpc_over_h": float(hc_config.BOX_SIZE),
            "mass_edges_log10_msun_over_h": mass_edges.tolist(),
            "r_edges_mpc_over_h": r_edges.tolist(),
            "hod": {
                "name": "ZhengHOD",
                "logMcut": args.logMcut,
                "logM1": args.logM1,
                "alpha": args.alpha,
                "sigma": args.sigma,
                "kappa": args.kappa,
            },
            "satellite_profile": "NFWProfile(duffy08, 200m)",
            "velocity_bias": {
                "sigma_vir_km_s": args.sigma_vir,
                "alpha_c": args.alpha_c,
                "alpha_s": args.alpha_s,
                "sigma_c_sq": (args.alpha_c * args.sigma_vir) ** 2,
                "sigma_s_sq": (args.alpha_s * args.sigma_vir) ** 2,
            },
            "profile_geometry": "host_center",
            "two_halo_profile": "point",
            "anchors_per_galaxy_type_per_box": args.anchors_per_type,
            "seed": args.seed,
        },
        "catalogues": {
            "mean_centrals_per_box": float(number_by_type[:, 0].mean()),
            "mean_satellites_per_box": float(number_by_type[:, 1].mean()),
            "total_galaxies": int(number_by_type.sum()),
        },
        "scored_range_mpc_over_h": [args.comparison_r_min, args.comparison_r_max],
        "minimum_sampled_pairs_per_cell": args.minimum_pairs,
        "two_halo_second_order": statistics(core),
        "two_halo_higher_order": statistics(higher),
        "two_halo_all_galaxy_moments": statistics(all_galaxy_two_halo),
        "two_halo_pair_density": statistics(pair_density),
        "one_halo_gaussian_relations": statistics(one_halo),
        "interpretation": (
            "Fractions are diagnostic two-sigma closure rates using quadrature-combined "
            "delete-one-box jackknife errors for the galaxy mock and empirical halo inputs."
        ),
        "limitations": [
            "The two-halo test uses the host-centre, point-satellite approximation.",
            "The empirical halo inputs use broad 0.5-dex mass bins and sampled anchors.",
            "One-halo normalized moments are validated exactly, but the coarse linear "
            "halo-pair radius grid is not suitable for a one-halo profile-density test.",
            "Constant sigma_vir is intentional: it isolates moment algebra from "
            "within-bin velocity-dispersion quadrature error.",
        ],
    }


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gravity", default="LCDM")
    parser.add_argument("--redshift", type=float, default=0.25)
    parser.add_argument("--imodel", type=int, default=0)
    parser.add_argument("--ibox-start", type=int, default=1)
    parser.add_argument("--ibox-end", type=int, default=10)
    parser.add_argument("--logMcut", type=float, default=12.7)
    parser.add_argument("--logM1", type=float, default=13.8)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.3)
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--sigma-vir", type=float, default=250.0)
    parser.add_argument("--alpha-c", type=float, default=0.2)
    parser.add_argument("--alpha-s", type=float, default=1.0)
    parser.add_argument("--anchors-per-type", type=int, default=128)
    parser.add_argument("--max-neighbors-per-anchor", type=int, default=50_000)
    parser.add_argument("--comparison-r-min", type=float, default=15.0)
    parser.add_argument("--comparison-r-max", type=float, default=100.0)
    parser.add_argument("--minimum-pairs", type=int, default=10_000)
    parser.add_argument("--minimum-one-halo-pairs", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=360_717)
    parser.add_argument(
        "--halo-cache-dir",
        type=Path,
        default=Path(
            "validation/degrace_velocity_nig/LCDM_z0.25_m0_b1-10/cache"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "validation/degrace_hod_velocity/LCDM_z0.25_m0_b1-10"
        ),
    )
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--no-save-catalogues", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.ibox_end < args.ibox_start:
        raise ValueError("ibox_end must be greater than or equal to ibox_start")
    boxes = list(range(args.ibox_start, args.ibox_end + 1))
    if args.anchors_per_type <= 0 or args.max_neighbors_per_anchor <= 0:
        raise ValueError("anchor and neighbour limits must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    halo_caches = []
    halo_signatures = []
    for ibox in boxes:
        cache, signature = _load_halo_cache(
            args.halo_cache_dir / f"sampled_pairs_box_{ibox}.npz"
        )
        halo_caches.append(cache)
        halo_signatures.append(signature)
    mass_edges = _validate_edges(
        "mass_edges", np.asarray(halo_signatures[0]["mass_edges"], dtype=float)
    )
    r_edges = _validate_edges(
        "r_edges", np.asarray(halo_signatures[0]["r_edges"], dtype=float)
    )
    for signature in halo_signatures[1:]:
        if signature["mass_edges"] != mass_edges.tolist() or signature["r_edges"] != r_edges.tolist():
            raise ValueError("halo-pair cache grids differ between boxes")

    hod = ZhengHOD(
        logMcut=args.logMcut,
        logM1=args.logM1,
        alpha=args.alpha,
        sigma=args.sigma,
        kappa=args.kappa,
    )
    profile = NFWProfile(c_model="duffy08", halo_def="200m")
    cosmo = _fiducial_cosmo(args.gravity, args.imodel)
    galaxy_caches = [
        _load_or_populate_and_measure(
            ibox=ibox,
            args=args,
            output_dir=args.output_dir,
            mass_edges=mass_edges,
            r_edges=r_edges,
            hod=hod,
            profile=profile,
            cosmo=cosmo,
        )
        for ibox in boxes
    ]
    density_by_box = np.stack([cache["density_sums"] for cache in galaxy_caches])
    raw_pair_counts = np.stack([cache["raw_pair_counts"] for cache in galaxy_caches])
    measured, measured_sem = _jackknife_moments(density_by_box)
    theory, theory_sem, theory_density, theory_leave_one_out_density = _theory_jackknife(
        halo_caches,
        galaxy_caches,
        mass_edges=mass_edges,
        r_edges=r_edges,
        box_size=float(hc_config.BOX_SIZE),
        cosmo=cosmo,
        redshift=args.redshift,
        profile=profile,
        sigma_vir=args.sigma_vir,
        alpha_c=args.alpha_c,
        alpha_s=args.alpha_s,
    )
    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    rows = _comparison_rows(
        r=r,
        measured=measured,
        measured_sem=measured_sem,
        theory=theory,
        theory_sem=theory_sem,
        raw_pair_counts=raw_pair_counts,
    )
    combined_specs = (
        (
            "1h",
            density_by_box[:, 0].sum(axis=1),
            theory_density[0].sum(axis=0),
            theory_leave_one_out_density[:, 0].sum(axis=1),
            raw_pair_counts[:, 0].sum(axis=1),
        ),
        (
            "2h",
            density_by_box[:, 1].sum(axis=1),
            theory_density[1].sum(axis=0),
            theory_leave_one_out_density[:, 1].sum(axis=1),
            raw_pair_counts[:, 1].sum(axis=1),
        ),
        (
            "all",
            density_by_box.sum(axis=(1, 2)),
            theory_density.sum(axis=(0, 1)),
            theory_leave_one_out_density.sum(axis=(1, 2)),
            raw_pair_counts.sum(axis=(1, 2)),
        ),
    )
    combined_outputs = {}
    for term_name, measured_density, expected_density, expected_loo, counts in combined_specs:
        combined_measured, combined_measured_sem = _jackknife_moments(
            measured_density
        )
        combined_theory = _density_moments(expected_density)
        combined_theory_sem = _jackknife_sem_from_leave_one_out(
            combined_theory, expected_loo
        )
        rows.extend(
            _combined_comparison_rows(
                halo_term=term_name,
                pair_channel="all",
                r=r,
                measured=combined_measured,
                measured_sem=combined_measured_sem,
                theory=combined_theory,
                theory_sem=combined_theory_sem,
                raw_pair_counts=counts,
            )
        )
        combined_outputs[term_name] = (
            combined_measured,
            combined_measured_sem,
            combined_theory,
            combined_theory_sem,
        )
    summary = _summarize(
        rows,
        args=args,
        boxes=boxes,
        mass_edges=mass_edges,
        r_edges=r_edges,
        galaxy_caches=galaxy_caches,
    )
    _write_rows(args.output_dir / "moment_closure.csv", rows)
    with (args.output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    np.savez_compressed(
        args.output_dir / "stacked_moments.npz",
        r=r,
        mass_edges=mass_edges,
        channels=np.asarray(CHANNELS),
        terms=np.asarray(TERMS),
        tensor_fields=np.asarray(TENSOR_FIELDS),
        moment_fields=np.asarray(MOMENT_FIELDS),
        measured_density=density_by_box.mean(axis=0),
        theory_density=theory_density,
        **{f"measured_{name}": value for name, value in measured.items()},
        **{f"measured_sem_{name}": value for name, value in measured_sem.items()},
        **{f"theory_{name}": value for name, value in theory.items()},
        **{f"theory_sem_{name}": value for name, value in theory_sem.items()},
        **{
            f"{source}_{term}_{name}": values[index][name]
            for term, values in combined_outputs.items()
            for source, index in (
                ("measured", 0),
                ("measured_sem", 1),
                ("theory", 2),
                ("theory_sem", 3),
            )
            for name in MOMENT_FIELDS
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
