"""Tests for the DEGRACE HOD-galaxy velocity closure driver."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "validate_degrace_hod_velocity_moments.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "validate_degrace_hod_velocity_moments",
    _SCRIPT,
)
assert _SPEC is not None and _SPEC.loader is not None
validation = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = validation
_SPEC.loader.exec_module(validation)


def _toy_galaxies():
    return {
        "x": np.array([1.0, 5.0, 1.5, 2.0, 5.5]),
        "y": np.array([1.0, 5.0, 1.0, 1.0, 5.0]),
        "z": np.array([1.0, 5.0, 1.0, 1.0, 5.0]),
        "vx": np.array([100.0, -50.0, 110.0, 80.0, -30.0]),
        "vy": np.array([20.0, 30.0, 25.0, 10.0, 35.0]),
        "vz": np.array([0.0, 5.0, 2.0, -4.0, 8.0]),
        "gtype": np.array([0, 0, 1, 1, 1], dtype=np.int8),
        "host_idx": np.array([0, 1, 0, 0, 1], dtype=np.int64),
    }


def test_one_halo_enumerator_keeps_ordered_cs_sc_and_ordered_ss():
    raw = validation._measure_one_halo_raw(
        _toy_galaxies(),
        box_size=10.0,
        r_edges=np.array([0.0, 3.0, 6.0]),
    )
    assert raw[0, :, 0].sum() == 0
    assert raw[1, :, 0].sum() == 3
    assert raw[2, :, 0].sum() == 3
    assert raw[3, :, 0].sum() == 2
    np.testing.assert_allclose(raw[1], raw[2])


def test_two_halo_sampler_excludes_same_host_and_preserves_pair_order():
    galaxies = {
        "x": np.array([1.0, 2.0, 1.5, 2.5]),
        "y": np.ones(4),
        "z": np.ones(4),
        "vx": np.array([0.0, 1.0, 2.0, 3.0]),
        "vy": np.zeros(4),
        "vz": np.zeros(4),
        "gtype": np.array([0, 0, 1, 1], dtype=np.int8),
        "host_idx": np.array([0, 1, 0, 2], dtype=np.int64),
    }
    raw, anchors = validation._measure_two_halo_raw(
        galaxies,
        box_size=10.0,
        r_edges=np.array([0.0, 4.0]),
        anchors_per_type=10,
        max_neighbors_per_anchor=100,
        seed=4,
    )
    np.testing.assert_array_equal(anchors, np.array([2, 2]))
    np.testing.assert_array_equal(raw[:, 0, 0], np.array([2.0, 3.0, 3.0, 2.0]))


def test_raw_pair_counts_convert_to_ordered_physical_density():
    one_halo = np.zeros((4, 1, 9))
    two_halo = np.zeros_like(one_halo)
    one_halo[:, 0, 0] = np.array([0.0, 3.0, 3.0, 2.0])
    two_halo[:, 0, 0] = np.array([2.0, 3.0, 3.0, 2.0])
    density = validation._raw_to_density(
        one_halo,
        two_halo,
        number_by_type=np.array([2, 2]),
        anchor_counts=np.array([2, 2]),
        box_size=10.0,
        r_edges=np.array([0.0, 4.0]),
    )
    shell = 4.0 * np.pi / 3.0 * 4.0**3
    np.testing.assert_allclose(density[0, :, 0, 0], one_halo[:, 0, 0] / (1_000.0 * shell))
    np.testing.assert_allclose(density[1, :, 0, 0], two_halo[:, 0, 0] / (1_000.0 * shell))


def test_halo_input_builder_recovers_actual_pair_factor_and_explicit_hmf_measure():
    mass_edges = np.array([12.5, 13.0, 13.5])
    r_edges = np.array([0.0, 2.0, 4.0])
    shell = validation._shell_volumes(r_edges)
    halo_counts = np.array([100, 50])
    anchors = np.array([10, 5])
    pair_indices = np.array([[0, 0], [0, 1], [1, 1]])
    requested_factor = np.array(
        [[1.2, 0.7], [0.8, 1.1], [0.5, 0.9]]
    )
    tensor = np.zeros((3, 2, 9))
    for pair, (mass1, mass2) in enumerate(pair_indices):
        possible = halo_counts[mass2] - (mass1 == mass2)
        denominator = anchors[mass1] * possible / 10.0**3 * shell
        tensor[pair, :, 0] = requested_factor[pair] * denominator
    halo_cache = {
        "halo_counts": halo_counts,
        "anchor_counts": anchors,
        "pair_indices": pair_indices,
        "tensor_sums": tensor,
    }
    hod_values = np.array([[0.8, 1.0], [0.1, 0.4], [0.1, 0.4], [0.02, 0.3]])
    galaxy_cache = {
        "hod_sums": hod_values * halo_counts[None, :]
    }
    log_mass, dn_dlogM, pair_factor, fields, recovered_hod = validation._halo_inputs(
        [halo_cache],
        [galaxy_cache],
        selected_boxes=np.array([0]),
        mass_edges=mass_edges,
        r_edges=r_edges,
        box_size=10.0,
    )
    np.testing.assert_allclose(pair_factor[0, 0], requested_factor[0])
    np.testing.assert_allclose(pair_factor[0, 1], requested_factor[1])
    np.testing.assert_allclose(pair_factor[1, 0], requested_factor[1])
    np.testing.assert_allclose(pair_factor[1, 1], requested_factor[2])
    np.testing.assert_allclose(
        np.trapezoid(dn_dlogM, log_mass),
        halo_counts.sum() / 10.0**3,
    )
    np.testing.assert_allclose(recovered_hod, hod_values)
    for value in fields.values():
        np.testing.assert_array_equal(value, np.zeros_like(value))
