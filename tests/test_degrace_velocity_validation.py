"""Unit tests for the reproducible DEGRACE NIG validation driver."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "validate_degrace_velocity_nig.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "validate_degrace_velocity_nig",
    _SCRIPT,
)
assert _SPEC is not None and _SPEC.loader is not None
validation = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(validation)


def test_sampled_histogram_closes_against_los_pair_counts():
    position = np.array(
        [
            [0.2, 0.2, 0.2],
            [9.8, 0.2, 0.2],
            [1.0, 0.2, 0.8],
            [5.0, 5.0, 5.0],
            [5.7, 5.2, 5.4],
        ]
    )
    velocity = np.array(
        [
            [10.0, 0.0, -5.0],
            [-5.0, 2.0, 4.0],
            [3.0, -2.0, 8.0],
            [100.0, 20.0, -30.0],
            [80.0, -10.0, 25.0],
        ]
    )
    mass_bin = np.array([0, 0, 0, 1, 1])
    sampled = validation._sample_catalogue_arrays(
        position=position,
        velocity=velocity,
        mass_bin=mass_bin,
        box_size=10.0,
        mass_edges=np.array([12.5, 13.0, 13.5]),
        r_edges=np.array([0.0, 1.0, 3.0]),
        mu_edges=np.array([0.0, 0.5, 1.0]),
        velocity_edges=np.linspace(-500.0, 500.0, 101),
        anchors_per_mass_bin=10,
        max_neighbors_per_anchor=100,
        seed=3,
    )

    np.testing.assert_array_equal(
        sampled["pair_indices"],
        np.array([[0, 0], [0, 1], [1, 1]]),
    )
    los_count = sampled["los_sums"][..., 0]
    represented = sampled["histogram"].sum(axis=-1) + sampled["overflow"]
    np.testing.assert_array_equal(represented, los_count)
    assert sampled["tensor_sums"][..., 0].sum() == los_count.sum()
    assert sampled["tensor_sums"][0, :, 0].sum() > 0
    assert sampled["tensor_sums"][2, :, 0].sum() > 0


def test_tensor_sums_use_annyun_raw_recentering_and_los_projection():
    radial = np.array([-5.0, -2.0, 1.0, 4.0])
    transverse = np.array([-3.0, 2.0, 5.0, -4.0])
    sums = np.zeros((1, 1, len(validation.TENSOR_FIELDS)))
    sums[0, 0] = np.array(
        [
            radial.size,
            np.sum(radial),
            np.sum(radial**2),
            np.sum(transverse**2),
            np.sum(radial**3),
            np.sum(radial * transverse**2),
            np.sum(radial**4),
            np.sum(radial**2 * transverse**2),
            np.sum(transverse**4),
        ]
    )
    result = validation._moments_from_tensor_sums(sums)
    centered = radial - np.mean(radial)

    np.testing.assert_allclose(result.m10, np.mean(radial))
    np.testing.assert_allclose(result.c20, np.mean(centered**2))
    np.testing.assert_allclose(result.c02, np.mean(transverse**2))
    np.testing.assert_allclose(result.c30, np.mean(centered**3))
    np.testing.assert_allclose(result.c12, np.mean(centered * transverse**2))
    np.testing.assert_allclose(result.c40, np.mean(centered**4))
    np.testing.assert_allclose(result.c22, np.mean(centered**2 * transverse**2))
    np.testing.assert_allclose(result.c04, np.mean(transverse**4))

    _, projected = validation._project_training_tensor(
        sums,
        np.array([0.0, 1.0]),
    )
    np.testing.assert_allclose(projected["mean"][..., 0], 0.0)
    np.testing.assert_allclose(projected["c2"][..., 0], result.c02)
    np.testing.assert_allclose(projected["c4"][..., 0], result.c04)
    np.testing.assert_allclose(projected["mean"][..., 1], result.m10)
    np.testing.assert_allclose(projected["c2"][..., 1], result.c20)
    np.testing.assert_allclose(projected["c4"][..., 1], result.c40)


def test_leave_one_out_scorer_recognizes_exact_gaussian_limit():
    count = 20_000.0
    variance = 4.0
    train_tensor = np.zeros((1, 1, len(validation.TENSOR_FIELDS)))
    train_tensor[0, 0] = np.array(
        [
            count,
            0.0,
            count * variance,
            count * variance,
            0.0,
            0.0,
            count * 3.0 * variance**2,
            count * variance**2,
            count * 3.0 * variance**2,
        ]
    )
    heldout_los = np.zeros((1, 1, 1, len(validation.LOS_FIELDS)))
    heldout_los[0, 0, 0] = np.array(
        [
            count,
            0.0,
            count * variance,
            0.0,
            count * 3.0 * variance**2,
        ]
    )
    velocity_edges = np.linspace(-10.0, 10.0, 81)
    centers = 0.5 * (velocity_edges[:-1] + velocity_edges[1:])
    probability = np.exp(-0.5 * centers**2 / variance)
    probability /= np.sum(probability)
    histogram = np.rint(count * probability).astype(int)[None, None, None, :]
    rows = validation._score_fold(
        ibox=1,
        train_tensor=train_tensor,
        heldout_los=heldout_los,
        heldout_histogram=histogram,
        heldout_overflow=np.zeros((1, 1, 1), dtype=int),
        pair_indices=np.array([[0, 0]]),
        mass_edges=np.array([12.5, 13.0]),
        r_edges=np.array([0.0, 2.5]),
        mu_edges=np.array([0.0, 1.0]),
        velocity_edges=velocity_edges,
        min_train_pairs=100,
        min_test_pairs=100,
    )

    assert len(rows) == 1
    assert rows[0]["gaussian_limit"]
    assert not rows[0]["gaussian_fallback"]
    assert not rows[0]["nig_feasible"]
    assert abs(rows[0]["delta_nll_gaussian_minus_closure"]) < 1.0e-14
    assert abs(rows[0]["delta_tv_gaussian_minus_closure"]) < 1.0e-14
