#!/usr/bin/env python3
"""Plot measured and analytical DEGRACE HOD-galaxy velocity moments.

The input is the compact product written by
``validate_degrace_hod_velocity_moments.py``. Two figures are produced:

* all-galaxy, two-halo moments and standardized residuals through fourth order;
* ordered ``cc``, ``cs``, ``sc``, and ``ss`` second-order comparisons.

Run with

    micromamba run -n cosemu python3 \
        scripts/plot_degrace_hod_velocity_comparison.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


FIELDS = ("D", "m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")
CHANNELS = ("cc", "cs", "sc", "ss")
SCALES = {
    "D": 1.0e-6,
    "m10": 1.0,
    "c20": 1.0e5,
    "c02": 1.0e5,
    "c30": 1.0e7,
    "c12": 1.0e7,
    "c40": 1.0e10,
    "c22": 1.0e10,
    "c04": 1.0e10,
}
LABELS = {
    "D": r"$D\;/\;10^{-6}\,(h\,\mathrm{Mpc}^{-1})^6$",
    "m10": r"$m_{10}\;[\mathrm{km\,s^{-1}}]$",
    "c20": r"$c_{20}\;/\;10^5\,[\mathrm{km^2\,s^{-2}}]$",
    "c02": r"$c_{02}\;/\;10^5\,[\mathrm{km^2\,s^{-2}}]$",
    "c30": r"$c_{30}\;/\;10^7\,[\mathrm{km^3\,s^{-3}}]$",
    "c12": r"$c_{12}\;/\;10^7\,[\mathrm{km^3\,s^{-3}}]$",
    "c40": r"$c_{40}\;/\;10^{10}\,[\mathrm{km^4\,s^{-4}}]$",
    "c22": r"$c_{22}\;/\;10^{10}\,[\mathrm{km^4\,s^{-4}}]$",
    "c04": r"$c_{04}\;/\;10^{10}\,[\mathrm{km^4\,s^{-4}}]$",
}


def _require_array(data: np.lib.npyio.NpzFile, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name not in data:
        raise KeyError(f"input is missing {name!r}")
    value = np.asarray(data[name], dtype=float)
    if value.shape != shape:
        raise ValueError(f"{name} has shape {value.shape}; expected {shape}")
    return value


def _combined_error(measured_sem: np.ndarray, theory_sem: np.ndarray) -> np.ndarray:
    return np.hypot(measured_sem, theory_sem)


def _z_score(
    measured: np.ndarray,
    theory: np.ndarray,
    measured_sem: np.ndarray,
    theory_sem: np.ndarray,
) -> np.ndarray:
    error = _combined_error(measured_sem, theory_sem)
    output = np.full_like(measured, np.nan)
    np.divide(measured - theory, error, out=output, where=error > 0.0)
    return output


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "savefig.dpi": 180,
        }
    )


def plot_all_galaxy_moments(
    input_path: Path,
    output_path: Path,
    *,
    r_min: float,
    r_max: float,
) -> dict[str, float]:
    """Plot combined two-halo moments and return residual diagnostics."""
    _style()
    with np.load(input_path, allow_pickle=False) as data:
        r = np.asarray(data["r"], dtype=float)
        shape = r.shape
        selected = (r >= r_min) & (r <= r_max)
        if np.count_nonzero(selected) < 2:
            raise ValueError("requested radial range contains fewer than two bins")
        arrays = {}
        for field in FIELDS:
            arrays[field] = {
                "measured": _require_array(data, f"measured_2h_{field}", shape),
                "measured_sem": _require_array(
                    data, f"measured_sem_2h_{field}", shape
                ),
                "theory": _require_array(data, f"theory_2h_{field}", shape),
                "theory_sem": _require_array(data, f"theory_sem_2h_{field}", shape),
            }

    figure = plt.figure(figsize=(13.0, 13.5), constrained_layout=True)
    outer = figure.add_gridspec(3, 3, wspace=0.08, hspace=0.10)
    measured_color = "#0072B2"
    theory_color = "#D55E00"
    z_values = []

    for index, field in enumerate(FIELDS):
        row, column = divmod(index, 3)
        cell = outer[row, column].subgridspec(2, 1, height_ratios=(3.2, 1.0), hspace=0.04)
        axis = figure.add_subplot(cell[0])
        residual_axis = figure.add_subplot(cell[1], sharex=axis)
        values = arrays[field]
        x = r[selected]
        scale = SCALES[field]
        measured = values["measured"][selected] / scale
        measured_sem = values["measured_sem"][selected] / scale
        theory = values["theory"][selected] / scale
        theory_sem = values["theory_sem"][selected] / scale
        z = _z_score(
            values["measured"][selected],
            values["theory"][selected],
            values["measured_sem"][selected],
            values["theory_sem"][selected],
        )
        z_values.append(z[np.isfinite(z)])

        axis.fill_between(
            x,
            theory - theory_sem,
            theory + theory_sem,
            color=theory_color,
            alpha=0.20,
            linewidth=0.0,
            label="halo-input jackknife",
        )
        axis.plot(x, theory, color=theory_color, linewidth=1.8, label="analytical")
        axis.errorbar(
            x,
            measured,
            yerr=measured_sem,
            color=measured_color,
            marker="o",
            markersize=2.6,
            linewidth=0.8,
            elinewidth=0.7,
            capsize=1.2,
            label="HOD mock",
            zorder=3,
        )
        axis.set_ylabel(LABELS[field])
        axis.grid(alpha=0.18, linewidth=0.5)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.tick_params(labelbottom=False)
        if index == 0:
            axis.legend(loc="best", frameon=False, ncol=2)

        residual_axis.axhspan(-2.0, 2.0, color="0.85", alpha=0.55)
        residual_axis.axhline(0.0, color="0.25", linewidth=0.7)
        residual_axis.axhline(2.0, color="0.55", linewidth=0.5, linestyle="--")
        residual_axis.axhline(-2.0, color="0.55", linewidth=0.5, linestyle="--")
        residual_axis.plot(x, z, color=measured_color, marker="o", markersize=2.4, linewidth=0.8)
        residual_axis.set_ylim(-3.2, 3.2)
        residual_axis.set_yticks([-2, 0, 2])
        residual_axis.set_ylabel(r"$\Delta/\sigma$")
        residual_axis.grid(axis="x", alpha=0.18, linewidth=0.5)
        if row == 2:
            residual_axis.set_xlabel(r"$r\;[h^{-1}\,\mathrm{Mpc}]$")
        else:
            residual_axis.tick_params(labelbottom=False)

    finite_z = np.concatenate(z_values)
    fraction = float(np.mean(np.abs(finite_z) <= 2.0))
    median = float(np.median(np.abs(finite_z)))
    maximum = float(np.max(np.abs(finite_z)))
    figure.suptitle(
        "DEGRACE HOD galaxies: measured versus analytical two-halo moments\n"
        rf"LCDM, $z=0.25$, boxes 1--10; {fraction:.1%} within $2\sigma$, "
        rf"median $|\Delta|/\sigma={median:.2f}$",
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    return {
        "cells": float(finite_z.size),
        "fraction_within_2sigma": fraction,
        "median_abs_z": median,
        "maximum_abs_z": maximum,
    }


def plot_ordered_channels(
    input_path: Path,
    output_path: Path,
    *,
    r_min: float,
    r_max: float,
) -> None:
    """Plot ordered-channel ``m10``, ``c20``, and ``c02`` comparisons."""
    _style()
    fields = ("m10", "c20", "c02")
    with np.load(input_path, allow_pickle=False) as data:
        r = np.asarray(data["r"], dtype=float)
        channels = tuple(str(value) for value in data["channels"])
        terms = tuple(str(value) for value in data["terms"])
        if channels != CHANNELS or "2h" not in terms:
            raise ValueError("input ordered channel or halo-term layout is incompatible")
        two_halo = terms.index("2h")
        shape = (len(terms), len(channels), r.size)
        selected = (r >= r_min) & (r <= r_max)
        arrays = {
            field: {
                name: _require_array(data, f"{name}_{field}", shape)
                for name in ("measured", "measured_sem", "theory", "theory_sem")
            }
            for field in fields
        }

    figure, axes = plt.subplots(
        len(fields),
        len(CHANNELS),
        figsize=(14.5, 9.0),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    measured_color = "#0072B2"
    theory_color = "#D55E00"
    x = r[selected]
    for row, field in enumerate(fields):
        scale = SCALES[field]
        for column, channel in enumerate(CHANNELS):
            axis = axes[row, column]
            values = arrays[field]
            measured = values["measured"][two_halo, column, selected] / scale
            measured_sem = values["measured_sem"][two_halo, column, selected] / scale
            theory = values["theory"][two_halo, column, selected] / scale
            theory_sem = values["theory_sem"][two_halo, column, selected] / scale
            z = _z_score(
                values["measured"][two_halo, column, selected],
                values["theory"][two_halo, column, selected],
                values["measured_sem"][two_halo, column, selected],
                values["theory_sem"][two_halo, column, selected],
            )
            finite = np.isfinite(z)
            fraction = np.mean(np.abs(z[finite]) <= 2.0) if np.any(finite) else np.nan
            axis.fill_between(
                x,
                theory - theory_sem,
                theory + theory_sem,
                color=theory_color,
                alpha=0.20,
                linewidth=0.0,
            )
            axis.plot(x, theory, color=theory_color, linewidth=1.7, label="analytical")
            axis.errorbar(
                x,
                measured,
                yerr=measured_sem,
                color=measured_color,
                marker="o",
                markersize=2.4,
                linewidth=0.7,
                elinewidth=0.6,
                capsize=1.0,
                label="HOD mock",
            )
            axis.text(
                0.04,
                0.07,
                rf"{fraction:.0%} within $2\sigma$",
                transform=axis.transAxes,
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72},
            )
            axis.grid(alpha=0.18, linewidth=0.5)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if row == 0:
                axis.set_title(f"ordered {channel}", fontweight="bold")
            if column == 0:
                axis.set_ylabel(LABELS[field])
            if row == len(fields) - 1:
                axis.set_xlabel(r"$r\;[h^{-1}\,\mathrm{Mpc}]$")
            if row == 0 and column == 0:
                axis.legend(frameon=False, loc="best")

    figure.suptitle(
        "DEGRACE HOD galaxies: ordered-channel two-halo velocity moments\n"
        r"LCDM, $z=0.25$, boxes 1--10",
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_one_halo_moments(input_path: Path, output_path: Path) -> None:
    """Plot the dominant-bin one-halo Gaussian moment closure."""
    _style()
    even_fields = ("c20", "c02", "c40", "c22", "c04")
    zero_fields = ("m10", "c30", "c12")
    with np.load(input_path, allow_pickle=False) as data:
        r = np.asarray(data["r"], dtype=float)
        channels = tuple(str(value) for value in data["channels"])
        terms = tuple(str(value) for value in data["terms"])
        shape = (len(terms), len(channels), r.size)
        if channels != CHANNELS or "1h" not in terms:
            raise ValueError("input ordered channel or halo-term layout is incompatible")
        one_halo = terms.index("1h")
        density = _require_array(data, "measured_D", shape)
        dominant_radius = {}
        for channel_index in (1, 3):
            if not np.any(density[one_halo, channel_index] > 0.0):
                raise ValueError(f"ordered {channels[channel_index]} has no measured 1h pairs")
            dominant_radius[channel_index] = int(
                np.nanargmax(density[one_halo, channel_index])
            )
        arrays = {
            field: {
                name: _require_array(data, f"{name}_{field}", shape)
                for name in ("measured", "measured_sem", "theory", "theory_sem")
            }
            for field in (*even_fields, *zero_fields)
        }

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), constrained_layout=True)
    colors = {1: "#0072B2", 3: "#009E73"}
    labels = {1: "ordered cs = sc", 3: "ordered ss"}
    offsets = {1: -0.12, 3: 0.12}
    marker = {1: "o", 3: "s"}

    even_x = np.arange(len(even_fields), dtype=float)
    for channel_index in (1, 3):
        radius_index = dominant_radius[channel_index]
        ratio = []
        ratio_error = []
        for field in even_fields:
            values = arrays[field]
            measured = values["measured"][one_halo, channel_index, radius_index]
            theory = values["theory"][one_halo, channel_index, radius_index]
            error = _combined_error(
                values["measured_sem"][one_halo, channel_index, radius_index],
                values["theory_sem"][one_halo, channel_index, radius_index],
            )
            ratio.append(measured / theory)
            ratio_error.append(error / abs(theory))
        axes[0].errorbar(
            even_x + offsets[channel_index],
            ratio,
            yerr=ratio_error,
            color=colors[channel_index],
            marker=marker[channel_index],
            markersize=5,
            linewidth=1.0,
            capsize=2.0,
            label=labels[channel_index],
        )

    axes[0].axhspan(0.98, 1.02, color="0.88", alpha=0.55)
    axes[0].axhline(1.0, color="0.25", linewidth=0.8)
    axes[0].set_xticks(even_x, [rf"${field[0]}_{{{field[1:]}}}$" for field in even_fields])
    axes[0].set_ylabel("measured / analytical")
    axes[0].set_title("Non-zero Gaussian one-halo moments")
    axes[0].grid(axis="y", alpha=0.20, linewidth=0.5)
    axes[0].legend(frameon=False)

    zero_x = np.arange(len(zero_fields), dtype=float)
    for channel_index in (1, 3):
        radius_index = dominant_radius[channel_index]
        z = []
        for field in zero_fields:
            values = arrays[field]
            z.append(
                _z_score(
                    np.atleast_1d(
                        values["measured"][one_halo, channel_index, radius_index]
                    ),
                    np.atleast_1d(
                        values["theory"][one_halo, channel_index, radius_index]
                    ),
                    np.atleast_1d(
                        values["measured_sem"][one_halo, channel_index, radius_index]
                    ),
                    np.atleast_1d(
                        values["theory_sem"][one_halo, channel_index, radius_index]
                    ),
                )[0]
            )
        axes[1].plot(
            zero_x + offsets[channel_index],
            z,
            color=colors[channel_index],
            marker=marker[channel_index],
            markersize=5,
            linewidth=1.0,
            label=labels[channel_index],
        )
    axes[1].axhspan(-2.0, 2.0, color="0.88", alpha=0.55)
    axes[1].axhline(0.0, color="0.25", linewidth=0.8)
    axes[1].axhline(2.0, color="0.55", linewidth=0.6, linestyle="--")
    axes[1].axhline(-2.0, color="0.55", linewidth=0.6, linestyle="--")
    axes[1].set_xticks(zero_x, [rf"${field[0]}_{{{field[1:]}}}$" for field in zero_fields])
    axes[1].set_ylabel(r"$(\mathrm{measured}-0)/\sigma$")
    axes[1].set_ylim(-3.0, 3.0)
    axes[1].set_title("Moments predicted to vanish")
    axes[1].grid(axis="y", alpha=0.20, linewidth=0.5)

    radius_values = sorted({r[index] for index in dominant_radius.values()})
    radius_label = ", ".join(f"{value:g}" for value in radius_values)
    figure.suptitle(
        "DEGRACE HOD galaxies: exact one-halo velocity-moment closure\n"
        rf"dominant pair-density bin $r={radius_label}\;h^{{-1}}\,\mathrm{{Mpc}}$",
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "validation/degrace_hod_velocity/"
            "LCDM_z0.25_m0_b1-10/stacked_moments.npz"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--r-min", type=float, default=15.0)
    parser.add_argument("--r-max", type=float, default=100.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if args.r_min >= args.r_max:
        raise ValueError("r_min must be smaller than r_max")
    output_dir = args.output_dir or args.input.parent
    all_path = output_dir / "two_halo_all_galaxy_moments.png"
    channel_path = output_dir / "two_halo_ordered_channels.png"
    one_halo_path = output_dir / "one_halo_velocity_moments.png"
    diagnostics = plot_all_galaxy_moments(
        args.input, all_path, r_min=args.r_min, r_max=args.r_max
    )
    plot_ordered_channels(
        args.input, channel_path, r_min=args.r_min, r_max=args.r_max
    )
    plot_one_halo_moments(args.input, one_halo_path)
    print(f"wrote {all_path}")
    print(f"wrote {channel_path}")
    print(f"wrote {one_halo_path}")
    print(
        "all-galaxy comparison: "
        f"{int(diagnostics['cells'])} cells, "
        f"{diagnostics['fraction_within_2sigma']:.1%} within 2 sigma, "
        f"median |z|={diagnostics['median_abs_z']:.3f}, "
        f"max |z|={diagnostics['maximum_abs_z']:.3f}"
    )


if __name__ == "__main__":
    main()
