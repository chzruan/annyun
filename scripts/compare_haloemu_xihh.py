#!/usr/bin/env python
"""Compare haloemu xi_hh against simulation-measured halo xi_hh.

The simulation side is built from halocat's cached cumulative-threshold
xi_AB(>M1, >M2) measurements via the exact count-weighted conversion to
differential mass bins. The emulator is evaluated at the same measured
r centers, so the comparison does not use radial interpolation.
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

from halocat import config as hc_config
from halocat.cosmology import get_cosmology, theta_keys
from halocat.xi_hh_rebin import cumulative_to_binned_xi_hh


def output_dir(gravity, redshift, imodel, ibox):
    return Path(hc_config.get_output_dir(gravity, redshift, imodel, ibox))


def xiab_path(gravity, redshift, imodel, ibox):
    return output_dir(gravity, redshift, imodel, ibox) / "xi_AB_thresh.hdf5"


def mass_edges_for_dlogm(dlogm, logm_min, logm_max):
    n_bins = int(np.floor((logm_max - logm_min) / dlogm + 1e-10))
    if n_bins < 1:
        raise ValueError("mass range must contain at least one bin")
    return np.round(logm_min + dlogm * np.arange(n_bins + 1), 12)


def theta_for_haloemu(gravity, imodel):
    theta = get_cosmology(gravity, imodel)
    return [theta[key] for key in theta_keys(gravity)]


def load_binned_xihh_from_xiab(gravity, redshift, imodel, ibox, mass_edges, dlogm):
    with h5py.File(xiab_path(gravity, redshift, imodel, ibox), "r") as f:
        thresholds = f["thresholds"][...]
        r_edges = f["r_edges"][...]
        xi_ab = f["xi_AB"][...]
        n_h_cum = f["n_h_cum"][...].astype(float)
        box_size = float(f.attrs["box_size"])

    keep = (
        (thresholds >= mass_edges[0] - 1e-10)
        & (thresholds <= mass_edges[-1] + dlogm + 1e-10)
        & (n_h_cum > 0.0)
    )
    thresholds = thresholds[keep]
    n_h_cum = n_h_cum[keep]
    xi_ab = xi_ab[:, keep][:, :, keep]

    centers = np.round(0.5 * (mass_edges[:-1] + mass_edges[1:]), 12)
    query_lo = centers.min() - 0.5 * dlogm
    query_hi = centers.max() + 0.5 * dlogm
    if query_lo < thresholds[0] and np.isclose(query_lo, thresholds[0], atol=1e-9):
        thresholds[0] = query_lo
    if query_hi > thresholds[-1] and np.isclose(query_hi, thresholds[-1], atol=1e-9):
        thresholds[-1] = query_hi

    _, xi_bin = cumulative_to_binned_xi_hh(
        thresholds,
        n_h_cum / box_size ** 3,
        xi_ab,
        centers,
        dlogm,
        interp_method="linear",
        asymmetry_policy="ignore",
    )
    cube = np.moveaxis(xi_bin, 0, -1)
    cube = 0.5 * (cube + cube.transpose(1, 0, 2))
    return r_edges, centers, cube


def nanmean_sem(values):
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    summed = np.where(finite, values, 0.0).sum(axis=0)
    mean = np.full(values.shape[1:], np.nan, dtype=float)
    good = count > 0
    mean[good] = summed[good] / count[good]

    sem = np.full_like(mean, np.nan)
    good_sem = count > 1
    diff2 = np.where(finite, (values - mean[None, ...]) ** 2, 0.0).sum(axis=0)
    var = np.full_like(mean, np.nan)
    var[good_sem] = diff2[good_sem] / (count[good_sem] - 1)
    sem[good_sem] = np.sqrt(var[good_sem]) / np.sqrt(count[good_sem])
    return mean, sem, count


def load_simulation_mean(gravity, redshift, imodel, iboxes, mass_edges, dlogm):
    boxes = []
    r_edges_ref = None
    centers_ref = None
    for ibox in iboxes:
        r_edges, centers, cube = load_binned_xihh_from_xiab(
            gravity, redshift, imodel, ibox, mass_edges, dlogm,
        )
        if r_edges_ref is None:
            r_edges_ref = r_edges
            centers_ref = centers
        elif not np.allclose(r_edges_ref, r_edges):
            raise ValueError("measured r_edges differ across boxes")
        if not np.allclose(centers_ref, centers):
            raise ValueError("measured mass centers differ across boxes")
        boxes.append(cube)

    box_values = np.asarray(boxes)
    mean, sem, count = nanmean_sem(box_values)
    return r_edges_ref, centers_ref, box_values, mean, sem, count


def haloemu_xihh(gravity, redshift, imodel, mass_edges, r, route):
    from haloemu import get_registry

    result = get_registry().predict(
        "xi_hh",
        gravity,
        redshift,
        theta_for_haloemu(gravity, imodel),
        edges=mass_edges,
        r=r,
        route=route,
    )
    if not np.allclose(result["r"], r):
        raise ValueError("haloemu returned an unexpected r grid")
    if not np.allclose(result["bin_edges"], mass_edges):
        raise ValueError("haloemu returned unexpected mass edges")
    cube = np.asarray(result["xi_hh"], dtype=float)
    cube = 0.5 * (cube + cube.transpose(1, 0, 2))
    return cube, result.get("validity")


def pair_metrics(r, sim, emu, mass_edges, r_eval_min, r_eval_max, min_abs_xi):
    frac = (emu - sim) / sim
    window = (r >= r_eval_min) & (r <= r_eval_max)
    n_bins = mass_edges.size - 1
    rows = []
    med = np.full((n_bins, n_bins), np.nan)
    mean = np.full((n_bins, n_bins), np.nan)
    max_abs = np.full((n_bins, n_bins), np.nan)
    signed = np.full((n_bins, n_bins), np.nan)

    for i in range(n_bins):
        for j in range(n_bins):
            valid = (
                window
                & np.isfinite(frac[i, j])
                & np.isfinite(sim[i, j])
                & np.isfinite(emu[i, j])
                & (np.abs(sim[i, j]) >= min_abs_xi)
            )
            vals = frac[i, j, valid]
            if vals.size:
                med[i, j] = np.median(np.abs(vals))
                mean[i, j] = np.mean(np.abs(vals))
                max_abs[i, j] = np.max(np.abs(vals))
                signed[i, j] = np.mean(vals)
            rows.append([
                i, j,
                mass_edges[i], mass_edges[i + 1],
                mass_edges[j], mass_edges[j + 1],
                vals.size,
                med[i, j], mean[i, j], max_abs[i, j], signed[i, j],
            ])
    return frac, np.asarray(rows, dtype=float), med, mean, max_abs, signed


def global_metrics(r, sim, emu, frac, r_eval_min, r_eval_max, min_abs_xi):
    valid = (
        (r[None, None, :] >= r_eval_min)
        & (r[None, None, :] <= r_eval_max)
        & np.isfinite(frac)
        & np.isfinite(sim)
        & np.isfinite(emu)
        & (np.abs(sim) >= min_abs_xi)
    )
    vals = frac[valid]
    if vals.size == 0:
        return {
            "n": 0,
            "median_abs_frac": np.nan,
            "mean_abs_frac": np.nan,
            "max_abs_frac": np.nan,
            "mean_signed_frac": np.nan,
        }
    return {
        "n": int(vals.size),
        "median_abs_frac": float(np.median(np.abs(vals))),
        "mean_abs_frac": float(np.mean(np.abs(vals))),
        "max_abs_frac": float(np.max(np.abs(vals))),
        "mean_signed_frac": float(np.mean(vals)),
    }


def save_pair_table(path, rows):
    header = (
        "i,j,logM1_lo,logM1_hi,logM2_lo,logM2_hi,n_eval,"
        "median_abs_frac,mean_abs_frac,max_abs_frac,mean_signed_frac"
    )
    np.savetxt(path, rows, delimiter=",", header=header, comments="")


def plot_heatmap(path, mass_edges, values, title):
    fig, ax = plt.subplots(figsize=(7, 6))
    percent = 100.0 * values
    vmax = np.nanpercentile(percent, 95) if np.any(np.isfinite(percent)) else 1.0
    image = ax.pcolormesh(mass_edges, mass_edges, percent.T, shading="flat",
                          cmap="magma", vmin=0.0, vmax=vmax)
    ax.set_xlabel(r"$\log_{10} M_1$")
    ax.set_ylabel(r"$\log_{10} M_2$")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="median |emu/measured - 1| [%]")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def selected_pairs(n_bins):
    candidates = [
        (0, 0),
        (0, n_bins - 1),
        (n_bins // 2, n_bins // 2),
        (n_bins - 1, n_bins - 1),
    ]
    out = []
    for pair in candidates:
        if pair not in out:
            out.append(pair)
    return out


def plot_selected_curves(path, r, mass_edges, sim, sem, emu):
    pairs = selected_pairs(mass_edges.size - 1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (i, j) in zip(axes.ravel(), pairs):
        r2 = r ** 2
        ax.fill_between(
            r,
            r2 * (sim[i, j] - sem[i, j]),
            r2 * (sim[i, j] + sem[i, j]),
            alpha=0.25,
            label="measured SEM",
        )
        ax.plot(r, r2 * sim[i, j], "o-", ms=3, label="measured")
        ax.plot(r, r2 * emu[i, j], "k--", label="haloemu")
        ax.set_xscale("log")
        ax.set_title(
            f"[{mass_edges[i]:.2f},{mass_edges[i + 1]:.2f}] x "
            f"[{mass_edges[j]:.2f},{mass_edges[j + 1]:.2f}]"
        )
        ax.set_ylabel(r"$r^2\xi_{hh}$")
    axes.ravel()[-1].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel(r"$r$ [$h^{-1}$ Mpc]")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_residual_vs_r(path, r, frac, sim, emu, min_abs_xi):
    valid = np.isfinite(frac) & np.isfinite(sim) & np.isfinite(emu) & (np.abs(sim) >= min_abs_xi)
    absfrac = np.where(valid, np.abs(frac), np.nan)
    med = np.nanmedian(absfrac, axis=(0, 1))
    p16 = np.nanpercentile(absfrac, 16, axis=(0, 1))
    p84 = np.nanpercentile(absfrac, 84, axis=(0, 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(r, 100.0 * p16, 100.0 * p84, alpha=0.25)
    ax.plot(r, 100.0 * med, "o-", ms=3)
    ax.set_xscale("log")
    ax.set_xlabel(r"$r$ [$h^{-1}$ Mpc]")
    ax.set_ylabel("pair median |emu/measured - 1| [%]")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_for_dlogm(args, dlogm):
    iboxes = list(range(args.ibox_start, args.ibox_end + 1))
    mass_edges = mass_edges_for_dlogm(dlogm, args.logm_min, args.logm_max)
    r_edges, centers, box_values, sim_mean, sim_sem, sim_count = load_simulation_mean(
        args.gravity, args.redshift, args.imodel, iboxes, mass_edges, dlogm,
    )
    r_all = 0.5 * (r_edges[:-1] + r_edges[1:])
    r_keep = (r_all >= args.r_min) & (r_all <= args.r_max)
    r = r_all[r_keep]
    sim_mean = sim_mean[:, :, r_keep]
    sim_sem = sim_sem[:, :, r_keep]
    sim_count = sim_count[:, :, r_keep]
    box_values = box_values[:, :, :, r_keep]

    emu, validity = haloemu_xihh(
        args.gravity, args.redshift, args.imodel, mass_edges, r, args.emulator_route,
    )
    frac, rows, med, mean, max_abs, signed = pair_metrics(
        r, sim_mean, emu, mass_edges, args.r_eval_min, args.r_eval_max, args.min_abs_xi,
    )
    metrics = global_metrics(
        r, sim_mean, emu, frac, args.r_eval_min, args.r_eval_max, args.min_abs_xi,
    )

    out = Path(args.out) / f"dlogM_{str(dlogm).replace('.', 'p')}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "result.npz",
        gravity=args.gravity,
        redshift=args.redshift,
        imodel=args.imodel,
        iboxes=np.asarray(iboxes),
        dlogm=dlogm,
        r=r,
        r_edges=r_edges,
        r_keep=r_keep,
        mass_edges=mass_edges,
        mass_centers=centers,
        xi_hh_boxes=box_values,
        xi_hh_measured_mean=sim_mean,
        xi_hh_measured_sem=sim_sem,
        xi_hh_measured_count=sim_count,
        xi_hh_emulator=emu,
        frac_residual=frac,
        pair_median_abs_frac=med,
        pair_mean_abs_frac=mean,
        pair_max_abs_frac=max_abs,
        pair_mean_signed_frac=signed,
    )
    save_pair_table(out / "pair_metrics.csv", rows)
    with (out / "summary.json").open("w") as f:
        json.dump({"metrics": metrics, "validity": validity}, f, indent=2, sort_keys=True)
    plot_heatmap(out / "pair_median_abs_frac.png", mass_edges, med,
                 f"haloemu vs measured xi_hh, dlogM={dlogm:g}")
    plot_selected_curves(out / "selected_pair_curves.png", r, mass_edges, sim_mean, sim_sem, emu)
    plot_residual_vs_r(out / "median_abs_frac_vs_r.png", r, frac, sim_mean, emu, args.min_abs_xi)
    print(f"dlogM={dlogm:.3f} metrics {metrics}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gravity", default="LCDM")
    parser.add_argument("--redshift", type=float, default=0.25)
    parser.add_argument("--imodel", type=int, default=0)
    parser.add_argument("--ibox-start", type=int, default=1)
    parser.add_argument("--ibox-end", type=int, default=20)
    parser.add_argument("--dlogm", type=float, nargs="+", default=[0.1, 0.05])
    parser.add_argument("--logm-min", type=float, default=12.55)
    parser.add_argument("--logm-max", type=float, default=14.0)
    parser.add_argument("--r-min", type=float, default=2.5)
    parser.add_argument("--r-max", type=float, default=100.0)
    parser.add_argument("--r-eval-min", type=float, default=5.0)
    parser.add_argument("--r-eval-max", type=float, default=30.0)
    parser.add_argument("--min-abs-xi", type=float, default=0.0)
    parser.add_argument("--emulator-route", choices=["auto", "exact", "bbar"], default="auto")
    parser.add_argument("--out", default="results/haloemu_xihh_compare_imodel0_ibox1_20")
    args = parser.parse_args()

    if args.ibox_end < args.ibox_start:
        raise ValueError("--ibox-end must be >= --ibox-start")

    all_metrics = {}
    for dlogm in args.dlogm:
        all_metrics[dlogm] = run_for_dlogm(args, float(dlogm))
    print("summary", all_metrics)


if __name__ == "__main__":
    main()
