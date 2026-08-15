#!/usr/bin/env python
"""Compare mass-selected halo xi_hh with emulator-integrated xi_hh.

The simulation side measures the real-space auto-correlation of halos selected
by a finite mass range in each periodic box. The theory side evaluates
haloemu's differential-bin xi_hh(r | logM_i, logM_j) on the same radial bins
and integrates it with the per-box halo counts in the same mass bins:

    xi_eff(r) = sum_ij n_i n_j xi_ij(r) / (sum_i n_i)^2.

No radial interpolation is used.
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

from annyun._consistency import _measure_xi_gg_pycorr
from halocat import config as hc_config
from halocat.cosmology import get_cosmology, theta_keys
from halocat.io import read_halo_hdf5


def halo_path(gravity, redshift, imodel, ibox):
    return Path(hc_config.get_output_dir(gravity, redshift, imodel, ibox)) / "halo.hdf5"


def mass_edges(logm_min, logm_max, dlogm):
    n_bins = int(np.floor((logm_max - logm_min) / dlogm + 1e-10))
    edges = np.round(logm_min + dlogm * np.arange(n_bins + 1), 12)
    if edges.size < 2 or not np.isclose(edges[-1], logm_max):
        raise ValueError("mass range must be an integer multiple of dlogm")
    return edges


def radial_edges(args):
    edges = np.geomspace(args.r_min, args.r_max, args.r_nedges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    keep = centers >= args.emulator_r_min
    if not np.any(keep):
        raise ValueError("no radial bins remain after applying emulator_r_min")
    first = int(np.nonzero(keep)[0][0])
    return edges[first:], edges


def theta_for_haloemu(gravity, imodel):
    theta = get_cosmology(gravity, imodel)
    return [theta[key] for key in theta_keys(gravity)]


def haloemu_xihh(gravity, redshift, imodel, edges, r, route):
    from haloemu import get_registry

    result = get_registry().predict(
        "xi_hh",
        gravity,
        redshift,
        theta_for_haloemu(gravity, imodel),
        edges=edges,
        r=r,
        route=route,
    )
    if not np.allclose(result["r"], r):
        raise ValueError("haloemu returned an unexpected r grid")
    if not np.allclose(result["bin_edges"], edges):
        raise ValueError("haloemu returned unexpected mass edges")
    cube = np.asarray(result["xi_hh"], dtype=float)
    if np.any(~np.isfinite(cube)):
        raise ValueError(
            "haloemu xi_hh contains non-finite values; increase --emulator-r-min"
        )
    return 0.5 * (cube + cube.transpose(1, 0, 2)), result.get("validity")


def select_halos(halos, logm_min, logm_max):
    mass = np.asarray(halos[hc_config.MASS_COLUMN], dtype=float)
    logm = np.log10(mass)
    sel = (logm >= logm_min) & (logm <= logm_max)
    return logm[sel], {
        "x": np.asarray(halos["x"], dtype=float)[sel],
        "y": np.asarray(halos["y"], dtype=float)[sel],
        "z": np.asarray(halos["z"], dtype=float)[sel],
    }


def count_mass_bins(logm, edges):
    idx = np.digitize(logm, edges) - 1
    idx = np.clip(idx, 0, edges.size - 2)
    return np.bincount(idx, minlength=edges.size - 1).astype(float)


def integrate_xihh_with_counts(xihh, counts):
    norm = counts.sum()
    if norm <= 0.0:
        return np.full(xihh.shape[-1], np.nan)
    return np.einsum("i,j,ijr->r", counts, counts, xihh) / norm**2


def sem(values):
    if values.shape[0] < 2:
        return np.full(values.shape[1:], np.nan)
    return values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])


def realization_pairs(args):
    if args.imodel_start is None and args.imodel_end is None:
        imodels = [args.imodel]
    else:
        start = args.imodel_start if args.imodel_start is not None else args.imodel
        end = args.imodel_end if args.imodel_end is not None else start
        if end < start:
            raise ValueError("--imodel-end must be >= --imodel-start")
        imodels = range(start, end + 1)
    return [
        (imodel, ibox)
        for imodel in imodels
        for ibox in range(args.ibox_start, args.ibox_end + 1)
    ]


def summary_metrics(r, sim_mean, theory_mean, n_halos, args):
    frac = (sim_mean - theory_mean) / theory_mean
    window = (r >= args.r_eval_min) & (r <= args.r_eval_max)
    return {
        "n_window": int(window.sum()),
        "median_abs_frac": float(np.median(np.abs(frac[window]))),
        "mean_abs_frac": float(np.mean(np.abs(frac[window]))),
        "max_abs_frac": float(np.max(np.abs(frac[window]))),
        "mean_signed_frac": float(np.mean(frac[window])),
        "mean_n_halos": float(np.mean(n_halos)),
    }


def per_imodel_metrics(r, imodels, xi_sim, xi_theory, n_halos, args):
    out = {}
    for imodel in np.unique(imodels):
        keep = imodels == imodel
        metrics = summary_metrics(
            r, xi_sim[keep].mean(axis=0), xi_theory[keep].mean(axis=0),
            n_halos[keep], args,
        )
        metrics["n_boxes"] = int(keep.sum())
        out[str(int(imodel))] = metrics
    return out


def save_outputs(out, args, requested_edges, r_edges, r, mass_bin_edges,
                 imodels, iboxes, xi_sim, xi_theory, counts, n_halos,
                 validity_by_imodel):
    out.mkdir(parents=True, exist_ok=True)
    sim_mean = xi_sim.mean(axis=0)
    theory_mean = xi_theory.mean(axis=0)
    sim_sem = sem(xi_sim)
    theory_sem = sem(xi_theory)
    frac = (sim_mean - theory_mean) / theory_mean
    metrics = summary_metrics(r, sim_mean, theory_mean, n_halos, args)
    metrics.update({
        "n_boxes": int(xi_sim.shape[0]),
        "n_imodels": int(np.unique(imodels).size),
    })
    metrics_by_imodel = per_imodel_metrics(
        r, imodels, xi_sim, xi_theory, n_halos, args,
    )

    np.savez(
        out / "result.npz",
        gravity=args.gravity,
        redshift=args.redshift,
        imodels=imodels,
        iboxes=iboxes,
        requested_r_edges=requested_edges,
        r_edges=r_edges,
        r=r,
        mass_edges=mass_bin_edges,
        xi_hh_sim_boxes=xi_sim,
        xi_hh_theory_boxes=xi_theory,
        xi_hh_sim_mean=sim_mean,
        xi_hh_sim_sem=sim_sem,
        xi_hh_theory_mean=theory_mean,
        xi_hh_theory_sem=theory_sem,
        frac_residual=frac,
        mass_bin_counts=counts,
        n_halos=n_halos,
    )
    imodel_rows = []
    for imodel_text, model_metrics in metrics_by_imodel.items():
        imodel_rows.append([
            int(imodel_text),
            model_metrics["n_boxes"],
            model_metrics["mean_n_halos"],
            model_metrics["median_abs_frac"],
            model_metrics["mean_abs_frac"],
            model_metrics["max_abs_frac"],
            model_metrics["mean_signed_frac"],
        ])
    np.savetxt(
        out / "per_imodel_metrics.csv",
        np.asarray(imodel_rows, dtype=float),
        delimiter=",",
        header=(
            "imodel,n_boxes,mean_n_halos,median_abs_frac,mean_abs_frac,"
            "max_abs_frac,mean_signed_frac"
        ),
        comments="",
    )
    np.savetxt(
        out / "comparison_table.csv",
        np.column_stack([r, sim_mean, sim_sem, theory_mean, theory_sem, frac, np.abs(frac)]),
        delimiter=",",
        header=(
            "r_mpc_h,xi_hh_sim_mean,xi_hh_sim_sem,xi_hh_theory_mean,"
            "xi_hh_theory_sem,frac_residual_sim_minus_theory,abs_frac_residual"
        ),
        comments="",
    )
    with (out / "summary.json").open("w") as f:
        json.dump(
            {
                "metrics": metrics,
                "metrics_by_imodel": metrics_by_imodel,
                "validity_by_imodel": validity_by_imodel,
            },
            f,
            indent=2,
            sort_keys=True,
        )

    r2 = r**2
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(r, r2 * (sim_mean - sim_sem), r2 * (sim_mean + sim_sem), alpha=0.25)
    ax.plot(r, r2 * sim_mean, "o-", ms=3, label="simulation halos")
    ax.plot(r, r2 * theory_mean, "k--", label="haloemu integrated")
    ax.set_xscale("log")
    ax.set_xlim(args.r_min, args.r_max)
    ax.set_xlabel(r"$r$ [$h^{-1}$ Mpc]")
    ax.set_ylabel(r"$r^2 \xi_{hh}(r)$ [$(h^{-1}{\rm Mpc})^2$]")
    ax.axvspan(args.r_eval_min, args.r_eval_max, alpha=0.05, color="green")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(0.0, color="0.5", lw=1)
    ax.plot(r, frac, "o-", ms=3)
    ax.set_xscale("log")
    ax.set_xlim(args.r_min, args.r_max)
    ax.set_xlabel(r"$r$ [$h^{-1}$ Mpc]")
    ax.set_ylabel(r"$(\xi_{\rm sim}-\xi_{\rm emu})/\xi_{\rm emu}$")
    ax.axvspan(args.r_eval_min, args.r_eval_max, alpha=0.05, color="green")
    fig.tight_layout()
    fig.savefig(out / "fractional_residual.png", dpi=140)
    plt.close(fig)

    return metrics


def run(args):
    mass_bin_edges = mass_edges(args.logm_min, args.logm_max, args.dlogm)
    r_edges, requested_edges = radial_edges(args)
    r = 0.5 * (r_edges[:-1] + r_edges[1:])

    pairs = realization_pairs(args)
    emulator_cache = {}
    validity_by_imodel = {}
    imodel_rows = []
    ibox_rows = []
    xi_sim = []
    xi_theory = []
    counts_rows = []
    n_halos = []
    for imodel, ibox in pairs:
        if imodel not in emulator_cache:
            xihh, validity = haloemu_xihh(
                args.gravity, args.redshift, imodel,
                mass_bin_edges, r, args.emulator_route,
            )
            emulator_cache[imodel] = xihh
            validity_by_imodel[str(imodel)] = validity
        halos = read_halo_hdf5(str(halo_path(args.gravity, args.redshift, imodel, ibox)))
        logm, positions = select_halos(halos, args.logm_min, args.logm_max)
        counts = count_mass_bins(logm, mass_bin_edges)
        r_meas, xi_meas = _measure_xi_gg_pycorr(positions, hc_config.BOX_SIZE, r_edges)
        if not np.allclose(r_meas, r):
            raise ValueError("pycorr and emulator r grids differ")
        imodel_rows.append(imodel)
        ibox_rows.append(ibox)
        xi_sim.append(np.asarray(xi_meas, dtype=float))
        xi_theory.append(integrate_xihh_with_counts(emulator_cache[imodel], counts))
        counts_rows.append(counts)
        n_halos.append(logm.size)
        print(
            f"imodel={imodel} ibox={ibox} Nhalo={logm.size} "
            f"logM=[{args.logm_min},{args.logm_max}]",
            flush=True,
        )

    out = Path(args.out)
    metrics = save_outputs(
        out, args, requested_edges, r_edges, r, mass_bin_edges,
        np.asarray(imodel_rows, dtype=int), np.asarray(ibox_rows, dtype=int),
        np.asarray(xi_sim), np.asarray(xi_theory),
        np.asarray(counts_rows), np.asarray(n_halos), validity_by_imodel,
    )
    print(f"metrics {metrics}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gravity", default="LCDM")
    parser.add_argument("--redshift", type=float, default=0.25)
    parser.add_argument("--imodel", type=int, default=0)
    parser.add_argument("--imodel-start", type=int)
    parser.add_argument("--imodel-end", type=int)
    parser.add_argument("--ibox-start", type=int, default=1)
    parser.add_argument("--ibox-end", type=int, default=20)
    parser.add_argument("--logm-min", type=float, default=12.5)
    parser.add_argument("--logm-max", type=float, default=14.0)
    parser.add_argument("--dlogm", type=float, default=0.05)
    parser.add_argument("--r-min", type=float, default=1.0)
    parser.add_argument("--r-max", type=float, default=100.0)
    parser.add_argument("--r-nedges", type=int, default=25)
    parser.add_argument("--emulator-r-min", type=float, default=2.5)
    parser.add_argument("--r-eval-min", type=float, default=5.0)
    parser.add_argument("--r-eval-max", type=float, default=30.0)
    parser.add_argument("--emulator-route", choices=["auto", "exact", "bbar"], default="auto")
    parser.add_argument(
        "--out",
        default="results/haloemu_xihh_integrated_logm12p5_14p0_imodel0_ibox1_20",
    )
    args = parser.parse_args()
    if args.ibox_end < args.ibox_start:
        raise ValueError("--ibox-end must be >= --ibox-start")
    run(args)


if __name__ == "__main__":
    main()
