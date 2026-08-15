#!/usr/bin/env python
"""Mock-vs-theory consistency for HOD-populated boxes.

By default this diagnostic uses haloemu's differential-bin xi_hh emulator
for the theory ingredient. The older cached cumulative-threshold xi_AB route
is kept as an explicit cross-check option.
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

from annyun import ZhengHOD, NFWProfile
from annyun._consistency import _fiducial_cosmo, _measure_xi_gg_pycorr
from annyun.ft import (
    interp_along_last_logx,
    paired_k_from_r,
    xi2pk_along_axis,
    pk2xi_along_axis,
)
from annyun.populate import populate_hod
from halocat import config as hc_config
from halocat.io import read_halo_hdf5
from halocat.xi_hh_rebin import cumulative_to_binned_xi_hh


def model_cosmo(gravity, imodel):
    return _fiducial_cosmo(gravity=gravity, imodel=imodel)


def xiab_path(gravity, redshift, imodel, ibox):
    return Path(hc_config.get_output_dir(gravity, redshift, imodel, ibox)) / "xi_AB_thresh.hdf5"


def halo_path(gravity, redshift, imodel, ibox):
    return Path(hc_config.get_output_dir(gravity, redshift, imodel, ibox)) / "halo.hdf5"


def mass_edges_for_dlogm(dlogm, logm_min=12.55, logm_max=14.0):
    n_bins = int(np.floor((logm_max - logm_min) / dlogm + 1e-10))
    return np.round(logm_min + dlogm * np.arange(n_bins + 1), 12)


def r_edges_for_emulator(args):
    edges = np.geomspace(args.r_min, args.r_max, args.r_nedges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    keep = centers >= args.emulator_r_min
    if not np.any(keep):
        raise ValueError("no r bins remain inside the emulator-supported range")
    first = int(np.nonzero(keep)[0][0])
    return edges[first:]


def transform_r_edges_for_emulator(args):
    edges = np.geomspace(args.transform_r_min, args.transform_r_max, args.transform_r_nedges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    keep = centers >= args.emulator_r_min
    if not np.any(keep):
        raise ValueError("no internal transform r bins remain inside the emulator-supported range")
    first = int(np.nonzero(keep)[0][0])
    return edges[first:]


def theta_for_haloemu(gravity, imodel):
    from halocat.cosmology import get_cosmology, theta_keys

    theta = get_cosmology(gravity, imodel)
    return [theta[key] for key in theta_keys(gravity)]


def load_binned_xihh_from_emulator(gravity, redshift, imodel, mass_edges,
                                   r_edges, route):
    from haloemu import get_registry

    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    res = get_registry().predict(
        "xi_hh", gravity, redshift, theta_for_haloemu(gravity, imodel),
        edges=mass_edges, r=r, route=route,
    )
    if not np.allclose(res["r"], r):
        raise ValueError("haloemu returned an unexpected r grid")
    if not np.allclose(res["bin_edges"], mass_edges):
        raise ValueError("haloemu returned unexpected mass-bin edges")
    cube = np.asarray(res["xi_hh"], dtype=float)
    if np.any(~np.isfinite(cube)):
        raise ValueError(
            "haloemu xi_hh contains non-finite values; increase "
            "--emulator-r-min to avoid the halo-exclusion wedge"
        )
    cube = 0.5 * (cube + cube.transpose(1, 0, 2))
    return r_edges, 0.5 * (mass_edges[:-1] + mass_edges[1:]), cube, res.get("validity")


def load_binned_xihh_from_xiab(gravity, redshift, imodel, ibox, dlogm,
                               logm_min, logm_max):
    path = xiab_path(gravity, redshift, imodel, ibox)
    edges = mass_edges_for_dlogm(dlogm, logm_min, logm_max)
    with h5py.File(path, "r") as f:
        thresholds = f["thresholds"][...]
        r_edges = f["r_edges"][...]
        xi_ab = f["xi_AB"][...]
        n_h_cum = f["n_h_cum"][...].astype(float)
        box_size = float(f.attrs["box_size"])

    keep = (
        (thresholds >= edges[0] - 1e-10)
        & (thresholds <= edges[-1] + dlogm + 1e-10)
        & (n_h_cum > 0.0)
    )
    thresholds = thresholds[keep]
    n_h_cum = n_h_cum[keep]
    xi_ab = xi_ab[:, keep][:, :, keep]

    centers = np.round(0.5 * (edges[:-1] + edges[1:]), 12)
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
    cube = np.where(np.isnan(cube), 0.0, cube)
    cube = 0.5 * (cube + cube.transpose(1, 0, 2))
    return r_edges, centers, cube, None


def per_bin_hod_densities(halos, hod, edges, box_size):
    mass = np.asarray(halos[hc_config.MASS_COLUMN])
    logm = np.log10(mass)
    sel = (logm >= edges[0]) & (logm < edges[-1])
    logm = logm[sel]
    idx = np.digitize(logm, edges) - 1
    n_bins = edges.size - 1
    volume = box_size ** 3

    nc = hod.N_c(logm)
    ns = hod.N_s(logm)
    ncns = hod.NcNs(logm)
    nsns = hod.NsNs_minus_1(logm)
    return {
        "n_h": np.bincount(idx, minlength=n_bins) / volume,
        "nc": np.bincount(idx, weights=nc, minlength=n_bins) / volume,
        "ns": np.bincount(idx, weights=ns, minlength=n_bins) / volume,
        "ncns": np.bincount(idx, weights=ncns, minlength=n_bins) / volume,
        "nsns": np.bincount(idx, weights=nsns, minlength=n_bins) / volume,
    }


def theory_xi_from_binned_xihh(
    r_edges, logm_centers, xihh_cube, densities,
    hod, profile, cosmo, redshift,
    transform_r_edges=None, transform_xihh_cube=None,
    two_halo_profile="point",
):
    if two_halo_profile not in {"point", "fourier"}:
        raise ValueError("--two-halo-profile must be 'point' or 'fourier'")
    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    if transform_r_edges is None:
        transform_r_edges = r_edges
    r_t = 0.5 * (transform_r_edges[:-1] + transform_r_edges[1:])
    if two_halo_profile == "fourier" and transform_xihh_cube is None:
        same_r_edges = (
            transform_r_edges.shape == r_edges.shape
            and np.allclose(transform_r_edges, r_edges)
        )
        if not same_r_edges:
            raise ValueError(
                "transform_xihh_cube is required for Fourier two-halo terms "
                "when transform_r_edges differs from r_edges"
            )
        transform_xihh_cube = xihh_cube
        r_t = r
    nc_per_bin = densities["nc"]
    ns_per_bin = densities["ns"]
    ncns_per_bin = densities["ncns"]
    nsns_per_bin = densities["nsns"]

    n_c = float(nc_per_bin.sum())
    n_s = float(ns_per_bin.sum())
    n_g = n_c + n_s
    f_c = n_c / n_g if n_g > 0.0 else 0.0
    f_s = n_s / n_g if n_g > 0.0 else 0.0
    inv_nc = 1.0 / n_c if n_c > 0.0 else 0.0
    inv_ns = 1.0 / n_s if n_s > 0.0 else 0.0

    k_t = paired_k_from_r(r_t)
    u_s_r = profile.u_r(r, logm_centers, redshift, cosmo)
    u_s_k_t = profile.u_k(k_t, logm_centers, redshift, cosmo)
    r_paired, lambda_ss_t = pk2xi_along_axis(k_t, u_s_k_t ** 2, axis=-1)
    if not np.allclose(r_paired, r_t):
        raise ValueError("profile transform r grid is inconsistent")
    lambda_ss_r = interp_along_last_logx(r_t, lambda_ss_t, r)

    xi_1cs = inv_nc * inv_ns * (ncns_per_bin[:, None] * u_s_r).sum(axis=0)
    xi_1ss = inv_ns * inv_ns * (nsns_per_bin[:, None] * lambda_ss_r).sum(axis=0)
    xi_2cc = (
        inv_nc * inv_nc
        * np.einsum("i,j,ijr->r", nc_per_bin, nc_per_bin, xihh_cube)
    )
    if two_halo_profile == "point":
        xi_2cs = (
            inv_nc * inv_ns
            * np.einsum("i,j,ijr->r", nc_per_bin, ns_per_bin, xihh_cube)
        )
        xi_2ss = (
            inv_ns * inv_ns
            * np.einsum("i,j,ijr->r", ns_per_bin, ns_per_bin, xihh_cube)
        )
    else:
        k_paired, p_hh_t = xi2pk_along_axis(r_t, transform_xihh_cube, axis=-1)
        if not np.allclose(k_paired, k_t):
            raise ValueError("xi_hh transform k grid is inconsistent")
        w2 = ns_per_bin[:, None] * u_s_k_t
        p_2cs = inv_nc * inv_ns * np.einsum("i,jk,ijk->k", nc_per_bin, w2, p_hh_t)
        p_2ss = inv_ns * inv_ns * np.einsum("ik,jk,ijk->k", w2, w2, p_hh_t)
        _, xi_2cs_t = pk2xi_along_axis(k_paired, p_2cs)
        _, xi_2ss_t = pk2xi_along_axis(k_paired, p_2ss)
        xi_2cs = interp_along_last_logx(r_t, xi_2cs_t, r)
        xi_2ss = interp_along_last_logx(r_t, xi_2ss_t, r)

    xi_gg = (
        f_c ** 2 * xi_2cc
        + 2.0 * f_c * f_s * (xi_1cs + xi_2cs)
        + f_s ** 2 * (xi_1ss + xi_2ss)
    )
    return xi_gg, {"n_c": n_c, "n_s": n_s, "n_g": n_g, "f_s": f_s}


def mock_xi_for_model(halos, hod, profile, cosmo, redshift, box_size, edges, r_edges, seed):
    mass = np.asarray(halos[hc_config.MASS_COLUMN])
    logm = np.log10(mass)
    sel = (logm >= edges[0]) & (logm < edges[-1])
    cut = {
        "x": np.asarray(halos["x"])[sel],
        "y": np.asarray(halos["y"])[sel],
        "z": np.asarray(halos["z"])[sel],
        "Mtot": mass[sel],
    }
    gals = populate_hod(cut, hod, profile, cosmo, redshift, box_size, np.random.default_rng(seed))
    r_mock, xi_mock = _measure_xi_gg_pycorr(gals, box_size, r_edges)
    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    if not np.allclose(r_mock, r):
        raise ValueError("mock and theory r grids differ")
    return xi_mock, gals["x"].size


def realization_pairs(args):
    if args.ibox_start is not None or args.ibox_end is not None:
        start = args.ibox_start if args.ibox_start is not None else args.ibox
        end = args.ibox_end if args.ibox_end is not None else start
        if end < start:
            raise ValueError("--ibox-end must be >= --ibox-start")
        return [(args.imodel, ibox) for ibox in range(start, end + 1)]
    if args.imodel_end < args.imodel_start:
        raise ValueError("--imodel-end must be >= --imodel-start")
    return [(imodel, args.ibox) for imodel in range(args.imodel_start, args.imodel_end + 1)]


def run_for_dlogm(args, dlogm):
    hod = ZhengHOD(
        logMcut=args.logMcut, logM1=args.logM1,
        alpha=args.alpha, sigma=args.sigma, kappa=args.kappa,
    )
    profile = NFWProfile(c_model=args.c_model, halo_def=args.halo_def)

    realizations = realization_pairs(args)
    theory_rows = []
    mock_rows = []
    n_gal = []
    fs_rows = []
    r_edges_ref = None
    transform_r_edges_ref = None
    mass_edges = mass_edges_for_dlogm(dlogm, args.logm_min, args.logm_max)
    logm_centers = 0.5 * (mass_edges[:-1] + mass_edges[1:])
    emulator_cache = {}
    emulator_transform_cache = {}
    validity_by_imodel = {}

    for imodel, ibox in realizations:
        transform_r_edges = None
        transform_xihh = None
        if args.xi_hh_source == "emulator":
            cache_key = imodel
            if cache_key not in emulator_cache:
                r_edges = r_edges_for_emulator(args)
                emulator_cache[cache_key] = load_binned_xihh_from_emulator(
                    args.gravity, args.redshift, imodel, mass_edges,
                    r_edges, args.emulator_route,
                )
                validity_by_imodel[str(imodel)] = emulator_cache[cache_key][3]
            transform_r_edges = transform_r_edges_for_emulator(args)
            if (
                args.two_halo_profile == "fourier"
                and cache_key not in emulator_transform_cache
            ):
                emulator_transform_cache[cache_key] = load_binned_xihh_from_emulator(
                    args.gravity, args.redshift, imodel, mass_edges,
                    transform_r_edges, args.emulator_route,
                )
            r_edges, centers, xihh, _ = emulator_cache[cache_key]
            if args.two_halo_profile == "fourier":
                transform_r_edges, _, transform_xihh, _ = emulator_transform_cache[
                    cache_key
                ]
        else:
            r_edges, centers, xihh, _ = load_binned_xihh_from_xiab(
                args.gravity, args.redshift, imodel, ibox, dlogm,
                args.logm_min, args.logm_max,
            )
        if not np.allclose(centers, logm_centers):
            raise ValueError("mass centers differ")
        if r_edges_ref is None:
            r_edges_ref = r_edges
        elif not np.allclose(r_edges_ref, r_edges):
            raise ValueError("r_edges differ across realizations")
        if transform_r_edges is not None:
            if transform_r_edges_ref is None:
                transform_r_edges_ref = transform_r_edges
            elif not np.allclose(transform_r_edges_ref, transform_r_edges):
                raise ValueError("transform r_edges differ across realizations")

        halos = read_halo_hdf5(str(halo_path(args.gravity, args.redshift, imodel, ibox)))
        cosmo = model_cosmo(args.gravity, imodel)
        densities = per_bin_hod_densities(halos, hod, mass_edges, hc_config.BOX_SIZE)
        theory_xi, meta = theory_xi_from_binned_xihh(
            r_edges, logm_centers, xihh, densities,
            hod, profile, cosmo, args.redshift,
            transform_r_edges=transform_r_edges,
            transform_xihh_cube=transform_xihh,
            two_halo_profile=args.two_halo_profile,
        )
        mock_xi, ngal = mock_xi_for_model(
            halos, hod, profile, cosmo, args.redshift, hc_config.BOX_SIZE,
            mass_edges, r_edges, args.seed + 1000 * imodel + ibox,
        )
        theory_rows.append(theory_xi)
        mock_rows.append(mock_xi)
        n_gal.append(ngal)
        fs_rows.append(meta["f_s"])
        print(
            f"dlogM={dlogm:.3f} imodel={imodel} ibox={ibox} "
            f"Ngal={ngal} f_s={meta['f_s']:.4f}",
            flush=True,
        )

    theory = np.asarray(theory_rows)
    mock = np.asarray(mock_rows)
    r = 0.5 * (r_edges_ref[:-1] + r_edges_ref[1:])
    theory_mean = theory.mean(axis=0)
    mock_mean = mock.mean(axis=0)
    mock_sem = mock.std(axis=0, ddof=1) / np.sqrt(mock.shape[0])
    frac = (mock_mean - theory_mean) / theory_mean

    out = Path(args.out) / f"dlogM_{str(dlogm).replace('.', 'p')}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "result.npz",
        xi_hh_source=args.xi_hh_source,
        emulator_route=args.emulator_route,
        two_halo_profile=args.two_halo_profile,
        imodels=np.asarray([pair[0] for pair in realizations]),
        iboxes=np.asarray([pair[1] for pair in realizations]),
        r=r,
        r_edges=r_edges_ref,
        transform_r=(
            0.5 * (transform_r_edges_ref[:-1] + transform_r_edges_ref[1:])
            if transform_r_edges_ref is not None else r
        ),
        transform_r_edges=(
            transform_r_edges_ref if transform_r_edges_ref is not None else r_edges_ref
        ),
        mass_edges=mass_edges,
        mass_centers=logm_centers,
        theory_xi_gg=theory,
        mock_xi_gg=mock,
        theory_mean=theory_mean,
        mock_mean=mock_mean,
        mock_sem=mock_sem,
        n_gal=np.asarray(n_gal),
        f_s=np.asarray(fs_rows),
    )
    if validity_by_imodel:
        with (out / "emulator_validity.json").open("w") as f:
            json.dump(validity_by_imodel, f, indent=2, sort_keys=True)
    np.savetxt(
        out / "comparison_table.csv",
        np.column_stack([r, theory_mean, mock_mean, mock_sem, frac, np.abs(frac)]),
        delimiter=",",
        header="r_mpc_h,theory_mean_xi_gg,mock_mean_xi_gg,mock_sem,frac_residual,abs_frac_residual",
        comments="",
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    r2 = r ** 2
    ax.fill_between(r, r2 * (mock_mean - mock_sem), r2 * (mock_mean + mock_sem), alpha=0.25)
    ax.plot(r, r2 * mock_mean, "o-", ms=3, label="mock mean")
    ax.plot(
        r, r2 * theory_mean, "k--",
        label=f"theory {args.xi_hh_source}/{args.two_halo_profile} dlogM={dlogm:g}",
    )
    ax.set_xscale("log")
    ax.set_xlim(1.0, 100.0)
    ax.set_xlabel(r"$r$ [$h^{-1}$ Mpc]")
    ax.set_ylabel(r"$r^2 \xi_{gg}(r)$ [$(h^{-1}{\rm Mpc})^2$]")
    ax.axvspan(5.0, 30.0, alpha=0.05, color="green")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=120)

    window = (r >= args.r_eval_min) & (r <= args.r_eval_max)
    metrics = {
        "within20": int((np.abs(frac[window]) < 0.2).sum()),
        "n_window": int(window.sum()),
        "median_abs_frac": float(np.median(np.abs(frac[window]))),
        "mean_abs_frac": float(np.mean(np.abs(frac[window]))),
        "max_abs_frac": float(np.max(np.abs(frac[window]))),
    }
    print(f"dlogM={dlogm:.3f} metrics {metrics}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gravity", default="LCDM")
    parser.add_argument("--redshift", type=float, default=0.25)
    parser.add_argument("--imodel", type=int, default=0)
    parser.add_argument("--imodel-start", type=int, default=1)
    parser.add_argument("--imodel-end", type=int, default=20)
    parser.add_argument("--ibox", type=int, default=1)
    parser.add_argument("--ibox-start", type=int)
    parser.add_argument("--ibox-end", type=int)
    parser.add_argument("--xi-hh-source", choices=["emulator", "xiab"], default="emulator")
    parser.add_argument("--emulator-route", choices=["auto", "exact", "bbar"], default="auto")
    parser.add_argument("--two-halo-profile", choices=["point", "fourier"], default="point")
    parser.add_argument("--r-min", type=float, default=1.0)
    parser.add_argument("--r-max", type=float, default=100.0)
    parser.add_argument("--r-nedges", type=int, default=25)
    parser.add_argument("--emulator-r-min", type=float, default=2.5)
    parser.add_argument("--transform-r-min", type=float, default=2.0)
    parser.add_argument("--transform-r-max", type=float, default=124.0)
    parser.add_argument("--transform-r-nedges", type=int, default=257)
    parser.add_argument("--dlogm", type=float, nargs="+", default=[0.1, 0.05])
    parser.add_argument("--logm-min", type=float, default=12.55)
    parser.add_argument("--logm-max", type=float, default=14.0)
    parser.add_argument("--logMcut", type=float, default=12.7)
    parser.add_argument("--logM1", type=float, default=13.8)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.3)
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--c-model", default="duffy08")
    parser.add_argument("--halo-def", default="200m")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--r-eval-min", type=float, default=5.0)
    parser.add_argument("--r-eval-max", type=float, default=30.0)
    parser.add_argument("--out", default="results/haloemu_ensemble_consistency")
    args = parser.parse_args()

    all_metrics = {}
    for dlogm in args.dlogm:
        all_metrics[dlogm] = run_for_dlogm(args, float(dlogm))
    print("summary", all_metrics)


if __name__ == "__main__":
    main()
