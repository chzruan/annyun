#!/usr/bin/env python
"""CLI wrapper for annyun._consistency.run_consistency.

Writes result.npz and a PNG comparison figure.

Example:
    micromamba run -n cosemu python scripts/run_consistency.py \
        --iboxes 1 2 3 4 5 6 7 8 9 10 \
        --logMcut 12.7 --logM1 13.8 --alpha 1.0 --sigma 0.3 \
        --out results/lcdm_z025/
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from annyun import ZhengHOD, NFWProfile
from annyun._consistency import run_consistency, run_consistency_jensen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodel", type=int, default=0)
    p.add_argument("--iboxes", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--logMcut", type=float, default=12.7)
    p.add_argument("--logM1", type=float, default=13.8)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--c-model", default="duffy08")
    p.add_argument("--halo-def", default="200m")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--jensen-aware",
        action="store_true",
        help="evaluate HOD moments over actual halos in each xi_hh mass bin",
    )
    p.add_argument("--out", default="results/")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    hod = ZhengHOD(
        logMcut=args.logMcut, logM1=args.logM1,
        alpha=args.alpha, sigma=args.sigma, kappa=args.kappa,
    )
    profile = NFWProfile(c_model=args.c_model, halo_def=args.halo_def)

    runner = run_consistency_jensen if args.jensen_aware else run_consistency
    res = runner(
        gravity=args.gravity, redshift=args.redshift, imodel=args.imodel,
        iboxes=args.iboxes, hod=hod, profile=profile, seed=args.seed,
    )

    save_payload = {
        "r": res["r"],
        "theory_xi_gg": res["theory_xi_gg"],
        "mock_xi_gg": res["mock_xi_gg"],
        "mock_mean": res["mock_mean"],
        "mock_sem": res["mock_sem"],
        "pass_mask": res["pass_mask"],
    }
    if "r_edges" in res:
        save_payload["r_edges"] = res["r_edges"]
    if "mass_bins" in res:
        save_payload["mass_bins"] = res["mass_bins"]
    np.savez(out_dir / "result.npz", **save_payload)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    r = res["r"]
    r2 = r ** 2
    ax.fill_between(
        r,
        r2 * (res["mock_mean"] - res["mock_sem"]),
        r2 * (res["mock_mean"] + res["mock_sem"]),
        alpha=0.3,
    )
    ax.plot(r, r2 * res["mock_mean"], "o-", ms=4, label="mock mean")
    theory_label = "theory (Jensen)" if args.jensen_aware else "theory"
    ax.plot(r, r2 * res["theory_xi_gg"], "k--", label=theory_label)
    ax.set_xlim(1.0, 100.0)
    ax.set_xscale("log")
    ax.set_xlabel(r"$r$ [$h^{-1}$ Mpc]")
    ax.set_ylabel(r"$r^2 \xi_{gg}(r)$ [$(h^{-1}{\rm Mpc})^2$]")
    ax.axvspan(5.0, 30.0, alpha=0.05, color="green")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=120)

    window = (r >= 5.0) & (r <= 30.0)
    frac = np.abs(res["mock_mean"] - res["theory_xi_gg"]) / np.abs(res["theory_xi_gg"])
    np.savetxt(
        out_dir / "comparison_table.csv",
        np.column_stack([
            r,
            res["theory_xi_gg"],
            res["mock_mean"],
            res["mock_sem"],
            (res["mock_mean"] - res["theory_xi_gg"]) / res["theory_xi_gg"],
            frac,
        ]),
        delimiter=",",
        header=(
            "r_mpc_h,theory_xi_gg,mock_mean_xi_gg,mock_sem,"
            "frac_residual,abs_frac_residual"
        ),
        comments="",
    )
    within = (frac[window] < 0.2).sum()
    total = int(window.sum())
    print(f"wrote {out_dir}/result.npz, {out_dir}/comparison.png, and {out_dir}/comparison_table.csv")
    print(f"|Δξ|/|theory| < 20% on r ∈ [5, 30] Mpc/h: {within}/{total}")
    print(f"median |Δξ|/|theory| on r ∈ [5, 30] Mpc/h: {np.median(frac[window]):.3f}")
    print(f"max |Δξ|/|theory| on r ∈ [5, 30] Mpc/h: {np.max(frac[window]):.3f}")


if __name__ == "__main__":
    main()
