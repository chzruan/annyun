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
from annyun._consistency import run_consistency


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
    p.add_argument("--out", default="results/")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    hod = ZhengHOD(
        logMcut=args.logMcut, logM1=args.logM1,
        alpha=args.alpha, sigma=args.sigma, kappa=args.kappa,
    )
    profile = NFWProfile(c_model=args.c_model, halo_def=args.halo_def)

    res = run_consistency(
        gravity=args.gravity, redshift=args.redshift, imodel=args.imodel,
        iboxes=args.iboxes, hod=hod, profile=profile, seed=args.seed,
    )

    np.savez(
        out_dir / "result.npz",
        r=res["r"], theory_xi_gg=res["theory_xi_gg"],
        mock_xi_gg=res["mock_xi_gg"], mock_mean=res["mock_mean"],
        mock_sem=res["mock_sem"], pass_mask=res["pass_mask"],
    )

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, height_ratios=[2, 1])
    r = res["r"]
    ax = axes[0]
    ax.fill_between(r, res["mock_mean"] - res["mock_sem"], res["mock_mean"] + res["mock_sem"], alpha=0.3)
    ax.plot(r, res["mock_mean"], "o-", ms=4, label="mock mean")
    ax.plot(r, res["theory_xi_gg"], "k--", label="theory")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylabel(r"$\xi_{gg}(r)$")
    ax.axvspan(5.0, 30.0, alpha=0.05, color="green")
    ax.legend()

    ax = axes[1]
    resid = (res["mock_mean"] - res["theory_xi_gg"]) / res["theory_xi_gg"]
    err = res["mock_sem"] / np.abs(res["theory_xi_gg"])
    ax.errorbar(r, resid, yerr=err, fmt="o", ms=4)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("log"); ax.set_xlabel(r"$r$ [Mpc/h]")
    ax.set_ylabel(r"$\Delta\xi/\xi$")
    ax.axvspan(5.0, 30.0, alpha=0.05, color="green")
    plt.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=120)

    window = (r >= 5.0) & (r <= 30.0)
    frac = np.abs(res["mock_mean"] - res["theory_xi_gg"]) / np.abs(res["theory_xi_gg"])
    within = (frac[window] < 0.2).sum()
    total = int(window.sum())
    print(f"wrote {out_dir}/result.npz and {out_dir}/comparison.png")
    print(f"|Δξ|/|theory| < 20% on r ∈ [5, 30] Mpc/h: {within}/{total}")


if __name__ == "__main__":
    main()
