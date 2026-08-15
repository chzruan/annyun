"""Generate examples/mock_vs_theory.ipynb using run_consistency_jensen."""
import json, pathlib

cells_md = [
    "# annyun: mock vs theory consistency\n\n"
    "Compare ξ_gg(r) from mock galaxy catalogues (built by `populate_hod` "
    "on the LCDM imodel=0 fiducial halocat at z=0.25, averaged over ibox=1..10) "
    "against annyun's theory prediction for the same Zheng HOD.\n\n"
    "Uses `run_consistency_jensen`: theory evaluates the HOD per halo and "
    "sums into xi_hh mass bins (instead of evaluating at bin centres), "
    "sidestepping Jensen's-inequality bias near the HOD threshold.\n",
]

cells_code = [
"""import numpy as np
import matplotlib.pyplot as plt

from annyun import ZhengHOD, NFWProfile
from annyun._consistency import run_consistency_jensen
""",
"""hod = ZhengHOD(logMcut=12.7, logM1=13.8, alpha=1.0, sigma=0.3, kappa=1.0)
profile = NFWProfile(c_model="duffy08", halo_def="200m")

res = run_consistency_jensen(
    gravity="LCDM", redshift=0.25, imodel=0, iboxes=range(1, 11),
    hod=hod, profile=profile,
    seed=0,
)
print(f"N_box = {res['mock_xi_gg'].shape[0]}, N_r = {res['r'].size}")
print(f"n_c = {res['n_c']:.3e}, n_s = {res['n_s']:.3e}, n_g = {res['n_g']:.3e}")
print(f"f_c = {res['f_c']:.3f}, f_s = {res['f_s']:.3f}")
""",
"""fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, height_ratios=[2, 1])

r = res["r"]
ax = axes[0]
ax.fill_between(r, res["mock_mean"] - res["mock_sem"], res["mock_mean"] + res["mock_sem"],
                alpha=0.3, label=r"mock $\\langle\\xi\\rangle \\pm 1\\sigma_{\\rm mean}$")
ax.plot(r, res["mock_mean"], 'o-', label="mock mean", ms=4)
ax.plot(r, res["theory_xi_gg"], 'k--', label="annyun theory (Jensen)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylabel(r"$\\xi_{gg}(r)$")
ax.axvspan(5.0, 30.0, alpha=0.05, color="green", label="test window 5-30 Mpc/h")
ax.legend()

ax = axes[1]
resid = (res["mock_mean"] - res["theory_xi_gg"]) / res["theory_xi_gg"]
err = res["mock_sem"] / np.abs(res["theory_xi_gg"])
ax.errorbar(r, resid, yerr=err, fmt='o', ms=4)
ax.axhline(0, color='k', lw=0.5)
ax.axhline(0.2, color='gray', lw=0.5, ls=':')
ax.axhline(-0.2, color='gray', lw=0.5, ls=':')
ax.axvspan(5.0, 30.0, alpha=0.05, color="green")
ax.set_xscale("log")
ax.set_xlabel(r"$r$ [Mpc/h]")
ax.set_ylabel(r"$(\\langle{\\rm mock}\\rangle - {\\rm theory}) / {\\rm theory}$")
ax.set_ylim(-0.5, 0.5)
plt.tight_layout(); plt.show()
""",
"""window = (res["r"] >= 5.0) & (res["r"] <= 30.0)
frac = np.abs(res["mock_mean"] - res["theory_xi_gg"]) / np.abs(res["theory_xi_gg"])
print(f"Fractional agreement on r ∈ [5, 30] Mpc/h:")
print(f"  peak |frac|: {frac[window].max():.3f}")
print(f"  bins within 20%: {(frac[window] < 0.2).sum()}/{window.sum()}")
window1 = (res["r"] >= 1.0) & (res["r"] <= 30.0)
print(f"Fractional agreement on r ∈ [1, 30] Mpc/h:")
print(f"  peak |frac|: {frac[window1].max():.3f}")
""",
]

cells = []
for md in cells_md:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)})
for code in cells_code:
    cells.append({
        "cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
        "source": code.splitlines(keepends=True),
    })

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
pathlib.Path("examples").mkdir(exist_ok=True)
pathlib.Path("examples/mock_vs_theory.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote examples/mock_vs_theory.ipynb")
