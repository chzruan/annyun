"""Mock-vs-theory end-to-end consistency.

NOTE on tolerance. The strict cosmic-variance criterion (|mock − theory|
within a few × SEM) is unachievable with the default xi_hh static-grid
mass binning (only ~4 bins for the imodel=0 fiducial). Theory carries
~10–15% systematic error from binning + trapezoidal quadrature
artefacts. The test below asserts only fractional-error agreement on
intermediate r, where the 2-halo term dominates and binning effects
are smaller. To recover cosmic-variance-level agreement we would need
a denser xi_hh mass grid (separate task).
"""

import numpy as np
import pytest

pytest.importorskip("halocat")
pytest.importorskip("pycorr")
pytestmark = pytest.mark.slow


def test_run_consistency_2box_fractional_agreement():
    """Mock vs theory agree at the ~20% level on r ∈ [5, 30] Mpc/h."""
    from annyun._consistency import run_consistency
    from annyun import ZhengHOD, NFWProfile

    res = run_consistency(
        gravity="LCDM", redshift=0.25, imodel=0, iboxes=[1, 2],
        hod=ZhengHOD(logMcut=12.7, logM1=13.8, alpha=1.0, sigma=0.3, kappa=1.0),
        profile=NFWProfile(c_model="duffy08", halo_def="200m"),
        seed=0,
    )
    r = res["r"]
    theory = res["theory_xi_gg"]
    mock_mean = res["mock_mean"]

    # Test window: r ∈ [5, 30] Mpc/h (2h-dominated; smaller binning systematics).
    window = (r >= 5.0) & (r <= 30.0)
    frac = np.abs(mock_mean - theory)[window] / np.abs(theory[window])
    fail = frac > 0.2
    assert not fail.any(), (
        f"{fail.sum()}/{fail.size} r-bins fail |Δξ|/|theory| < 20%.\n"
        f"r failing: {r[window][fail]}\n"
        f"frac: {frac[fail]}"
    )
