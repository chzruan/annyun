"""Output container for HaloModel.galaxy_clustering."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MassResolutionSensitivity:
    """Difference between a fine and a coarsened mass grid.

    A *sensitivity* diagnostic only: agreement between two resolutions bounds
    neither the error of the finer one nor the continuum limit, which is why
    ``convergence_claim`` is always ``False``.
    """

    coarse_logM: np.ndarray
    delta_n_c: float
    delta_n_s: float
    delta_n_g: float
    delta_xi_gg: np.ndarray
    convergence_claim: bool = False


@dataclass(frozen=True)
class ClusteringResult:
    """Galaxy clustering totals and their per-component decomposition.

    A component normalized by a vanishing tracer density is ``NaN``, not zero:
    for a central-only sample there are no satellite pairs to correlate, so
    ``xi_1h_cs``, ``xi_1h_ss``, ``xi_2h_cs`` and ``xi_2h_ss`` are undefined
    rather than null. The totals ``xi_gg`` and ``P_gg`` remain well defined,
    because such a component enters weighted by that same vanishing density.
    """

    r: np.ndarray
    k: np.ndarray

    # number densities
    n_c: float
    n_s: float
    n_g: float
    f_c: float
    f_s: float

    # configuration-space components and total
    xi_gg: np.ndarray
    xi_1h_cs: np.ndarray
    xi_1h_ss: np.ndarray
    xi_2h_cc: np.ndarray
    xi_2h_cs: np.ndarray
    xi_2h_ss: np.ndarray

    # Fourier-space components and total
    P_gg: np.ndarray
    P_1h_cs: np.ndarray
    P_1h_ss: np.ndarray
    P_2h_cc: np.ndarray
    P_2h_cs: np.ndarray
    P_2h_ss: np.ndarray
