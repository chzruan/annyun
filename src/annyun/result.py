"""Output container for HaloModel.galaxy_clustering."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClusteringResult:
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
