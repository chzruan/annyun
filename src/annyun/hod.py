"""Halo Occupation Distributions."""

from abc import ABC, abstractmethod
import numpy as np
from scipy.special import erf


class HOD(ABC):
    """Mean halo-occupation moments as functions of logM.

    Subclasses MUST implement `N_c(logM)` and `N_s(logM)`. Defaults for the
    factorial moments assume ≤1 central per halo (so ⟨N_c N_s⟩ = ⟨N_s⟩) and
    Poisson satellites (so ⟨N_s(N_s−1)⟩ = ⟨N_s⟩²). Override if needed.
    """

    @abstractmethod
    def N_c(self, logM): ...

    @abstractmethod
    def N_s(self, logM): ...

    def NcNs(self, logM):
        return self.N_s(logM)

    def NsNs_minus_1(self, logM):
        return self.N_s(logM) ** 2


class ZhengHOD(HOD):
    def __init__(self, logMcut, logM1, alpha, sigma, kappa=1.0):
        self.logMcut = float(logMcut)
        self.logM1 = float(logM1)
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.kappa = float(kappa)

    def N_c(self, logM):
        logM = np.asarray(logM, dtype=float)
        return 0.5 * (1.0 + erf((logM - self.logMcut) / (np.sqrt(2.0) * self.sigma)))

    def N_s(self, logM):
        logM = np.asarray(logM, dtype=float)
        M = 10.0 ** logM
        M_cut = 10.0 ** self.logMcut
        M_1 = 10.0 ** self.logM1
        diff = M - self.kappa * M_cut
        base = np.where(diff > 0, diff / M_1, 0.0)
        return self.N_c(logM) * base ** self.alpha
