"""Halo Occupation Distributions."""

from abc import ABC, abstractmethod
import numpy as np
from scipy.special import erf


class HOD(ABC):
    """Mean halo-occupation moments as functions of logM.

    Subclasses MUST implement `N_c(logM)` and `N_s(logM)`. Defaults for the
    factorial moments assume at most one central per halo, satellites with
    unconditional mean `N_s`, and the moment convention

        E[N_c N_s] = E[N_s]
        E[N_s (N_s - 1)] = E[N_s]^2

    The second equality is the Poisson factorial-moment assumption; the first
    is the default central/satellite conditioning rather than a generic
    factorization into `N_c * N_s`. Override either method if the HOD
    stochasticity uses different moments. Galaxy clustering and velocity
    moments call these methods directly.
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
        vals = [self.logMcut, self.logM1, self.alpha, self.sigma, self.kappa]
        if not np.all(np.isfinite(vals)):
            raise ValueError("ZhengHOD parameters must be finite")
        if self.sigma <= 0.0:
            raise ValueError("sigma must be positive")
        if self.alpha < 0.0:
            raise ValueError("alpha must be non-negative")
        if self.kappa < 0.0:
            raise ValueError("kappa must be non-negative")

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
        sat_power = np.zeros_like(base)
        np.power(base, self.alpha, out=sat_power, where=diff > 0)
        return self.N_c(logM) * sat_power
