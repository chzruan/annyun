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

    Those two defaults are only jointly realizable where
    `P(N_s > 0) = 1 - exp(-N_s) <= N_c`; see `check_realizable`, which both
    the theory and `populate_hod` apply so that neither accepts an occupation
    model the other rejects.
    """

    @abstractmethod
    def N_c(self, logM): ...

    @abstractmethod
    def N_s(self, logM): ...

    def NcNs(self, logM):
        return self.N_s(logM)

    def NsNs_minus_1(self, logM):
        return self.N_s(logM) ** 2

    def uses_default_pair_moments(self):
        """Whether both factorial moments are the base-class defaults.

        The realizability constraint below follows from those defaults alone,
        so a subclass supplying its own `NcNs` / `NsNs_minus_1` is not bound
        by it and is not checked.
        """
        return (
            type(self).NcNs is HOD.NcNs
            and type(self).NsNs_minus_1 is HOD.NsNs_minus_1
        )

    def check_realizable(self, logM, *, N_c=None, N_s=None, tolerance=1e-12):
        """Raise unless the default moments have a stochastic realization.

        `E[N_c N_s] = E[N_s]` says every halo hosting a satellite also hosts a
        central, and `E[N_s (N_s - 1)] = E[N_s]^2` says satellites are Poisson
        with unconditional mean `N_s`. Together they require
        `P(N_s > 0) = 1 - exp(-N_s) <= N_c`; no sampler can satisfy both where
        that fails.

        Pass `N_c` / `N_s` when they have already been evaluated on `logM` to
        avoid evaluating them twice.
        """
        logM = np.asarray(logM, dtype=float)
        N_c = np.asarray(self.N_c(logM) if N_c is None else N_c, dtype=float)
        N_s = np.asarray(self.N_s(logM) if N_s is None else N_s, dtype=float)
        p_satellite = -np.expm1(-N_s)
        infeasible = p_satellite > N_c + float(tolerance)
        if not np.any(infeasible):
            return
        first = int(np.flatnonzero(infeasible)[0])
        mass = float(np.broadcast_to(logM, N_c.shape).ravel()[first])
        raise ValueError(
            "HOD cannot realize both E[N_c] and E[N_c N_s]=E[N_s] with "
            "Poisson satellites: P(N_s>0) exceeds N_c at "
            f"log10M={mass:.4f} "
            f"(N_c={float(N_c.ravel()[first]):.3g}, "
            f"N_s={float(N_s.ravel()[first]):.3g})"
        )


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
