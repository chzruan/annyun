"""Small reproducible benchmark for galaxy velocity moments.

The timed region excludes ``HaloModel`` construction and includes provider
evaluation, pair-kernel construction, integration, and result combination.
Reported memory is the incremental peak observed by ``tracemalloc``.

Run with

    micromamba run -n cosemu python3 benchmarks/benchmark_velocity_moments.py
"""

from __future__ import annotations

import argparse
import gc
import time
import tracemalloc
from dataclasses import dataclass

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from annyun import (
    CallableHaloPairMoments,
    GaussianVelocityBias,
    HaloModel,
    NFWProfile,
    Profile,
    ZhengHOD,
)


class _GaussianProfile(Profile):
    def __init__(self, width=0.08):
        self.width = float(width)

    def c_and_R(self, logM, z, cosmo):
        del z, cosmo
        size = np.asarray(logM).size
        return np.ones(size), np.full(size, 6.0 * self.width)

    def u_r(self, r, logM, z, cosmo):
        del z, cosmo
        radius = np.asarray(r, dtype=float)[None, :]
        normalization = (2.0 * np.pi * self.width**2) ** -1.5
        values = normalization * np.exp(-0.5 * (radius / self.width) ** 2)
        return np.broadcast_to(values, (np.asarray(logM).size, radius.size)).copy()

    def u_k(self, k, logM, z, cosmo):
        del z, cosmo
        wave = np.asarray(k, dtype=float)[None, :]
        values = np.exp(-0.5 * (wave * self.width) ** 2)
        return np.broadcast_to(values, (np.asarray(logM).size, wave.size)).copy()


@dataclass(frozen=True)
class _Case:
    geometry: str
    n_mass: int
    n_radius: int
    higher_order: bool = False
    transform_size: int = 0
    mu_order: int = 8
    profile: str = "gaussian"
    exclusion_radius: float = 0.0

    @property
    def label(self) -> str:
        suffix = "" if self.profile == "gaussian" else f" [{self.profile}]"
        return self.geometry + suffix


def _constant(value):
    return lambda radius, mass1, mass2: (
        value + np.zeros_like(radius + mass1 + mass2)
    )


def _xi_hh_on(grid, n_mass, exclusion_radius):
    """Halo correlation with an explicit exclusion wedge, or exactly zero."""
    if exclusion_radius <= 0.0:
        return np.zeros((n_mass, n_mass, grid.size))
    radial = np.where(grid < exclusion_radius, -1.0, 0.3 * np.exp(-(grid / 8.0) ** 2))
    bias = 1.0 + 0.05 * np.arange(n_mass)
    cube = bias[:, None, None] * bias[None, :, None] * radial[None, None, :]
    # Exclusion is exact, not scaled by bias.
    return np.where(radial[None, None, :] == -1.0, -1.0, cube)


def _build(case: _Case):
    nfw = case.profile == "nfw"
    logM = np.linspace(12.5, 14.5, case.n_mass) if nfw else np.linspace(11.5, 14.5, case.n_mass)
    # A high normalization keeps this synthetic timing model away from
    # finite-window one-halo ringing in otherwise negligible large-r tails.
    dn_dlogM = np.exp(-0.8 * (logM - logM[0]))
    r = np.geomspace(3.0, 40.0, case.n_radius) if nfw else np.geomspace(2.0, 10.0, case.n_radius)
    xi_hh = _xi_hh_on(r, case.n_mass, case.exclusion_radius)
    profile = NFWProfile(c_model="duffy08", halo_def="200m") if nfw else _GaussianProfile()
    kwargs = {}
    if case.geometry in {"convolved_second_order", "convolved_fourth_order"}:
        transform_r = np.geomspace(
            1.0e-3, 60.0 if nfw else 30.0, case.transform_size
        )
        kwargs = {
            "transform_r": transform_r,
            "transform_xi_hh": _xi_hh_on(
                transform_r, case.n_mass, case.exclusion_radius
            ),
            "two_halo_profile": "fourier",
        }
    model = HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.25 if nfw else 0.0,
        logM=logM,
        dn_dlogM=dn_dlogM,
        r=r,
        xi_hh=xi_hh,
        profile=profile,
        **kwargs,
    )
    hod = ZhengHOD(12.0, 13.0, 1.0, 0.3)
    fields = {
        "m10": _constant(-150.0),
        "c20": _constant(60_000.0),
        "c02": _constant(40_000.0),
    }
    if case.higher_order:
        fields.update(
            c30=_constant(-2.0e6),
            c12=_constant(-5.0e5),
            c40=_constant(1.2e13),
            c22=_constant(5.0e12),
            c04=_constant(1.0e13),
        )
    halo_velocity = CallableHaloPairMoments(**fields)
    residual = GaussianVelocityBias(
        sigma_vir=lambda mass: 180.0 * 10.0 ** ((mass - 13.0) / 3.0),
        alpha_c=0.2,
        alpha_s=1.0,
    )
    return model, hod, halo_velocity, residual


def _measure(case: _Case, *, repeats: int):
    model, hod, halo_velocity, residual = _build(case)
    kwargs = {
        "profile_geometry": case.geometry,
        "mass_chunk_size": min(8, case.n_mass),
        "geometry_mu_order": case.mu_order,
        "geometry_radius_chunk_size": min(4, case.n_radius),
    }
    samples = []
    for repeat in range(repeats):
        gc.collect()
        tracemalloc.start()
        start = time.perf_counter()
        result = model.galaxy_velocity_moments(
            hod,
            halo_velocity,
            residual,
            **kwargs,
        )
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if not np.all(result.valid):
            raise RuntimeError("benchmark unexpectedly produced invalid total pairs")
        samples.append((elapsed, peak / 1024.0**2))
        # First exact evaluation populates the cross-profile cache. Keep both
        # cold and warm values visible instead of hiding this behavior.
        if case.geometry == "host_center" and repeat == 0 and repeats > 1:
            continue
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    if args.repeat < 1:
        raise ValueError("--repeat must be positive")
    cases = (
        _Case("host_center", 16, 64),
        _Case("host_center", 16, 64, higher_order=True),
        _Case("host_center", 32, 128),
        _Case("convolved_second_order", 4, 8, transform_size=96),
        _Case("convolved_second_order", 6, 12, transform_size=128),
        _Case(
            "convolved_fourth_order",
            4,
            8,
            higher_order=True,
            transform_size=96,
        ),
        # The Gaussian cases above are compact, smooth and free of exclusion,
        # so they measure neither the NFW cusp, the exclusion wedge, nor the
        # profile-normalization gate -- which is what actually gates entering
        # the convolved modes. These do.
        _Case(
            "convolved_second_order",
            6,
            12,
            transform_size=256,
            profile="nfw",
            exclusion_radius=2.0,
        ),
        _Case(
            "convolved_fourth_order",
            6,
            12,
            higher_order=True,
            transform_size=256,
            profile="nfw",
            exclusion_radius=2.0,
        ),
    )
    print("geometry                        order   nM   nr    run    seconds   peak_MiB")
    for case in cases:
        order = 4 if case.higher_order else 2
        for run, (seconds, peak_mib) in enumerate(
            _measure(case, repeats=args.repeat), start=1
        ):
            print(
                f"{case.label:31s} {order:5d} {case.n_mass:4d} "
                f"{case.n_radius:4d} {run:6d} {seconds:10.4f} {peak_mib:10.2f}"
            )


if __name__ == "__main__":
    main()
