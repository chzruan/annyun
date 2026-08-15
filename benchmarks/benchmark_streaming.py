"""Benchmark the native NIG streaming integral.

The setup uses a central-only halo model so pair-kernel construction remains
small and the timed region isolates raw-density interpolation, LOS projection,
NIG parameter matching/PDF evaluation, and y integration.

Run with

    micromamba run -n cosemu python3 benchmarks/benchmark_streaming.py
"""

from __future__ import annotations

import argparse
import gc
import time
import tracemalloc

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from annyun import HOD, HaloModel, NFWProfile, TabulatedHaloPairMoments


class _CentralOnlyHOD(HOD):
    def N_c(self, logM):
        return np.ones_like(np.asarray(logM, dtype=float))

    def N_s(self, logM):
        return np.zeros_like(np.asarray(logM, dtype=float))


def _build(n_mass: int, n_radius: int):
    logM = np.linspace(11.5, 14.5, n_mass)
    radius = np.geomspace(1.0e-3, 180.0, n_radius)
    shape = (n_mass, n_mass, n_radius)
    variance = 250.0**2
    fourth = 4.0 * variance**2
    halo_model = HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=np.ones(n_mass),
        r=radius,
        xi_hh=np.zeros(shape),
        profile=NFWProfile(),
    )
    halo_velocity = TabulatedHaloPairMoments(
        r=radius,
        logM=logM,
        m10=np.broadcast_to(
            -180.0 * np.exp(-radius[None, None, :] / 20.0),
            shape,
        ),
        c20=np.full(shape, variance),
        c02=np.full(shape, variance),
        c30=np.zeros(shape),
        c12=np.zeros(shape),
        c40=np.full(shape, fourth),
        c22=np.full(shape, fourth / 3.0),
        c04=np.full(shape, fourth),
    )
    return halo_model.galaxy_velocity_moments(
        _CentralOnlyHOD(),
        halo_velocity,
        sigma_c_sq=np.zeros(n_mass),
        sigma_s_sq=np.zeros(n_mass),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-mass", type=int, default=24)
    parser.add_argument("--n-radius", type=int, default=256)
    parser.add_argument("--n-s", type=int, default=32)
    parser.add_argument("--n-mu", type=int, default=48)
    parser.add_argument("--n-y", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    for name in ("n_mass", "n_radius", "n_s", "n_mu", "n_y", "repeat"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")

    velocity = _build(args.n_mass, args.n_radius)
    model = velocity.streaming_model(
        velocity_per_distance=100.0,
        pdf_model="nig",
        y_max=120.0,
        n_y=args.n_y,
        radius_chunk_size=8,
    )
    separation = np.geomspace(0.5, 60.0, args.n_s)
    mu, _ = np.polynomial.legendre.leggauss(args.n_mu)

    samples = []
    for _ in range(args.repeat):
        gc.collect()
        tracemalloc.start()
        start = time.perf_counter()
        result = model.correlation(separation, mu)
        seconds = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if not np.all(np.isfinite(result.xi)):
            raise RuntimeError("benchmark produced non-finite xi")
        samples.append((seconds, peak / 1024.0**2))

    print("nM nr ns nmu ny seconds peak_MiB")
    for seconds, peak_mib in samples:
        print(
            f"{args.n_mass:d} {args.n_radius:d} {args.n_s:d} "
            f"{args.n_mu:d} {args.n_y:d} {seconds:.4f} {peak_mib:.2f}"
        )


if __name__ == "__main__":
    main()
