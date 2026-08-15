"""HOD-populate: build a mock galaxy catalogue from a halo catalogue.

Core function lives here with no halocat / pycorr dependency. The
loader-and-pipeline glue lives in `annyun._consistency`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._nfw_sampler import sample_nfw_radius
from .hod import HOD
from .profiles import Profile

if TYPE_CHECKING:
    from .velocity_moments import GalaxyVelocityDispersionProvider


def populate_hod(
    halos,
    hod,
    profile,
    cosmo,
    z,
    box_size,
    rng=None,
    velocity_dispersions: GalaxyVelocityDispersionProvider | None = None,
):
    """Populate halos with mock galaxies under the given HOD.

    Parameters
    ----------
    halos : dict
        Halo arrays with keys 'x', 'y', 'z', 'Mtot' (Mpc/h, M_sun/h).
        Other keys are ignored.
    hod : HOD
        annyun HOD instance defining N_c(logM), N_s(logM).
    profile : Profile
        annyun Profile instance; supplies c(M) and R_h(M).
    cosmo : astropy FlatLambdaCDM
    z : float
    box_size : float, Mpc/h
    rng : np.random.Generator, optional. Default: np.random.default_rng().
    velocity_dispersions : GalaxyVelocityDispersionProvider, optional
        Residual one-component central and satellite velocity variances. When
        supplied, ``halos`` must also contain ``vx``, ``vy``, and ``vz`` in a
        velocity unit consistent with the provider. Galaxy velocities are the
        host bulk velocity plus an independent, zero-mean, isotropic Gaussian
        residual. The provider is evaluated on the sorted unique halo masses;
        tabulated providers therefore require that exact grid and never
        interpolate silently.

    Notes
    -----
    The sampling convention matches the default HOD theory moments:
    satellites are Poisson with unconditional mean ``N_s`` and any halo with
    one or more satellites is assigned a central. For satellite-free halos,
    centrals are drawn with the conditional probability required to preserve
    ``E[N_c]``. This realizes ``E[N_c N_s] = E[N_s]`` and
    ``E[N_s(N_s-1)] = E[N_s]^2`` when feasible.

    Returns
    -------
    galaxies : dict with arrays of shape (N_gal,):
        'x', 'y', 'z' : Mpc/h, wrapped to [0, box_size)
        'gtype'       : int8, 0=central, 1=satellite
        'host_idx'    : int64, index into input halo arrays
        'vx', 'vy', 'vz' : optional
            Galaxy velocities, returned exactly when
            ``velocity_dispersions`` is supplied.
    """
    if not isinstance(hod, HOD):
        raise TypeError("hod must be an annyun.HOD instance")
    if not isinstance(profile, Profile):
        raise TypeError("profile must be an annyun.Profile instance")

    if rng is None:
        rng = np.random.default_rng()

    x_h = np.asarray(halos["x"], dtype=float)
    y_h = np.asarray(halos["y"], dtype=float)
    z_h = np.asarray(halos["z"], dtype=float)
    M = np.asarray(halos["Mtot"], dtype=float)
    n_h = M.size

    if n_h == 0:
        empty = {
            "x": np.zeros(0),
            "y": np.zeros(0),
            "z": np.zeros(0),
            "gtype": np.zeros(0, dtype=np.int8),
            "host_idx": np.zeros(0, dtype=np.int64),
        }
        if velocity_dispersions is not None:
            empty.update(vx=np.zeros(0), vy=np.zeros(0), vz=np.zeros(0))
        return empty

    logM = np.log10(M)

    p_c = np.asarray(hod.N_c(logM), dtype=float)
    lam_s = np.asarray(hod.N_s(logM), dtype=float)
    if p_c.shape != (n_h,) or lam_s.shape != (n_h,):
        raise ValueError("hod.N_c and hod.N_s must return arrays matching halo mass shape")
    if np.any(~np.isfinite(p_c)) or np.any(~np.isfinite(lam_s)):
        raise ValueError("hod.N_c and hod.N_s must be finite")
    if np.any((p_c < 0.0) | (p_c > 1.0)):
        raise ValueError("hod.N_c must be in [0, 1]")
    if np.any(lam_s < 0.0):
        raise ValueError("hod.N_s must be non-negative")

    # --- Satellites ---
    n_s_per_halo = rng.poisson(lam_s)
    n_sat_total = int(n_s_per_halo.sum())

    # --- Centrals ---
    # Preserve E[N_c] while enforcing central presence for every satellite halo.
    p_sat_nonzero = -np.expm1(-lam_s)
    infeasible = p_sat_nonzero > p_c + 1e-12
    if np.any(infeasible):
        first = int(np.flatnonzero(infeasible)[0])
        raise ValueError(
            "HOD cannot realize both E[N_c] and E[N_c N_s]=E[N_s] with "
            "Poisson satellites: P(N_s>0) exceeds N_c for at least one halo "
            f"(index {first}, N_c={p_c[first]:.3g}, N_s={lam_s[first]:.3g})"
        )
    p_sat_zero = np.exp(-lam_s)
    p_c_given_no_sat = np.divide(
        p_c - p_sat_nonzero,
        p_sat_zero,
        out=np.zeros_like(p_c),
        where=p_sat_zero > 0.0,
    )
    p_c_given_no_sat = np.clip(p_c_given_no_sat, 0.0, 1.0)
    has_satellite = n_s_per_halo > 0
    central_mask = has_satellite | (
        (~has_satellite) & (rng.random(n_h) < p_c_given_no_sat)
    )
    central_host = np.flatnonzero(central_mask)
    c_x = x_h[central_host]
    c_y = y_h[central_host]
    c_z = z_h[central_host]

    if n_sat_total > 0:
        sat_host = np.repeat(np.arange(n_h, dtype=np.int64), n_s_per_halo)
        c_per_halo, R_per_halo = profile.c_and_R(logM, z, cosmo)
        c_per_sat = c_per_halo[sat_host]
        R_per_sat = R_per_halo[sat_host]

        u = rng.uniform(size=n_sat_total)
        r = sample_nfw_radius(u, c_per_sat, R_per_sat)

        mu = rng.uniform(-1.0, 1.0, size=n_sat_total)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_sat_total)
        sin_t = np.sqrt(1.0 - mu * mu)
        dx = r * sin_t * np.cos(phi)
        dy = r * sin_t * np.sin(phi)
        dz = r * mu

        s_x = (x_h[sat_host] + dx) % box_size
        s_y = (y_h[sat_host] + dy) % box_size
        s_z = (z_h[sat_host] + dz) % box_size
    else:
        sat_host = np.zeros(0, dtype=np.int64)
        s_x = np.zeros(0)
        s_y = np.zeros(0)
        s_z = np.zeros(0)

    # Concatenate centrals + satellites
    out_x = np.concatenate([c_x, s_x])
    out_y = np.concatenate([c_y, s_y])
    out_z = np.concatenate([c_z, s_z])
    out_gtype = np.concatenate([
        np.zeros(central_host.size, dtype=np.int8),
        np.ones(n_sat_total, dtype=np.int8),
    ])
    out_host = np.concatenate([
        central_host.astype(np.int64),
        sat_host,
    ])

    out_velocity = None
    if velocity_dispersions is not None:
        from .velocity_moments import (
            GalaxyVelocityDispersionProvider,
            validate_evaluated_dispersions,
        )

        if not isinstance(
            velocity_dispersions,
            GalaxyVelocityDispersionProvider,
        ):
            raise TypeError(
                "velocity_dispersions must implement "
                "GalaxyVelocityDispersionProvider"
            )
        missing_velocity = [
            name for name in ("vx", "vy", "vz") if name not in halos
        ]
        if missing_velocity:
            raise ValueError(
                "velocity_dispersions requires halo vx, vy, and vz; missing "
                + ", ".join(missing_velocity)
            )
        velocity_halo = np.column_stack(
            [np.asarray(halos[name], dtype=float) for name in ("vx", "vy", "vz")]
        )
        if velocity_halo.shape != (n_h, 3):
            raise ValueError("halo vx, vy, and vz must match the halo mass shape")
        if np.any(~np.isfinite(velocity_halo)):
            raise ValueError("halo vx, vy, and vz must be finite")

        unique_logM, inverse = np.unique(logM, return_inverse=True)
        evaluated = velocity_dispersions.evaluate(logM=unique_logM)
        evaluated = validate_evaluated_dispersions(
            evaluated,
            shape=unique_logM.shape,
            tolerance=1.0e-12,
        )
        if np.any(evaluated.sigma_c_sq < 0.0) or np.any(
            evaluated.sigma_s_sq < 0.0
        ):
            raise ValueError(
                "mock velocity variances must be non-negative; even "
                "roundoff-level negative values cannot be sampled"
            )
        sigma_c = np.sqrt(evaluated.sigma_c_sq[inverse])
        sigma_s = np.sqrt(evaluated.sigma_s_sq[inverse])
        central_residual = rng.normal(size=(central_host.size, 3))
        central_residual *= sigma_c[central_host, None]
        satellite_residual = rng.normal(size=(n_sat_total, 3))
        satellite_residual *= sigma_s[sat_host, None]
        out_velocity = np.concatenate(
            [
                velocity_halo[central_host] + central_residual,
                velocity_halo[sat_host] + satellite_residual,
            ],
            axis=0,
        )

    # Enforce in-box (centrals assumed already in-box).
    out_x %= box_size
    out_y %= box_size
    out_z %= box_size

    result = {
        "x": out_x,
        "y": out_y,
        "z": out_z,
        "gtype": out_gtype,
        "host_idx": out_host,
    }
    if out_velocity is not None:
        result.update(
            vx=out_velocity[:, 0],
            vy=out_velocity[:, 1],
            vz=out_velocity[:, 2],
        )
    return result
