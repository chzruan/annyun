"""HOD-populate: build a mock galaxy catalogue from a halo catalogue.

Core function lives here with no halocat / pycorr dependency. The
DEGRACE loader-and-pipeline glue (formerly `annyun._consistency`) moved to
halobias on 2026-12-04:
`analysis/annyun_degrace_validation_20261204_v1/scripts/annyun_consistency.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._nfw_sampler import sample_nfw_radius
from .cosmology import validate_flat_lcdm
from .hod import HOD
from .profiles import Profile

if TYPE_CHECKING:
    from .velocity import GalaxyVelocityDispersionProvider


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
        interpolate silently. A provider with a ``sample(logM=, rng=)``
        method (:class:`annyun.velocity.HaloDispersionVelocityBias`) instead
        draws one dispersion per halo, shared by its central and satellites;
        the draw is made after every position, so the positions do not depend
        on the velocity scheme.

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
        'sigma_h' : optional
            The drawn one-dimensional dispersion of each galaxy's host halo,
            returned exactly when the provider draws one per halo.
    """
    if not isinstance(hod, HOD):
        raise TypeError("hod must be an annyun.HOD instance")
    if not isinstance(profile, Profile):
        raise TypeError("profile must be an annyun.Profile instance")
    validate_flat_lcdm(cosmo)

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
            if callable(getattr(velocity_dispersions, "sample", None)):
                empty.update(sigma_h=np.zeros(0))
        return empty

    logM = np.log10(M)

    p_c = np.asarray(hod.N_c(logM), dtype=float)
    lam_s = np.asarray(hod.N_s(logM), dtype=float)
    if p_c.shape != (n_h,) or lam_s.shape != (n_h,):
        raise ValueError("hod.N_c and hod.N_s must return arrays matching halo mass shape")
    if not np.all(np.isfinite(p_c)) or not np.all(np.isfinite(lam_s)):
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
    # This sampler realizes the default moment convention whatever the HOD
    # declares, so its feasibility constraint is checked unconditionally.
    hod.check_realizable(logM, N_c=p_c, N_s=lam_s)
    p_sat_nonzero = -np.expm1(-lam_s)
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
        if np.any(c_per_sat < 1.0):
            # the fixed number of steps of the radius sampler does not always converge there (errors of 1e-3 in the
            # enclosed fraction); reached only by a strong concentration_bias in very massive haloes
            raise ValueError("satellite concentrations below one are outside the range of the radius sampler")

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
    out_sigma_h = None
    satellite_shape = None
    if velocity_dispersions is not None:
        from .velocity import (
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
        if not np.all(np.isfinite(velocity_halo)):
            raise ValueError("halo vx, vy, and vz must be finite")

        sample = getattr(velocity_dispersions, "sample", None)
        if callable(sample):
            # one dispersion per halo, drawn after every position
            drawn = sample(logM=logM, rng=rng)
            fields = {}
            for name in ("sigma_h", "sigma_c", "sigma_s"):
                values = np.asarray(getattr(drawn, name), dtype=float)
                if values.shape != (n_h,):
                    raise ValueError(
                        f"sampled {name} has shape {values.shape}; "
                        f"expected ({n_h},)"
                    )
                if not np.all(np.isfinite(values)) or np.any(values < 0.0):
                    raise ValueError(
                        f"sampled {name} must be finite and non-negative"
                    )
                fields[name] = values
            sigma_c, sigma_s = fields["sigma_c"], fields["sigma_s"]
            out_sigma_h = np.concatenate(
                [fields["sigma_h"][central_host], fields["sigma_h"][sat_host]]
            )
            shape_of = getattr(velocity_dispersions, "satellite_shape", None)
            if callable(shape_of) and n_sat_total > 0:
                # the satellites' dispersion against their place in the halo;
                # no random number is drawn for it
                eta = float(getattr(profile, "concentration_bias", 1.0))
                satellite_shape = np.asarray(
                    shape_of(
                        x=np.clip(r / R_per_sat, 1.0e-6, 1.0),
                        c=c_per_sat / eta,
                        eta=eta,
                    ),
                    dtype=float,
                )
                if satellite_shape.shape != (n_sat_total,) or not np.all(
                    np.isfinite(satellite_shape)
                ) or np.any(satellite_shape < 0.0):
                    raise ValueError(
                        "the satellites' radial shape must be finite and "
                        "non-negative, one value per satellite"
                    )
        else:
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
        if satellite_shape is not None:
            satellite_residual *= satellite_shape[:, None]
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
    if out_sigma_h is not None:
        result["sigma_h"] = out_sigma_h
    return result
