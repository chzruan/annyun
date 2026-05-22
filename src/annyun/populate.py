"""HOD-populate: build a mock galaxy catalogue from a halo catalogue.

Core function lives here with no halocat / pycorr dependency. The
loader-and-pipeline glue lives in `annyun._consistency`.
"""

import numpy as np

from ._nfw_sampler import sample_nfw_radius
from .hod import HOD
from .profiles import Profile


def populate_hod(halos, hod, profile, cosmo, z, box_size, rng=None):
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

    Returns
    -------
    galaxies : dict with arrays of shape (N_gal,):
        'x', 'y', 'z' : Mpc/h, wrapped to [0, box_size)
        'gtype'       : int8, 0=central, 1=satellite
        'host_idx'    : int64, index into input halo arrays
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
        return {
            "x": np.zeros(0),
            "y": np.zeros(0),
            "z": np.zeros(0),
            "gtype": np.zeros(0, dtype=np.int8),
            "host_idx": np.zeros(0, dtype=np.int64),
        }

    logM = np.log10(M)

    # --- Centrals ---
    p_c = np.asarray(hod.N_c(logM), dtype=float)
    central_mask = rng.random(n_h) < p_c
    central_host = np.flatnonzero(central_mask)
    c_x = x_h[central_host]
    c_y = y_h[central_host]
    c_z = z_h[central_host]

    # --- Satellites ---
    lam_s = np.asarray(hod.N_s(logM), dtype=float)
    n_s_per_halo = rng.poisson(lam_s)
    n_sat_total = int(n_s_per_halo.sum())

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

    # Enforce in-box (centrals assumed already in-box).
    out_x %= box_size
    out_y %= box_size
    out_z %= box_size

    return {
        "x": out_x,
        "y": out_y,
        "z": out_z,
        "gtype": out_gtype,
        "host_idx": out_host,
    }
