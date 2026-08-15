"""Runnable galaxy velocity-moment example with user-supplied ingredients.

Run from an editable checkout with

    micromamba run -n cosemu python3 examples/velocity_moments_numpy.py

Only NumPy and annyun's required dependencies are used; plotting is optional
and deliberately omitted.
"""

from __future__ import annotations

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from annyun import (
    CallableHaloPairMoments,
    GaussianVelocityBias,
    HaloModel,
    Profile,
    ZhengHOD,
)


class GaussianSatelliteProfile(Profile):
    """Simple normalized user profile with a mass-dependent width."""

    @staticmethod
    def _width(logM):
        return 0.16 * 10.0 ** ((np.asarray(logM, dtype=float) - 13.0) / 3.0)

    def c_and_R(self, logM, z, cosmo):
        del z, cosmo
        width = self._width(logM)
        return np.ones_like(width), 6.0 * width

    def u_r(self, r, logM, z, cosmo):
        del z, cosmo
        width = self._width(logM)[:, None]
        radius = np.asarray(r, dtype=float)[None, :]
        normalization = (2.0 * np.pi * width**2) ** -1.5
        return normalization * np.exp(-0.5 * (radius / width) ** 2)

    def u_k(self, k, logM, z, cosmo):
        del z, cosmo
        width = self._width(logM)[:, None]
        wave = np.asarray(k, dtype=float)[None, :]
        return np.exp(-0.5 * (wave * width) ** 2)


def main():
    # Canonical mass coordinate and HMF: dn/dlog10(M), per comoving volume.
    logM = np.linspace(11.5, 14.5, 18)
    dn_dlogM = 8.0e-4 * np.exp(-0.8 * (logM - 12.0))
    dn_dlogM *= np.exp(-(10.0 ** (logM - 14.2)))

    r = np.geomspace(0.03, 40.0, 96)
    mass_bias = 1.0 + 0.18 * (logM - 12.0)
    xi_matter = (r / 5.0) ** -1.6
    xi_hh = (
        mass_bias[:, None, None]
        * mass_bias[None, :, None]
        * xi_matter[None, None, :]
    )

    model = HaloModel(
        cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3),
        z=0.0,
        logM=logM,
        dn_dlogM=dn_dlogM,
        r=r,
        xi_hh=xi_hh,
        profile=GaussianSatelliteProfile(),
    )
    hod = ZhengHOD(
        logMcut=12.2,
        logM1=13.3,
        alpha=1.0,
        sigma=0.3,
        kappa=1.0,
    )

    # Callable providers receive broadcast-ready (r, logM1, logM2) arrays and
    # return the explicit (N_M, N_M, N_r) conditional halo moments.
    def halo_m10(radius, mass1, mass2):
        return (
            -260.0
            * np.exp(-radius / 18.0)
            * (1.0 + 0.04 * (mass1 + mass2 - 26.0))
        )

    def halo_c20(radius, mass1, mass2):
        return (
            (260.0 + 15.0 * (mass1 + mass2 - 26.0)) ** 2
            + 0.0 * radius
        )

    def halo_c02(radius, mass1, mass2):
        return (
            (220.0 + 10.0 * (mass1 + mass2 - 26.0)) ** 2
            + 0.0 * radius
        )

    # A symmetric, leptokurtic conditional halo PDF. These fourth moments
    # make every fixed-mass LOS projection have excess kurtosis=1, inside the
    # analytic NIG domain. Mass/channel mixing can generate LOS skewness.
    excess_kurtosis = 1.0
    fourth_coefficient = excess_kurtosis + 3.0
    halo_velocity = CallableHaloPairMoments(
        m10=halo_m10,
        c20=halo_c20,
        c02=halo_c02,
        c30=lambda radius, mass1, mass2: 0.0 * halo_c20(
            radius, mass1, mass2
        ),
        c12=lambda radius, mass1, mass2: 0.0 * halo_c20(
            radius, mass1, mass2
        ),
        c40=lambda radius, mass1, mass2: fourth_coefficient
        * halo_c20(radius, mass1, mass2) ** 2,
        c22=lambda radius, mass1, mass2: (fourth_coefficient / 3.0)
        * halo_c20(radius, mass1, mass2)
        * halo_c02(radius, mass1, mass2),
        c04=lambda radius, mass1, mass2: fourth_coefficient
        * halo_c02(radius, mass1, mass2) ** 2,
    )

    def sigma_vir(log_mass):
        """User-supplied one-dimensional virial standard deviation, km/s."""
        return 180.0 * 10.0 ** ((np.asarray(log_mass) - 13.0) / 3.0)

    residual_velocity = GaussianVelocityBias(
        sigma_vir=sigma_vir,
        alpha_c=0.2,
        alpha_s=1.0,
    )
    velocity = model.galaxy_velocity_moments(
        hod,
        halo_velocity,
        residual_velocity,
        profile_geometry="host_center",
        mass_chunk_size=6,
    )

    index = int(np.argmin(np.abs(r - 1.0)))
    print(f"r = {r[index]:.3f} Mpc/h")
    print("two halo:       m10        c20        c02")
    for channel in ("cc", "cs", "ss"):
        value = velocity.channel(channel, halo_term="2h")
        print(
            f"  {channel}: {value.m10[index]:10.3f} "
            f"{value.c20[index]:10.3f} {value.c02[index]:10.3f}"
        )

    print("one halo:       m10        c20        c02")
    for channel in ("cs", "ss"):
        value = velocity.channel(channel, halo_term="1h")
        print(
            f"  {channel}: {value.m10[index]:10.3f} "
            f"{value.c20[index]:10.3f} {value.c02[index]:10.3f}"
        )

    print(
        "all pairs:     "
        f"{velocity.m10[index]:10.3f} "
        f"{velocity.c20[index]:10.3f} {velocity.c02[index]:10.3f}"
    )
    mu_los = np.array([0.0, 0.5, 0.8, 1.0])
    los = velocity.project_los(mu_los)
    print("LOS mu:        ", np.array2string(mu_los, precision=2))
    print("LOS variance:  ", np.array2string(los.c2[:, index], precision=3))

    # NIG is the recommended four-moment closure from the companion liulu
    # validation. For km/s moments and Mpc/h distances, aH/h has units
    # km/s/(Mpc/h); at z=0 with H0=70 and h=0.7 this equals 100.
    streaming = velocity.streaming_model(
        velocity_per_distance=100.0,
        pdf_model="nig",
        y_max=30.0,
        n_y=256,
    )
    redshift_space = streaming.correlation(
        np.array([1.0, 2.0, 5.0]),
        np.array([0.0, 0.5, 1.0]),
    )
    print("redshift-space xi(s, mu):")
    print(np.array2string(redshift_space.xi, precision=4))
    print("NIG fallback evaluations:", redshift_space.fallback_evaluations)


if __name__ == "__main__":
    main()
