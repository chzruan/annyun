"""Mock-vs-theory consistency pipeline.

Depends on halocat (catalogue + property loaders) and pycorr (2PCF
measurement). Import lazily so `import annyun.populate` does not pull
these in.
"""

import numpy as np

from .halo_model import HaloModel


DEFAULT_CONSISTENCY_R_EDGES = np.geomspace(1.0, 100.0, 25)
DEFAULT_CONSISTENCY_MASS_BINS = np.column_stack([
    np.arange(12.5, 14.0, 0.1),
    np.arange(12.6, 14.1, 0.1),
])


def _fiducial_cosmo(gravity="LCDM", imodel=0):
    """Return an astropy FlatLambdaCDM built from halocat's fiducial θ."""
    from astropy.cosmology import FlatLambdaCDM
    from halocat.cosmology import get_cosmology

    th = get_cosmology(gravity, imodel)
    return FlatLambdaCDM(H0=100.0 * th["h"], Om0=th["Omega_m"])


def _load_xi_hh_grid(gravity, redshift, imodel, iboxes):
    from halocat import XiHHLoader

    xi_loader = XiHHLoader()
    return xi_loader.get_grid(
        gravities=[gravity], redshifts=[redshift],
        imodels=[imodel], iboxes=iboxes,
    )


def _xi_cube_from_grid(xi_grid):
    """Return (r_centers, mass_bins, xi_hh_cube) from a halocat XiHH grid."""
    r_edges = np.asarray(xi_grid["r_edges"])
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    mass_bins = np.asarray(xi_grid["mass_bins"])
    pair_indices = np.asarray(xi_grid["pair_indices"])
    xi_per_pair = np.asarray(xi_grid["xi"])

    # NaN means an empty/noisy measured pair; use zero before averaging boxes.
    xi_per_pair = np.where(np.isnan(xi_per_pair), 0.0, xi_per_pair)
    xi_mean = xi_per_pair[0, 0, 0].mean(axis=0)

    N_M = mass_bins.shape[0]
    N_r = r_centers.size
    cube = np.zeros((N_M, N_M, N_r), dtype=float)
    for p, (i, j) in enumerate(pair_indices):
        i, j = int(i), int(j)
        cube[i, j] = xi_mean[p]
        cube[j, i] = xi_mean[p]
    cube = 0.5 * (cube + cube.transpose(1, 0, 2))
    return r_centers, mass_bins, cube


def _xi_cube_from_custom_measurements(gravity, redshift, imodel, iboxes,
                                      mass_bins, r_edges):
    from halocat import config as hc_config
    from halocat.io import read_halo_hdf5
    from halocat.tpcf import measure_xi_hh

    mass_bins = np.asarray(mass_bins, dtype=float)
    r_edges = np.asarray(r_edges, dtype=float)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    N_M = mass_bins.shape[0]
    N_r = r_centers.size
    xi_boxes = []

    for ibox in iboxes:
        path = _halo_catalog_path(hc_config, gravity, redshift, imodel, ibox)
        data = read_halo_hdf5(path)
        measured = measure_xi_hh(
            data, float(hc_config.BOX_SIZE),
            [tuple(row) for row in mass_bins],
            r_edges,
            mass_key=hc_config.MASS_COLUMN,
        )
        cube = np.zeros((N_M, N_M, N_r), dtype=float)
        for i in range(N_M):
            for j in range(i, N_M):
                xi = np.asarray(measured[f"M{i}_M{j}"]["xi"], dtype=float)
                cube[i, j] = xi
                cube[j, i] = xi
        xi_boxes.append(cube)

    xi_mean = np.nanmean(np.stack(xi_boxes, axis=0), axis=0)
    xi_mean = np.where(np.isnan(xi_mean), 0.0, xi_mean)
    xi_mean = 0.5 * (xi_mean + xi_mean.transpose(1, 0, 2))
    return r_centers, mass_bins, xi_mean


def _halo_catalog_path(hc_config, gravity, redshift, imodel, ibox):
    return f"{hc_config.get_output_dir(gravity, redshift, imodel, ibox)}/halo.hdf5"


def _halos_from_box(hc_config, read_halo_hdf5, gravity, redshift, imodel, ibox,
                    *, logM_min, logM_max=None):
    path = _halo_catalog_path(hc_config, gravity, redshift, imodel, ibox)
    data = read_halo_hdf5(path)
    mass = np.asarray(data[hc_config.MASS_COLUMN])
    logM = np.log10(mass)
    sel = logM >= logM_min
    if logM_max is not None:
        sel &= logM < logM_max
    return {
        "x": np.asarray(data["x"])[sel],
        "y": np.asarray(data["y"])[sel],
        "z": np.asarray(data["z"])[sel],
        "Mtot": mass[sel],
    }


def _mock_xi_for_halos(halos_per_box, iboxes, hod, profile, cosmo, redshift,
                       box_size, r_edges, r_out, seed):
    from .populate import populate_hod

    mock_xi = np.zeros((len(iboxes), r_out.size))
    expected_r = 0.5 * (np.asarray(r_edges)[:-1] + np.asarray(r_edges)[1:])
    if expected_r.shape != r_out.shape or not np.allclose(expected_r, r_out):
        raise ValueError("mock and theory r grids differ; interpolation is disabled")
    for b, ibox in enumerate(iboxes):
        rng = np.random.default_rng(seed + ibox)
        gals = populate_hod(
            halos_per_box[b], hod, profile, cosmo, z=redshift,
            box_size=box_size, rng=rng,
        )
        if gals["x"].size < 2:
            raise RuntimeError(f"ibox={ibox}: too few galaxies ({gals['x'].size})")
        sep_pycorr, xi_pycorr = _measure_xi_gg_pycorr(
            gals, box_size, r_edges,
        )
        if sep_pycorr.shape != r_out.shape or not np.allclose(sep_pycorr, r_out):
            raise ValueError("pycorr and theory r grids differ; interpolation is disabled")
        mock_xi[b] = xi_pycorr
    return mock_xi


def _mean_sem_and_pass(mock_xi, theory_xi):
    mock_mean = mock_xi.mean(axis=0)
    if mock_xi.shape[0] > 1:
        mock_sem = mock_xi.std(axis=0, ddof=1) / np.sqrt(mock_xi.shape[0])
    else:
        mock_sem = np.full_like(mock_mean, np.inf)
    pass_mask = np.abs(mock_mean - theory_xi) < 2.0 * mock_sem
    return mock_mean, mock_sem, pass_mask


def annyun_ingredients_from_halocat(
    gravity="LCDM",
    redshift=0.25,
    imodel=0,
    iboxes=range(1, 11),
    r_edges=None,
    mass_bins=None,
):
    """Average HMF and ξ_hh over halocat realisations; assemble HaloModel inputs.

    Returns
    -------
    dict with:
      'logM'     : (N_M,)             — bin centres from halocat's XiHH static grid
      'dn_dlogM' : (N_M,)             — ibox-mean HMF interpolated onto logM
      'r'        : (N_r,)             — halocat's ξ_hh r grid (bin centres)
      'xi_hh'    : (N_M, N_M, N_r)    — ibox-mean ξ_hh, symmetrized

    Notes
    -----
    Uses halocat's static XiHH mass-bin grid as the output `logM` grid.
    The HMF (which lives on its own bin grid) is interpolated onto the
    XiHH mid-points via log–log linear interp. Empty/NaN ξ_hh entries
    are treated as zero before averaging.
    """
    from halocat import HMFLoader

    iboxes = list(iboxes)

    if r_edges is None:
        xi_grid = _load_xi_hh_grid(gravity, redshift, imodel, iboxes)
        r_centers, mass_bins, cube = _xi_cube_from_grid(xi_grid)
    else:
        if mass_bins is None:
            mass_bins = DEFAULT_CONSISTENCY_MASS_BINS
        r_centers, mass_bins, cube = _xi_cube_from_custom_measurements(
            gravity, redshift, imodel, iboxes, mass_bins, r_edges,
        )
    logM = 0.5 * (mass_bins[:, 0] + mass_bins[:, 1])

    # --- HMF: shape (1,1,1,B,K_hmf) ---
    hmf_loader = HMFLoader()
    hmf_grid = hmf_loader.get_grid(
        gravities=[gravity], redshifts=[redshift],
        imodels=[imodel], iboxes=iboxes,
    )
    hmf_logM = np.asarray(hmf_grid["log10M_bin_centre"])  # (K_hmf,)
    dndlog10M = np.asarray(hmf_grid["dndlog10M"])         # (1,1,1,B,K_hmf)
    dn_mean = np.nanmean(dndlog10M[0, 0, 0], axis=0)      # (K_hmf,)

    # Log–log interp onto our logM grid (linear in logM, log in dn).
    log_dn = np.log(np.maximum(dn_mean, 1e-30))
    log_dn_out = np.interp(logM, hmf_logM, log_dn)
    dn_dlogM = np.exp(log_dn_out)

    return {
        "logM": logM,
        "dn_dlogM": dn_dlogM,
        "r": r_centers,
        "xi_hh": cube,
    }


def _measure_xi_gg_pycorr(positions, box_size, r_edges):
    """Run pycorr to measure ξ(s) in a periodic box."""
    from pycorr import TwoPointCorrelationFunction

    r_edges = np.asarray(r_edges, dtype=float)
    x = positions["x"]
    y = positions["y"]
    z = positions["z"]
    tpcf = TwoPointCorrelationFunction(
        "s", (r_edges,),
        data_positions1=[x, y, z],
        boxsize=box_size,
        position_type="xyz",
    )
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    return r_centers, tpcf.corr


def run_consistency(
    gravity="LCDM",
    redshift=0.25,
    imodel=0,
    iboxes=range(1, 11),
    hod=None,
    profile=None,
    r_edges_pycorr=None,
    mass_bins=None,
    seed=0,
):
    """Compare mock ξ_gg from populate_hod against annyun's theory ξ_gg.

    Parameters
    ----------
    hod, profile : required annyun instances.
    r_edges_pycorr : optional (N_r+1,) array of pycorr bin edges.
        Default: log-spaced 0.1..63 Mpc/h with 33 edges.

    Returns
    -------
    dict with:
      'r'             : (N_r,)       — annyun's r grid; mock interpolated onto it
      'theory_xi_gg'  : (N_r,)
      'mock_xi_gg'    : (N_box, N_r)
      'mock_mean'     : (N_r,)
      'mock_sem'      : (N_r,)
      'pass_mask'     : (N_r,) bool — |mean − theory| < 2·sem
    """
    from halocat import config as hc_config
    from halocat.io import read_halo_hdf5

    iboxes = list(iboxes)

    if hod is None or profile is None:
        raise ValueError("hod and profile are required")

    if r_edges_pycorr is None:
        r_edges_pycorr = DEFAULT_CONSISTENCY_R_EDGES
    if mass_bins is None:
        mass_bins = DEFAULT_CONSISTENCY_MASS_BINS

    cosmo = _fiducial_cosmo(gravity=gravity, imodel=imodel)

    # --- Theory ---
    ingr = annyun_ingredients_from_halocat(
        gravity=gravity, redshift=redshift, imodel=imodel, iboxes=iboxes,
        r_edges=r_edges_pycorr, mass_bins=mass_bins,
    )
    hm = HaloModel(
        cosmo=cosmo, z=redshift, profile=profile,
        logM=ingr["logM"], dn_dlogM=ingr["dn_dlogM"],
        r=ingr["r"], xi_hh=ingr["xi_hh"],
    )
    theory_res = hm.galaxy_clustering(hod)
    theory_xi = theory_res.xi_gg
    r_out = hm.r

    # --- Mock loop ---
    box_size = float(hc_config.BOX_SIZE)
    logM_floor = float(ingr["logM"].min() - 0.5 * np.diff(ingr["logM"])[0])
    logM_ceiling = float(ingr["logM"].max() + 0.5 * np.diff(ingr["logM"])[-1])

    halos_per_box = [
        _halos_from_box(
            hc_config, read_halo_hdf5, gravity, redshift, imodel, ibox,
            logM_min=logM_floor, logM_max=logM_ceiling,
        )
        for ibox in iboxes
    ]
    mock_xi = _mock_xi_for_halos(
        halos_per_box, iboxes, hod, profile, cosmo, redshift,
        box_size, r_edges_pycorr, r_out, seed,
    )
    mock_mean, mock_sem, pass_mask = _mean_sem_and_pass(mock_xi, theory_xi)

    return {
        "r": r_out,
        "r_edges": np.asarray(r_edges_pycorr, dtype=float),
        "mass_bins": np.asarray(mass_bins, dtype=float),
        "theory_xi_gg": theory_xi,
        "mock_xi_gg": mock_xi,
        "mock_mean": mock_mean,
        "mock_sem": mock_sem,
        "pass_mask": pass_mask,
    }


def run_consistency_jensen(
    gravity="LCDM",
    redshift=0.25,
    imodel=0,
    iboxes=range(1, 11),
    hod=None,
    profile=None,
    r_edges_pycorr=None,
    mass_bins=None,
    seed=0,
):
    """Jensen-aware variant of `run_consistency`.

    Replaces the bin-centre HOD evaluation in theory with the per-bin
    SUM over actual halos in each xi_hh mass bin. The theory's per-bin
    occupation density is computed as

        nc_per_bin_i  = (1/V) Σ_{halos h in bin i} N_c(log10 M_h)

    averaged over `iboxes`. This sidesteps the Jensen's-inequality bias
    from evaluating N_c (and N_s, NcNs, NsNs(N_s−1)) at the bin centre
    when the HOD varies fast inside a bin (e.g. near logMcut).

    Theory totals are then constructed by direct bin-sum (no trapezoid):

        n_c  = Σ_i nc_per_bin_i
        xi_2h_cc(r) = (1/n_c²) Σ_{i,j} nc_per_bin_i · nc_per_bin_j · xi_hh[i,j,r]
        xi_1h_cs(r) = (1/(n_c n_s)) Σ_i ncns_per_bin_i · u_s(r|bin_i)
        ...

    Both mock and theory are restricted to halos with logM in the
    xi_hh mass-bin range (so the same population is being compared).
    """
    from halocat import config as hc_config
    from halocat.io import read_halo_hdf5

    from .ft import paired_k_from_r, xi2pk_along_axis, pk2xi_along_axis
    from .profiles import Profile

    iboxes = list(iboxes)
    if hod is None or profile is None:
        raise ValueError("hod and profile are required")
    if not isinstance(profile, Profile):
        raise TypeError("profile must be an annyun.Profile instance")
    if r_edges_pycorr is None:
        r_edges_pycorr = DEFAULT_CONSISTENCY_R_EDGES
    if mass_bins is None:
        mass_bins = DEFAULT_CONSISTENCY_MASS_BINS

    cosmo = _fiducial_cosmo(gravity=gravity, imodel=imodel)

    r_centers, mass_bins, cube = _xi_cube_from_custom_measurements(
        gravity, redshift, imodel, iboxes, mass_bins, r_edges_pycorr,
    )
    N_M = mass_bins.shape[0]
    logM_lo = mass_bins[:, 0]
    logM_hi = mass_bins[:, 1]
    logM_centres = 0.5 * (logM_lo + logM_hi)
    box_size = float(hc_config.BOX_SIZE)
    V_box = box_size ** 3

    # --- Per-bin halo + HOD sums, ibox by ibox ---
    bin_edges_for_digitize = np.concatenate([[logM_lo[0]], logM_hi])  # (N_M+1,)
    n_box = len(iboxes)

    n_h_pb = np.zeros((n_box, N_M))
    nc_pb = np.zeros((n_box, N_M))
    ns_pb = np.zeros((n_box, N_M))
    ncns_pb = np.zeros((n_box, N_M))
    nsns_m1_pb = np.zeros((n_box, N_M))
    halos_per_box = []

    for b, ibox in enumerate(iboxes):
        halos = _halos_from_box(
            hc_config, read_halo_hdf5, gravity, redshift, imodel, ibox,
            logM_min=logM_lo[0], logM_max=logM_hi[-1],
        )
        logM_in = np.log10(halos["Mtot"])
        halos_per_box.append(halos)

        idx = np.digitize(logM_in, bin_edges_for_digitize) - 1
        # idx ∈ [0, N_M-1] thanks to the filter

        Nc_h = hod.N_c(logM_in)
        Ns_h = hod.N_s(logM_in)
        NcNs_h = hod.NcNs(logM_in)
        NsNs_m1_h = hod.NsNs_minus_1(logM_in)

        n_h_pb[b]      = np.bincount(idx, minlength=N_M) / V_box
        nc_pb[b]       = np.bincount(idx, weights=Nc_h, minlength=N_M) / V_box
        ns_pb[b]       = np.bincount(idx, weights=Ns_h, minlength=N_M) / V_box
        ncns_pb[b]     = np.bincount(idx, weights=NcNs_h, minlength=N_M) / V_box
        nsns_m1_pb[b]  = np.bincount(idx, weights=NsNs_m1_h, minlength=N_M) / V_box

    # ibox-mean per-bin galaxy densities
    nc_per_bin = nc_pb.mean(axis=0)
    ns_per_bin = ns_pb.mean(axis=0)
    ncns_per_bin = ncns_pb.mean(axis=0)
    nsns_m1_per_bin = nsns_m1_pb.mean(axis=0)

    n_c = float(nc_per_bin.sum())
    n_s = float(ns_per_bin.sum())
    n_g = n_c + n_s
    f_c = n_c / n_g if n_g > 0 else 0.0
    f_s = n_s / n_g if n_g > 0 else 0.0
    inv_nc = 1.0 / n_c if n_c > 0 else 0.0
    inv_ns = 1.0 / n_s if n_s > 0 else 0.0

    # --- Theory components via direct bin-sum ---
    k = paired_k_from_r(r_centers)
    u_s_r = profile.u_r(r_centers, logM_centres, redshift, cosmo)  # (N_M, N_r)
    u_s_k = profile.u_k(k, logM_centres, redshift, cosmo)          # (N_M, N_k)

    # FT xi_hh → P_hh along r-axis
    k_paired, P_hh_k = xi2pk_along_axis(r_centers, cube, axis=-1)
    # λ_ss(r|M) = IFT(u_s_k²)
    _, lambda_ss_r = pk2xi_along_axis(k_paired, u_s_k ** 2, axis=-1)

    # 1h_cs in r-space
    xi_1cs = inv_nc * inv_ns * (ncns_per_bin[:, None] * u_s_r).sum(axis=0)
    # 1h_ss in r-space
    xi_1ss = inv_ns * inv_ns * (nsns_m1_per_bin[:, None] * lambda_ss_r).sum(axis=0)
    # 2h_cc in r-space
    xi_2cc = inv_nc * inv_nc * np.einsum("i,j,ijr->r", nc_per_bin, nc_per_bin, cube)
    # 2h_cs in k-space: w1 = nc_per_bin, w2 = ns_per_bin * u_s_k
    w2 = ns_per_bin[:, None] * u_s_k
    P_2cs = inv_nc * inv_ns * np.einsum("i,jk,ijk->k", nc_per_bin, w2, P_hh_k)
    # 2h_ss in k-space
    P_2ss = inv_ns * inv_ns * np.einsum("ik,jk,ijk->k", w2, w2, P_hh_k)

    # FT each component to fill the other domain
    _, P_1cs = xi2pk_along_axis(r_centers, xi_1cs)
    _, P_1ss = xi2pk_along_axis(r_centers, xi_1ss)
    _, P_2cc = xi2pk_along_axis(r_centers, xi_2cc)
    _, xi_2cs = pk2xi_along_axis(k_paired, P_2cs)
    _, xi_2ss = pk2xi_along_axis(k_paired, P_2ss)

    xi_gg = (
        f_c ** 2 * xi_2cc
        + 2.0 * f_c * f_s * (xi_1cs + xi_2cs)
        + f_s ** 2 * (xi_1ss + xi_2ss)
    )

    # --- Mock: populate each ibox (with the same mass-cut) ---
    mock_xi = _mock_xi_for_halos(
        halos_per_box, iboxes, hod, profile, cosmo, redshift,
        box_size, r_edges_pycorr, r_centers, seed,
    )
    mock_mean, mock_sem, pass_mask = _mean_sem_and_pass(mock_xi, xi_gg)

    return {
        "r": r_centers,
        "r_edges": np.asarray(r_edges_pycorr, dtype=float),
        "mass_bins": np.asarray(mass_bins, dtype=float),
        "theory_xi_gg": xi_gg,
        "mock_xi_gg": mock_xi,
        "mock_mean": mock_mean,
        "mock_sem": mock_sem,
        "pass_mask": pass_mask,
        "n_c": n_c, "n_s": n_s, "n_g": n_g, "f_c": f_c, "f_s": f_s,
        "n_h_per_bin": n_h_pb.mean(axis=0),
        "nc_per_bin": nc_per_bin,
        "ns_per_bin": ns_per_bin,
        "xi_1h_cs": xi_1cs, "xi_1h_ss": xi_1ss,
        "xi_2h_cc": xi_2cc, "xi_2h_cs": xi_2cs, "xi_2h_ss": xi_2ss,
    }
