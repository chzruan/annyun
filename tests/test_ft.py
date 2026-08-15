import warnings
import numpy as np
import pytest
from annyun.ft import xi2pk_along_axis, pk2xi_along_axis, paired_k_from_r


def test_paired_k_from_r_returns_log_spaced_same_size():
    r = np.logspace(-2, 2, 128)
    k = paired_k_from_r(r)
    assert k.shape == r.shape
    np.testing.assert_allclose(np.diff(np.log(k)), np.diff(np.log(k))[0], rtol=1e-10)


def test_xi2pk_roundtrip_on_known_gaussian():
    r = np.logspace(-2, 2, 256)
    xi = np.exp(-(r ** 2) / 2.0)
    k, Pk = xi2pk_along_axis(r, xi, axis=-1)
    r2, xi2 = pk2xi_along_axis(k, Pk, axis=-1)
    np.testing.assert_allclose(r2, r, rtol=1e-10)
    mid = slice(64, -64)
    np.testing.assert_allclose(xi2[mid], xi[mid], rtol=2e-3, atol=1e-6)


def test_xi2pk_works_on_3d_cube():
    r = np.logspace(-2, 2, 128)
    N_M = 3
    base = np.exp(-(r ** 2) / 2.0)
    factor = 1.0 + 0.1 * np.arange(N_M)[:, None] + 0.05 * np.arange(N_M)[None, :]
    xi_cube = factor[:, :, None] * base[None, None, :]
    k, Pk_cube = xi2pk_along_axis(r, xi_cube, axis=-1)
    assert Pk_cube.shape == (N_M, N_M, r.size)
    Pk00 = Pk_cube[0, 0]
    for i in range(N_M):
        for j in range(N_M):
            np.testing.assert_allclose(Pk_cube[i, j], factor[i, j] * Pk00, rtol=1e-10)


def test_clamping_outside_the_source_range_warns():
    """bounds_error=False produces a flat tail, which should not be silent."""
    from annyun.ft import interp_along_last_logx

    x_old = np.geomspace(1.0, 10.0, 16)
    values = np.linspace(1.0, 2.0, 16)[None, :]

    inside = np.geomspace(1.5, 9.0, 8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        interp_along_last_logx(x_old, values, inside, bounds_error=False)

    outside = np.geomspace(0.1, 100.0, 8)
    with pytest.warns(UserWarning, match="clamped to its edge values"):
        clamped = interp_along_last_logx(
            x_old, values, outside, bounds_error=False, name="test field"
        )
    assert clamped[0, 0] == values[0, 0]
    assert clamped[0, -1] == values[0, -1]

    with pytest.raises(ValueError, match="falls outside"):
        interp_along_last_logx(x_old, values, outside)
