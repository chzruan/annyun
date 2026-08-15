import numpy as np
import pytest
from scipy.special import erf
from annyun.hod import HOD, ZhengHOD


def test_hod_is_abc():
    with pytest.raises(TypeError):
        HOD()


@pytest.fixture
def zheng():
    return ZhengHOD(logMcut=12.0, logM1=13.5, alpha=1.0, sigma=0.3, kappa=1.0)


def test_zheng_N_c_at_cutoff(zheng):
    nc = zheng.N_c(np.array([12.0]))
    assert nc[0] == pytest.approx(0.5, rel=1e-10)


def test_zheng_N_c_monotone(zheng):
    logM = np.linspace(10, 15, 200)
    nc = zheng.N_c(logM)
    assert np.all(np.diff(nc) >= 0)


def test_zheng_N_c_limits(zheng):
    logM = np.array([5.0, 25.0])
    nc = zheng.N_c(logM)
    assert nc[0] == pytest.approx(0.0, abs=1e-10)
    assert nc[1] == pytest.approx(1.0, abs=1e-10)


def test_zheng_N_s_nonnegative(zheng):
    logM = np.linspace(10, 15, 200)
    ns = zheng.N_s(logM)
    assert np.all(ns >= 0)


def test_zheng_N_s_zero_below_kappa_Mcut(zheng):
    logM = np.array([10.0, 11.0, 11.9])
    ns = zheng.N_s(logM)
    np.testing.assert_array_equal(ns, np.zeros(3))


def test_zheng_N_s_alpha_zero_still_respects_cutoff():
    hod = ZhengHOD(logMcut=12.0, logM1=13.5, alpha=0.0, sigma=0.3, kappa=1.0)
    logM = np.array([11.9, 12.1])
    ns = hod.N_s(logM)
    assert ns[0] == 0.0
    assert ns[1] > 0.0


def test_zheng_N_s_power_law(zheng):
    logM = np.array([14.5])
    M = 10.0 ** logM
    M_cut = 10.0 ** 12.0
    M_1 = 10.0 ** 13.5
    expected = (M - M_cut) / M_1
    ns = zheng.N_s(logM)
    assert ns[0] == pytest.approx(expected[0], rel=1e-6)


def test_zheng_factorial_moments(zheng):
    logM = np.array([13.0, 14.0])
    ns = zheng.N_s(logM)
    np.testing.assert_allclose(zheng.NcNs(logM), ns)
    np.testing.assert_allclose(zheng.NsNs_minus_1(logM), ns ** 2)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"sigma": 0.0}, "sigma"),
        ({"alpha": -0.1}, "alpha"),
        ({"kappa": -1.0}, "kappa"),
        ({"logMcut": np.nan}, "finite"),
    ],
)
def test_zheng_rejects_invalid_parameters(kwargs, match):
    params = dict(logMcut=12.0, logM1=13.5, alpha=1.0, sigma=0.3, kappa=1.0)
    params.update(kwargs)
    with pytest.raises(ValueError, match=match):
        ZhengHOD(**params)


# --------------------------------------------------------------------- #
# realizability of the default moment convention
# --------------------------------------------------------------------- #

def test_check_realizable_accepts_a_feasible_hod(zheng):
    zheng.check_realizable(np.linspace(11.0, 15.0, 64))


def test_check_realizable_rejects_satellites_without_centrals():
    class SatellitesWithoutCentrals(HOD):
        def N_c(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 0.01)

        def N_s(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 2.0)

    with pytest.raises(ValueError, match="cannot realize"):
        SatellitesWithoutCentrals().check_realizable(np.array([13.0, 13.5]))


def test_check_realizable_names_the_offending_mass():
    class Marginal(HOD):
        def N_c(self, logM):
            return np.where(np.asarray(logM, dtype=float) < 13.5, 1.0, 0.0)

        def N_s(self, logM):
            return np.full_like(np.asarray(logM, dtype=float), 0.5)

    with pytest.raises(ValueError, match=r"log10M=13\.5"):
        Marginal().check_realizable(np.array([13.0, 13.5, 14.0]))


def test_check_realizable_accepts_precomputed_occupations(zheng):
    logM = np.linspace(11.0, 15.0, 32)
    zheng.check_realizable(logM, N_c=zheng.N_c(logM), N_s=zheng.N_s(logM))


def test_uses_default_pair_moments_detects_overrides(zheng):
    assert zheng.uses_default_pair_moments()

    class CustomMoments(ZhengHOD):
        def NcNs(self, logM):
            return np.zeros_like(np.asarray(logM, dtype=float))

    custom = CustomMoments(logMcut=12.0, logM1=13.5, alpha=1.0, sigma=0.3)
    assert not custom.uses_default_pair_moments()
