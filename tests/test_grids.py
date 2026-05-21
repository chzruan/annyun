import numpy as np
import pytest
from annyun.grids import is_log_spaced, validate_grids


def test_is_log_spaced_true():
    r = np.logspace(-2, 2, 50)
    assert is_log_spaced(r)


def test_is_log_spaced_false():
    r = np.linspace(0.01, 100, 50)
    assert not is_log_spaced(r)


def test_validate_grids_accepts_log_spaced():
    logM = np.linspace(11, 15, 10)
    r = np.logspace(-2, 1.5, 64)
    validate_grids(logM=logM, r=r)  # no raise


def test_validate_grids_rejects_nonmonotone_logM():
    bad = np.array([11.0, 13.0, 12.0])
    r = np.logspace(-2, 1.5, 64)
    with pytest.raises(ValueError, match="logM"):
        validate_grids(logM=bad, r=r)


def test_validate_grids_rejects_nonpositive_r():
    logM = np.linspace(11, 15, 10)
    bad = np.array([0.0, 0.1, 0.2])
    with pytest.raises(ValueError, match="r"):
        validate_grids(logM=logM, r=bad)


def test_validate_grids_warns_on_nonlog_r():
    logM = np.linspace(11, 15, 10)
    r = np.linspace(0.01, 100, 64)
    with pytest.warns(UserWarning, match="log-spaced"):
        validate_grids(logM=logM, r=r)
