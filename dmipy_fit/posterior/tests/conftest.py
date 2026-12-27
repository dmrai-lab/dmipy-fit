"""Shared fixtures for the posterior-sampling tests."""
import numpy as np
import pytest

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme


def make_scheme(n_dir=30, bvals=(1e9, 2e9, 3e9), n_b0=3, seed=0):
    """A PGSE scheme of ``n_b0`` b=0 images and ``n_dir`` directions at each of ``bvals`` (s/m^2)."""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(n_dir, 3))
    g /= np.linalg.norm(g, axis=1)[:, None]
    b = np.r_[np.zeros(n_b0), np.repeat(bvals, n_dir)]
    dirs = np.r_[np.tile([[1.0, 0, 0]], (n_b0, 1)), np.tile(g, (len(bvals), 1))]
    return AcquisitionScheme.from_pgse(b, dirs, delta=0.01, Delta=0.03)


def rician(signal, sigma, rng):
    """One Rician noise realisation of ``signal`` (noise standard deviation ``sigma`` per channel)."""
    return np.hypot(signal + sigma * rng.standard_normal(np.shape(signal)),
                    sigma * rng.standard_normal(np.shape(signal)))


@pytest.fixture(scope="module")
def scheme():
    return make_scheme()
