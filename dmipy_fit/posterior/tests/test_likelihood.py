"""The Rician log likelihood: exact against SciPy, finite and right at high SNR, and the Gaussian one."""
import numpy as np
from scipy import special, stats

from dmipy_fit.posterior.likelihood import gaussian_loglik, log_i0, rician_loglik


def test_rician_matches_scipy_rice():
    rng = np.random.default_rng(1)
    nu = rng.uniform(0.0, 1.0, size=(50, 12))
    sigma = 0.07
    y = np.hypot(nu + sigma * rng.standard_normal(nu.shape), sigma * rng.standard_normal(nu.shape))
    ours = rician_loglik(y, nu, sigma)
    ref = stats.rice.logpdf(y, b=nu / sigma, scale=sigma).sum(axis=-1)
    # ours drops log r (constant in nu and sigma)
    assert np.allclose(ours + np.log(y).sum(axis=-1), ref, atol=1e-9)


def test_rician_does_not_overflow_at_high_snr():
    """x = r nu / sigma^2 = 1e6: I0(x) overflows a float64 at x ~ 713, log I0 = x - log(2 pi x) / 2 + 1 / (8 x)."""
    sigma, nu, r = 1e-3, 1.0, 1.0 + 1e-3
    x = r * nu / sigma ** 2
    assert not np.isfinite(special.i0(x))
    asym = x - 0.5 * np.log(2 * np.pi * x) + 1 / (8 * x)
    assert np.isclose(log_i0(x), asym, rtol=0, atol=1e-9)
    ll = rician_loglik(np.array([r]), np.array([nu]), sigma)
    assert np.isfinite(ll)
    # at high SNR the Rician is the Gaussian: Rice = Gauss - log(2 pi) / 2 - log(r nu) / 2 + O(sigma^2 / nu^2)
    gauss = gaussian_loglik(np.array([r]), np.array([nu]), sigma)
    assert abs(ll - gauss + 0.5 * np.log(2 * np.pi) + 0.5 * np.log(r * nu)) < 1e-5


def test_rician_at_zero_signal_is_rayleigh():
    sigma = 0.1
    y = np.array([0.05, 0.3])
    ll = rician_loglik(y, np.zeros(2), sigma)
    assert np.isclose(ll + np.log(y).sum(), stats.rayleigh.logpdf(y, scale=sigma).sum(), atol=1e-12)


def test_gaussian_matches_scipy_norm():
    rng = np.random.default_rng(2)
    nu = rng.uniform(0, 1, size=(5, 9))
    y = nu + 0.1 * rng.standard_normal(nu.shape)
    ours = gaussian_loglik(y, nu, 0.1)
    ref = stats.norm.logpdf(y, loc=nu, scale=0.1).sum(axis=-1)
    assert np.allclose(ours - 0.5 * np.log(2 * np.pi) * y.shape[-1], ref, atol=1e-10)
