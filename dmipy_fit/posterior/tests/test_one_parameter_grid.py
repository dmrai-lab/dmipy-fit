"""One free parameter: the histogram of the samples against the posterior integrated on a grid.

The grid posterior is computed here, independently of the package: the signal of a lone ball is ``exp(-b D)``, the
likelihood is SciPy's ``rice`` / ``norm`` log density, the prior is the cut Beta, normalised by a trapezoid rule on
40000 points. The statistic: the samples' probability integral transform ``u = F(x)`` (``F`` the grid posterior's CDF)
is uniform if the samples follow the posterior; ten equal bins, the chi-square of the counts with the counts scaled
to the effective sample size ``ESS`` of the sampler's own estimate (``counts * ESS / N``), 9 degrees of freedom.
A test fails when ``p < 1e-5``; there are four such tests, so the chance of a failure by luck is below 4e-5 (< 1e-4).
Seeds are stated. The noise (low SNR, ``sigma = 0.25``) is chosen so that the Rician and the Gaussian posteriors
differ visibly.
"""
import numpy as np
import pytest
from scipy import stats

from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.posterior import Beta, Uniform
from dmipy_fit.signal_models.gaussian_models import G1Ball

from .conftest import make_scheme, rician

P_FAIL = 1e-5
SIGMA = 0.25
D_TRUE = 1.0e-9
NAME = "G1Ball_1_lambda_iso"


@pytest.fixture(scope="module")
def ball():
    return MultiCompartmentModel([G1Ball()])


@pytest.fixture(scope="module")
def case():
    scheme = make_scheme(n_dir=4, bvals=(0.5e9, 1e9, 2e9), n_b0=2)
    rng = np.random.default_rng(11)
    clean = np.exp(-scheme.bvalues * D_TRUE)
    return scheme, rician(clean, SIGMA, rng)


def grid_cdf(scheme, y, prior_logpdf, loglik, lo=1e-10, hi=3e-9, n=40000):
    D = np.linspace(lo, hi, n)
    nu = np.exp(-np.outer(D, scheme.bvalues))
    lp = prior_logpdf(D) + loglik(y, nu).sum(axis=1)
    p = np.exp(lp - lp.max())
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(D))])
    cdf /= cdf[-1]
    return lambda x: np.interp(x, D, cdf)


def pit_chi2_p(x, cdf, ess, bins=10):
    u = cdf(x)
    counts, _ = np.histogram(u, bins=bins, range=(0, 1))
    scaled = counts * ess / len(x)
    expected = ess / bins
    chi2 = ((scaled - expected) ** 2 / expected).sum()
    return stats.chi2.sf(chi2, bins - 1)


def rice_ll(sigma):
    return lambda y, nu: stats.rice.logpdf(y, b=nu / sigma, scale=sigma)


def norm_ll(sigma):
    return lambda y, nu: stats.norm.logpdf(y, loc=nu, scale=sigma)


@pytest.mark.parametrize("noise, ll", [("rician", rice_ll(SIGMA)), ("gaussian", norm_ll(SIGMA))])
def test_histogram_matches_grid_posterior_uniform_prior(ball, case, noise, ll):
    scheme, y = case
    r = ball.sample(scheme, y, noise=noise, sigma=SIGMA, n_samples=4000, burn_in=1000, thin=4, seed=5, S0=1.0)
    lo, hi = 1e-10, 3e-9
    cdf = grid_cdf(scheme, y, lambda D: np.zeros_like(D), ll, lo, hi)
    x = r.pooled(NAME)
    p = pit_chi2_p(x, cdf, r.ess[NAME])
    assert p > P_FAIL, f"{noise}: chi2 p = {p:.2e}, ESS {r.ess[NAME]:.0f} of {len(x)}"
    assert r.rhat[NAME] < 1.01


def test_histogram_matches_grid_posterior_beta_prior(ball, case):
    scheme, y = case
    r = ball.sample(scheme, y, priors={NAME: Beta(3.0, 2.0)}, sigma=SIGMA, n_samples=4000, burn_in=1000, thin=4,
                    seed=6, S0=1.0)
    lo, hi = 1e-10, 3e-9
    cdf = grid_cdf(scheme, y, lambda D: stats.beta(3, 2).logpdf((D - lo) / (hi - lo)), rice_ll(SIGMA), lo, hi)
    p = pit_chi2_p(r.pooled(NAME), cdf, r.ess[NAME])
    assert p > P_FAIL, f"chi2 p = {p:.2e}"


def test_rician_and_gaussian_posteriors_differ_here(ball, case):
    """The set-up has teeth: the grid posteriors of the two likelihoods are not the same distribution (so a sampler
    that used the wrong one would fail the two tests above). Statistic: the Rician-PIT of Gaussian-grid draws."""
    scheme, y = case
    cdf_r = grid_cdf(scheme, y, lambda D: np.zeros_like(D), rice_ll(SIGMA))
    D = np.linspace(1e-10, 3e-9, 40000)
    cdf_g = grid_cdf(scheme, y, lambda D: np.zeros_like(D), norm_ll(SIGMA))
    gap = np.abs(cdf_r(D) - cdf_g(D)).max()
    assert gap > 0.1, f"max CDF gap {gap:.3f}"
