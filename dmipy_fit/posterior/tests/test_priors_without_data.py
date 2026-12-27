"""With no data the samples follow the priors: every kind of prior, the simplex, the ratio of fractions, the sphere.

Statistics: each draw is a Markov chain, so a Kolmogorov-Smirnov distance D of the pooled draws from the exact CDF
is judged with the sampler's own effective sample size: ``p = kstwobign.sf(D * sqrt(ESS))``. A test fails when
``p < 1e-6``; with the 16 checks below the chance of a failure by luck, for any seed, is below 1.6e-5 (< 1e-4).
The seeds are stated in each test.
"""
import numpy as np
import pytest
from scipy import stats

from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.posterior import Beta, Dirichlet, Gamma, LogNormal, Normal, Uniform
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.signal_models.gaussian_models import G1Ball, G2Zeppelin

P_FAIL = 1e-6


def ks_p(draws, cdf, ess):
    """p-value of the KS distance of ``draws`` from ``cdf``, with ``ess`` independent draws' worth of information."""
    D = stats.kstest(draws, cdf).statistic
    return stats.kstwobign.sf(D * np.sqrt(ess))


def trunc_cdf(dist, lo, hi):
    a, b = dist.cdf(lo), dist.cdf(hi)
    return lambda x: np.clip((dist.cdf(x) - a) / (b - a), 0.0, 1.0)


@pytest.fixture(scope="module")
def three_compartments():
    return MultiCompartmentModel([G1Ball(), G2Zeppelin(), C1Stick()])


@pytest.fixture(scope="module")
def no_data(three_compartments, scheme):
    """Prior-only samples of a model with a prior of each scalar kind, two orientations and three fractions."""
    m = three_compartments
    ball, zep, stick = m.model_names
    priors = {
        ball + "lambda_iso": Beta(2.0, 5.0),
        zep + "lambda_par": LogNormal(median=1.5e-9, sigma_log=0.4),
        zep + "lambda_perp": Gamma(shape=3.0, scale=0.4e-9),
        stick + "lambda_par": Normal(mean=1.2e-9, std=0.5e-9),
    }
    r = m.sample(scheme, None, priors=priors, sigma=None, n_samples=6000, burn_in=1500, thin=5, seed=20240601)
    return m, r, priors


def test_scalar_priors_each_kind(no_data):
    m, r, priors = no_data
    for name, prior in priors.items():
        lo, hi = np.asarray(m.parameter_ranges[name], float) * m.parameter_scales[name]
        if isinstance(prior, Beta):
            cdf = lambda x, lo=lo, hi=hi: stats.beta(2.0, 5.0).cdf((x - lo) / (hi - lo))
        elif isinstance(prior, LogNormal):
            cdf = trunc_cdf(stats.lognorm(s=0.4, scale=1.5e-9), lo, hi)
        elif isinstance(prior, Gamma):
            cdf = trunc_cdf(stats.gamma(3.0, scale=0.4e-9), lo, hi)
        else:
            cdf = trunc_cdf(stats.norm(1.2e-9, 0.5e-9), lo, hi)
        p = ks_p(r.pooled(name), cdf, r.ess[name])
        assert p > P_FAIL, f"{name}: {prior} KS p = {p:.2e}"


def test_orientations_are_uniform_on_the_sphere(no_data):
    """cos(theta) uniform on [-1, 1] and phi uniform on [-pi, pi] (uniform angles would give cos(theta) the arcsine
    law, piling up at the poles)."""
    m, r, _ = no_data
    for name in r.orientation_names:
        mu = r.pooled(name)
        ess = r.ess[name].min()
        p_cos = ks_p(np.cos(mu[:, 0]), stats.uniform(-1, 2).cdf, ess)
        p_phi = ks_p(mu[:, 1], stats.uniform(-np.pi, 2 * np.pi).cdf, ess)
        assert p_cos > P_FAIL, f"{name}: cos(theta) KS p = {p_cos:.2e}"
        assert p_phi > P_FAIL, f"{name}: phi KS p = {p_phi:.2e}"


def test_default_measure_on_fractions_is_uniform_on_the_simplex(no_data):
    """Dirichlet(1, 1, 1): each fraction ~ Beta(1, 2) and the three sum to 1."""
    m, r, _ = no_data
    total = sum(r.samples[n] for n in m.partial_volume_names)
    assert np.allclose(total, 1.0, atol=1e-12)
    for n in m.partial_volume_names:
        p = ks_p(r.pooled(n), stats.beta(1, 2).cdf, r.ess[n])
        assert p > P_FAIL, f"{n}: KS p = {p:.2e}"
    assert "Dirichlet" in r.priors["fractions"] and "simplex" in r.priors["fractions"]


def test_dirichlet_with_other_alpha(three_compartments, scheme):
    """Dirichlet(2, 1, 3): the first fraction ~ Beta(2, 4)."""
    m = three_compartments
    r = m.sample(scheme, None, priors={"fractions": Dirichlet([2.0, 1.0, 3.0])}, sigma=None, n_samples=5000,
                 burn_in=1500, thin=5, seed=7)
    n = m.partial_volume_names[0]
    assert ks_p(r.pooled(n), stats.beta(2, 4).cdf, r.ess[n]) > P_FAIL


@pytest.mark.parametrize("models", [2, 3])
def test_prior_on_a_ratio_of_fractions_with_its_jacobian(models, scheme):
    """r = f_0 / f_1 ~ LogNormal(1, 0.5) is what the samples show (the density of the fractions is p(r) (1+r)^2
    with respect to Lebesgue measure on the simplex). Three compartments: the third fraction keeps its marginal
    under the uniform simplex measure given the pair's total, Beta(1, 2)."""
    m = MultiCompartmentModel([G1Ball(), C1Stick(), G2Zeppelin()][:models])
    key = "partial_volume_0/partial_volume_1"
    r = m.sample(scheme, None, priors={key: LogNormal(median=1.0, sigma_log=0.5)}, sigma=None, n_samples=8000,
                 burn_in=1500, thin=5, seed=100 + models)
    f0, f1 = r.pooled("partial_volume_0"), r.pooled("partial_volume_1")
    ratio = f0 / f1
    ess = min(r.ess["partial_volume_0"], r.ess["partial_volume_1"])
    assert ks_p(ratio, stats.lognorm(s=0.5, scale=1.0).cdf, ess) > P_FAIL
    if models == 3:
        assert ks_p(r.pooled("partial_volume_2"), stats.beta(1, 2).cdf, r.ess["partial_volume_2"]) > P_FAIL
    assert key in r.priors["fractions"]


def test_uniform_prior_can_be_narrowed(scheme):
    m = MultiCompartmentModel([G1Ball(), C1Stick()])
    name = m.model_names[0] + "lambda_iso"
    r = m.sample(scheme, None, priors={name: Uniform(1e-9, 2e-9)}, sigma=None, n_samples=4000, burn_in=1000, thin=5,
                 seed=3)
    x = r.pooled(name)
    assert x.min() >= 1e-9 and x.max() <= 2e-9
    assert ks_p(x, stats.uniform(1e-9, 1e-9).cdf, r.ess[name]) > P_FAIL
