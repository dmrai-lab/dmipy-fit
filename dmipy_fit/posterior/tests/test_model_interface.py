"""``model.sample`` uses the model's own forward and parameter handling; the result names what was used; errors are
refused by name. Seeds are stated; the statistical check (the sampled sigma) fails by luck with probability < 1e-5.
"""
import numpy as np
import pytest
from scipy import stats

from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.posterior import Beta, Dirichlet, LogNormal, Uniform, UniformSphere
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.signal_models.gaussian_models import G1Ball, G2Zeppelin

from .conftest import make_scheme, rician

SIGMA = 0.05


@pytest.fixture(scope="module")
def setup():
    scheme = make_scheme(n_dir=15, bvals=(1e9, 2e9), n_b0=2)
    m = MultiCompartmentModel([G1Ball(), C1Stick()])
    truth = {"G1Ball_1_lambda_iso": 2.2e-9, "C1Stick_1_lambda_par": 1.6e-9, "C1Stick_1_mu": [1.1, 0.3],
             "partial_volume_0": 0.4, "partial_volume_1": 0.6}
    y = rician(m.simulate_signal(scheme, truth), SIGMA, np.random.default_rng(2))
    return m, scheme, y


def test_result_names_priors_likelihood_sampler_seed(setup):
    m, scheme, y = setup
    r = m.sample(scheme, y, sigma=SIGMA, n_samples=50, burn_in=100, thin=2, seed=77, S0=1.0)
    assert set(r.samples) == {"G1Ball_1_lambda_iso", "C1Stick_1_lambda_par", "C1Stick_1_mu", "partial_volume_0",
                              "partial_volume_1"}
    assert r.samples["C1Stick_1_mu"].shape == (2, 50, 2)
    assert r.samples["partial_volume_0"].shape == (2, 50) and r.log_posterior.shape == (2, 50)
    assert r.acceptance_rate.shape == (2,) and r.rhat["C1Stick_1_mu"].shape == (3,)
    assert r.seed == 77 and r.likelihood == "rician, sigma = 0.05"
    assert "UniformSphere" in r.priors["C1Stick_1_mu"] and "Uniform(" in r.priors["G1Ball_1_lambda_iso"]
    assert "adaptive Metropolis" in r.sampler and "burn-in of 100" in r.sampler
    # the samples are in the model's SI units and inside the ranges
    lam = r.samples["G1Ball_1_lambda_iso"]
    assert 1e-10 <= lam.min() and lam.max() <= 3e-9


def test_log_posterior_is_the_models_likelihood_times_prior(setup):
    """Recompute, independently of the sampler, log Rice(data | model.simulate_signal(draw)) + log Beta prior for
    some draws: it equals the reported log-posterior up to ONE constant (the dropped log r and the prior's
    normalisation)."""
    m, scheme, y = setup
    name = "G1Ball_1_lambda_iso"
    r = m.sample(scheme, y, priors={name: Beta(2.0, 3.0)}, sigma=SIGMA, n_samples=40, burn_in=100, thin=3, seed=9,
                 S0=1.0)
    lo, hi = np.asarray(m.parameter_ranges[name]) * m.parameter_scales[name]
    diffs = []
    for c in range(2):
        for i in range(0, 40, 4):
            vec = {n: a[c, i] for n, a in r.samples.items()}
            nu = m.simulate_signal(scheme, vec)
            ll = stats.rice.logpdf(y, b=nu / SIGMA, scale=SIGMA).sum()
            lp = stats.beta(2, 3).logpdf((vec[name] - lo) / (hi - lo))
            diffs.append(r.log_posterior[c, i] - (ll + lp))
    assert np.ptp(diffs) < 1e-8, np.ptp(diffs)


def test_fixed_and_linked_parameters_are_not_sampled_and_are_honoured(setup):
    m, scheme, y = setup
    m2 = MultiCompartmentModel([G1Ball(), G2Zeppelin()])
    ball, zep = m2.model_names
    m2.set_fixed_parameter(zep + "mu", [1.1, 0.3])
    m2.set_equal_parameter(zep + "lambda_par", ball + "lambda_iso")     # lambda_iso := lambda_par (a link)
    free = [n for n in m2.parameter_names if m2.parameter_optimization_flags[n]]
    r = m2.sample(scheme, y, sigma=SIGMA, n_samples=30, burn_in=60, thin=1, seed=1, S0=1.0)
    assert sorted(r.samples) == sorted(free)
    assert zep + "mu" not in r.samples and ball + "lambda_iso" not in r.samples      # fixed, linked
    assert zep + "lambda_par" in r.samples
    # the log-posterior used the linked forward: recompute it with the model's own function (uniform priors: the
    # log-posterior is the log likelihood up to one constant)
    diffs = []
    for i in range(30):
        vec = {n: a[0, i] for n, a in r.samples.items()}
        nu = m2.simulate_signal(scheme, vec)
        diffs.append(r.log_posterior[0, i] - stats.rice.logpdf(y, b=nu / SIGMA, scale=SIGMA).sum())
    assert np.ptp(diffs) < 1e-8


def test_sigma_can_be_sampled_with_a_prior(setup):
    """Many measurements of a noisy lone ball: the posterior of sigma is narrow around the truth."""
    scheme = make_scheme(n_dir=100, bvals=(1e9, 2e9), n_b0=4)
    m = MultiCompartmentModel([G1Ball()])
    y = rician(np.exp(-scheme.bvalues * 1.5e-9), 0.08, np.random.default_rng(5))
    r = m.sample(scheme, y, sigma=LogNormal(median=0.05, sigma_log=1.0), n_samples=1500, burn_in=1000, thin=2,
                 seed=12, S0=1.0)
    s = r.pooled("sigma")
    assert "sigma" in r.samples and r.rhat["sigma"] < 1.02
    assert abs(s.mean() - 0.08) < 4.5 * s.std(), (s.mean(), s.std())
    assert 0.001 <= s.min() and s.max() <= 0.5
    assert "sigma sampled" in r.likelihood and "LogNormal" in r.priors["sigma"]


def test_s0_is_estimated_as_fit_does(setup):
    m, scheme, y = setup
    r = m.sample(scheme, 2.0 * y, sigma=SIGMA, n_samples=20, burn_in=30, thin=1, seed=1)
    assert np.allclose(r.S0, 2.0 * y[scheme.b0_mask].mean())


@pytest.mark.parametrize("kw, match", [
    (dict(priors={"nope": Uniform()}), "not free parameters"),
    (dict(priors={"partial_volume_0": Beta(2, 2)}), "not free parameters"),
    (dict(priors={"C1Stick_1_mu": Beta(2, 2)}), "UniformSphere"),
    (dict(priors={"G1Ball_1_lambda_iso": UniformSphere()}), "scalar prior"),
    (dict(priors={"fractions": Beta(2, 2)}), "Dirichlet"),
    (dict(priors={"partial_volume_0/partial_volume_0": LogNormal(1, 1)}), "two different"),
    (dict(priors={"partial_volume_0/partial_volume_1": Beta(2, 2)}), "ratio lives on"),
    (dict(priors={"partial_volume_0/partial_volume_1": LogNormal(1, 1), "fractions": Dirichlet(1)}), "replaces"),
    (dict(noise="poisson"), "noise must be"),
    (dict(sigma=-1.0), "sigma must be"),
    (dict(chains=1), "chains"),
])
def test_refusals_by_name(setup, kw, match):
    m, scheme, y = setup
    args = dict(sigma=SIGMA, n_samples=20, burn_in=20, thin=1, seed=1, S0=1.0)
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        m.sample(scheme, y, **args)


def test_a_prior_on_a_fixed_parameter_is_refused(setup):
    _, scheme, y = setup
    m = MultiCompartmentModel([G1Ball(), C1Stick()])
    m.set_fixed_parameter("G1Ball_1_lambda_iso", 2e-9)
    with pytest.raises(ValueError, match="G1Ball_1_lambda_iso"):
        m.sample(scheme, y, priors={"G1Ball_1_lambda_iso": Uniform()}, sigma=SIGMA, n_samples=20, burn_in=20, thin=1,
                 seed=1, S0=1.0)
