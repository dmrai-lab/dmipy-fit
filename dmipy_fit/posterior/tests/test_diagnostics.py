"""Split R-hat and effective sample size on chains with known answers.

AR(1) chains ``x_t = rho x_{t-1} + sqrt(1 - rho^2) e_t`` have the integrated autocorrelation time
``(1 + rho) / (1 - rho)``, so ``ESS = m n (1 - rho) / (1 + rho)``. Four chains of 20000, seed 17; with that many draws
the estimate's relative standard error is about 3 %, and the tolerance is 15 % (five standard errors, a chance of
failure by luck below 1e-6 per check).
"""
import numpy as np
import pytest

from dmipy_fit.posterior import effective_sample_size, split_rhat


def ar1(rho, chains=4, n=20000, seed=17, shift=None):
    rng = np.random.default_rng(seed)
    x = np.empty((chains, n))
    x[:, 0] = rng.standard_normal(chains)
    e = rng.standard_normal((chains, n)) * np.sqrt(1 - rho ** 2)
    for t in range(1, n):
        x[:, t] = rho * x[:, t - 1] + e[:, t]
    if shift is not None:
        x = x + np.asarray(shift)[:, None]
    return x


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_ess_of_ar1(rho):
    x = ar1(rho)
    expected = x.size * (1 - rho) / (1 + rho)
    assert effective_sample_size(x) == pytest.approx(expected, rel=0.15)
    assert split_rhat(x) == pytest.approx(1.0, abs=0.01)


def test_rhat_flags_chains_that_disagree():
    x = ar1(0.5, shift=[0.0, 0.0, 3.0, 3.0])
    assert split_rhat(x) > 1.5


def test_rhat_flags_a_chain_that_drifts():
    """One chain, drifting: its halves disagree, which plain (unsplit) R-hat on several alike drifting chains misses."""
    n = 4000
    drift = np.linspace(0, 4, n)
    x = ar1(0.2, chains=2, n=n) + drift
    assert split_rhat(x) > 1.2


def test_leading_axes_are_batch_axes():
    x = np.stack([ar1(0.0, n=2000, seed=s) for s in (1, 2, 3)])        # (3, chains, n)
    assert split_rhat(x).shape == (3,) and effective_sample_size(x).shape == (3,)
    assert np.allclose(split_rhat(x)[1], split_rhat(x[1]))


def test_constant_draws_give_nan_not_a_crash():
    x = np.ones((2, 100))
    with np.errstate(all="ignore"):
        assert np.isnan(split_rhat(x))


def test_too_few_draws_is_refused():
    with pytest.raises(ValueError, match="at least 8"):
        split_rhat(np.zeros((2, 6)))
