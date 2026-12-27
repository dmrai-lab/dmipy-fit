"""Coverage: truths drawn from the priors, data simulated from them, the central 50 % and 90 % intervals of the
posterior contain the truth as often as they claim (simulation-based calibration, Talts et al. 2018, arXiv:1804.06788:
with the truth drawn from the prior the posterior is exactly calibrated).

Set-up: 200 voxels, each with its own truth; a ball (``lambda_iso`` fixed) and a stick of fixed orientation, free
``lambda_par`` (prior Beta(2, 2) on its range) and the fractions (the default uniform simplex measure; the
``partial_volume_0`` interval is the one checked). Rician noise ``sigma = 0.1``, ``S0 = 1`` known. Seeds are stated.

Statistic: the number of the 200 truths inside each interval is Binomial(200, level); it must lie within 4.5 binomial
standard deviations of ``200 * level`` (50 %: 100 +- 31.8, 90 %: 180 +- 19.1). Two parameters x two levels = 4
checks, each failing by luck with probability 6.8e-6 (two-sided normal approximation, 4.5 sd): below 2.8e-5 in all.
"""
import numpy as np
import pytest

from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.posterior import Beta
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.signal_models.gaussian_models import G1Ball

from .conftest import make_scheme, rician

N_VOXELS = 200
SIGMA = 0.1


@pytest.fixture(scope="module")
def coverage():
    scheme = make_scheme(n_dir=12, bvals=(1e9, 2.5e9), n_b0=2)
    m = MultiCompartmentModel([G1Ball(), C1Stick()])
    ball, stick = m.model_names
    m.set_fixed_parameter(ball + "lambda_iso", 2.5e-9)
    m.set_fixed_parameter(stick + "mu", [np.pi / 2, 0.0])
    lam_name = stick + "lambda_par"
    lo, hi = np.asarray(m.parameter_ranges[lam_name]) * m.parameter_scales[lam_name]
    rng = np.random.default_rng(4242)
    lam = lo + (hi - lo) * rng.beta(2.0, 2.0, size=N_VOXELS)
    f = rng.dirichlet([1.0, 1.0], size=N_VOXELS)
    clean = np.array([
        m.simulate_signal(scheme, {lam_name: lam[i], "partial_volume_0": f[i, 0], "partial_volume_1": f[i, 1]})
        for i in range(N_VOXELS)])
    y = rician(clean, SIGMA, rng)
    r = m.sample(scheme, y, priors={lam_name: Beta(2.0, 2.0)}, sigma=SIGMA, n_samples=600, burn_in=800, thin=2,
                 seed=909, S0=1.0)
    return r, {lam_name: lam, "partial_volume_0": f[:, 0]}


@pytest.mark.parametrize("level", [0.5, 0.9])
def test_intervals_cover_the_truth(coverage, level):
    r, truth = coverage
    for name, t in truth.items():
        lo, hi = r.credible_interval(name, level)
        inside = int(np.sum((t >= lo) & (t <= hi)))
        sd = np.sqrt(N_VOXELS * level * (1 - level))
        assert abs(inside - N_VOXELS * level) <= 4.5 * sd, \
            f"{name}: {inside} of {N_VOXELS} truths inside the {level:.0%} interval (expect {N_VOXELS * level:.0f} +- {4.5 * sd:.1f})"


def test_chains_converged_in_most_voxels(coverage):
    r, _ = coverage
    name = "partial_volume_0"
    assert np.mean(r.rhat[name] < 1.05) > 0.95
    assert np.all((r.acceptance_rate > 0.05) & (r.acceptance_rate < 0.7))
