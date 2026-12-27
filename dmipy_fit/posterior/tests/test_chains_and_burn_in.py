"""Two chains from far starts agree; nothing from before the end of the burn-in is kept; the adaptation ends with the
burn-in; the same seed gives the same samples (and a voxel's samples do not depend on the other voxels).

Statistics: the chains' means are compared with the difference over its standard error from the sampler's effective
sample sizes, ``|z| < 4.5`` (two-sided chance of a failure by luck 6.8e-6 per comparison, 2 comparisons: 1.4e-5).
"""
import numpy as np
import pytest

from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.signal_models.gaussian_models import G1Ball

from .conftest import make_scheme, rician

SIGMA = 0.02
LAM = "G1Ball_1_lambda_iso"


@pytest.fixture(scope="module")
def tight():
    """A ball + fixed stick at high SNR: a posterior of two parameters, narrow compared with their ranges."""
    scheme = make_scheme(n_dir=20, bvals=(1e9, 3e9), n_b0=3, seed=3)
    m = MultiCompartmentModel([G1Ball(), C1Stick()])
    m.set_fixed_parameter("C1Stick_1_mu", [np.pi / 2, 0.0])
    m.set_fixed_parameter("C1Stick_1_lambda_par", 1.7e-9)
    truth = {LAM: 2.4e-9, "partial_volume_0": 0.35, "partial_volume_1": 0.65}
    y = rician(m.simulate_signal(scheme, truth), SIGMA, np.random.default_rng(8))
    return m, scheme, y


FAR = {LAM: np.array([0.15e-9, 2.9e-9]), "partial_volume_0": np.array([0.03, 0.97]),
       "partial_volume_1": np.array([0.97, 0.03])}


def run(tight, **kw):
    m, scheme, y = tight
    args = dict(sigma=SIGMA, n_samples=1500, burn_in=1500, thin=2, seed=21, S0=1.0, init=FAR)
    args.update(kw)
    return m.sample(scheme, y, **args)


def test_two_chains_from_far_starts_agree(tight):
    r = run(tight)
    for name in (LAM, "partial_volume_0"):
        a = r.samples[name]            # (chains, n)
        assert r.rhat[name] < 1.01, f"{name}: split R-hat {r.rhat[name]:.4f}"
        ess_each = r.ess[name] / 2
        se = np.sqrt(2 * a.var() / ess_each)
        z = (a[0].mean() - a[1].mean()) / se
        assert abs(z) < 4.5, f"{name}: chain means differ, z = {z:.2f}"
        # the two chains are the same distribution: their central 90 % intervals overlap almost completely
        q0, q1 = np.quantile(a[0], [0.05, 0.95]), np.quantile(a[1], [0.05, 0.95])
        width = q0[1] - q0[0]
        assert np.all(np.abs(q0 - q1) < 0.25 * width)


def test_no_draw_comes_from_before_the_end_of_the_burn_in(tight):
    """thin = 1: the first kept draw of each chain, which started in a far corner, is already in the posterior."""
    r = run(tight, n_samples=400, burn_in=1500, thin=1)
    pooled = np.concatenate([r.samples[LAM][:, 50:].ravel()])
    centre, spread = np.median(pooled), pooled.std()
    first = r.samples[LAM][:, 0]
    assert np.all(np.abs(first - centre) < 6 * spread), (first, centre, spread)
    # and the start really was far: 0.15e-9 and 2.9e-9 against a centre near 2.4e-9 with a spread of
    far = np.abs(np.array(FAR[LAM]) - centre).max() / spread
    assert far > 10, f"the starts are only {far:.1f} spreads away"


def test_adaptation_ends_with_the_burn_in(tight):
    """The kernel after the burn-in is the same whether 100 or 300 draws are kept (same seed): it was not changed
    by anything that happened after the burn-in, and the first 100 draws are identical."""
    short = run(tight, n_samples=100, thin=1)
    long = run(tight, n_samples=300, thin=1)
    assert short.adaptation["adapted_until_iteration"] == 1500
    assert np.array_equal(short.adaptation["kernel_scale"], long.adaptation["kernel_scale"])
    assert np.array_equal(short.adaptation["kernel_cholesky"], long.adaptation["kernel_cholesky"])
    assert np.array_equal(short.samples[LAM], long.samples[LAM][:, :100])


def test_same_seed_same_samples(tight):
    a, b, c = run(tight, seed=5), run(tight, seed=5), run(tight, seed=6)
    for name in a.samples:
        assert np.array_equal(a.samples[name], b.samples[name])
    assert np.array_equal(a.log_posterior, b.log_posterior)
    assert not np.array_equal(a.samples[LAM], c.samples[LAM])
    assert a.seed == 5 and "adaptive Metropolis" in a.sampler and a.likelihood.startswith("rician")


def test_a_voxels_samples_do_not_depend_on_the_other_voxels(tight):
    m, scheme, y = tight
    other = rician(m.simulate_signal(scheme, {LAM: 1.0e-9, "partial_volume_0": 0.6, "partial_volume_1": 0.4}),
                   SIGMA, np.random.default_rng(9))
    kw = dict(sigma=SIGMA, n_samples=200, burn_in=300, thin=1, seed=33, S0=1.0)
    alone = m.sample(scheme, np.stack([y]), **kw)
    together = m.sample(scheme, np.stack([y, other, y]), **kw)
    assert np.array_equal(alone.samples[LAM][0], together.samples[LAM][0])
    assert not np.array_equal(together.samples[LAM][0], together.samples[LAM][2])   # voxel 2: its own stream
    assert together.samples[LAM].shape == (3, 2, 200)


def test_chains_started_in_antipodal_modes_both_visit_both(tight):
    """A stick's signal is the same for mu and -mu, so its orientation posterior has two antipodal modes that a random
    walk cannot cross. The flip move crosses them: two chains started at mu and -mu each spend about half of their
    draws in each mode, and their R-hat on the unit vector's components is about 1. Without the flip a random walk
    crosses only by passing near the origin of the 3-vector, rarely: in 300 draws the chains' fractions are 0.47 and
    0.22 and R-hat 1.07 (with it: 0.52, 0.53, 0.998). Seed 4; asserted: fractions in [0.3, 0.7], R-hat < 1.02."""
    scheme = make_scheme(n_dir=40, bvals=(2e9,), n_b0=2, seed=5)
    m = MultiCompartmentModel([C1Stick()])
    mu_true = np.array([1.1, 0.4])
    y = rician(m.simulate_signal(scheme, {"C1Stick_1_mu": mu_true, "C1Stick_1_lambda_par": 1.7e-9}), SIGMA,
               np.random.default_rng(6))
    antipode = np.array([np.pi - mu_true[0], mu_true[1] + np.pi - 2 * np.pi * (mu_true[1] + np.pi > np.pi)])
    r = m.sample(scheme, y, sigma=SIGMA, n_samples=300, burn_in=1000, thin=2, seed=4, S0=1.0,
                 init={"C1Stick_1_mu": np.stack([mu_true, antipode]), "C1Stick_1_lambda_par": np.array([1.5e-9] * 2)})
    th, ph = r.samples["C1Stick_1_mu"][..., 0], r.samples["C1Stick_1_mu"][..., 1]
    n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)
    n0 = np.array([np.sin(mu_true[0]) * np.cos(mu_true[1]), np.sin(mu_true[0]) * np.sin(mu_true[1]),
                   np.cos(mu_true[0])])
    in_first = (n @ n0 > 0).mean(axis=-1)
    assert np.all((in_first > 0.3) & (in_first < 0.7)), in_first
    assert np.all(r.rhat["C1Stick_1_mu"] < 1.02), r.rhat["C1Stick_1_mu"]
