"""The posterior of a cylinder's diameter: small cylinders are not told apart, large ones are.

A lone cylinder (Stejskal-Tanner approximation, fixed orientation across the gradients, ``lambda_par = 1.7e-9``) with
a free diameter (uniform prior over its range, 0.01 to 20 um) measured with a clinical-strength PGSE protocol
(``delta = 12.8 ms``, ``Delta = 43.4 ms``, 7 gradient strengths from 20 mT/m to 30 mT/m and the b = 0, three
repeats) with Rician noise ``sigma = 0.03``. The data are the noise-free signals (the posterior is that of the mean
data, free of the luck of a noise draw), seed 3.

Statistic: the overlap ``OVL = 1 - TV = sum_bins min(p_a, p_b)`` of two posteriors' histograms (40 bins of 0.5 um
over the prior range; 1 = the same distribution, 0 = disjoint). With the sampler's ESS of about 1500 the overlap of
two histograms has a standard error of about 0.02. Measured (this seed): OVL(1 um, 3 um) = 0.84,
OVL(5 um, 10 um) = 0.007. Asserted: OVL(1, 3) > 0.7 (7 standard errors below the measured value) and
OVL(5, 10) < 0.05, a chance of a failure by luck below 1e-6 each.
"""
import numpy as np
import pytest

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.signal_models.cylinder_models import C2CylinderStejskalTannerApproximation

GAMMA = 267.513e6
DELTA, BIG_DELTA, SIGMA = 12.8e-3, 43.4e-3, 0.03
DIAMETERS_UM = (1, 3, 5, 10)


@pytest.fixture(scope="module")
def posteriors():
    G = np.tile(np.r_[0.0, np.linspace(0.02, 0.03, 7)], 3)
    b = (GAMMA * G * DELTA) ** 2 * (BIG_DELTA - DELTA / 3)
    scheme = AcquisitionScheme.from_pgse(b, np.tile([[0, 1.0, 0]], (len(G), 1)), delta=DELTA, Delta=BIG_DELTA)
    m = MultiCompartmentModel([C2CylinderStejskalTannerApproximation()])
    n = m.model_names[0]
    m.set_fixed_parameter(n + "mu", [np.pi / 2, 0.0])
    m.set_fixed_parameter(n + "lambda_par", 1.7e-9)
    out = {}
    for d in DIAMETERS_UM:
        clean = m.simulate_signal(scheme, {n + "diameter": d * 1e-6})
        r = m.sample(scheme, clean, sigma=SIGMA, n_samples=2000, burn_in=1500, thin=3, seed=3, S0=1.0)
        assert r.rhat[n + "diameter"] < 1.01
        out[d] = r.pooled(n + "diameter") * 1e6
    return out


def overlap(a, b):
    edges = np.linspace(0, 20, 41)
    pa, _ = np.histogram(a, bins=edges)
    pb, _ = np.histogram(b, bins=edges)
    return float(np.minimum(pa / pa.sum(), pb / pb.sum()).sum())


def test_small_cylinders_are_not_told_apart(posteriors):
    ovl = overlap(posteriors[1], posteriors[3])
    assert ovl > 0.7, f"OVL(1 um, 3 um) = {ovl:.3f}"


def test_large_cylinders_are_told_apart(posteriors):
    ovl = overlap(posteriors[5], posteriors[10])
    assert ovl < 0.05, f"OVL(5 um, 10 um) = {ovl:.3f}"
    # and the posterior of 10 um is centred on its truth and narrow
    q = np.quantile(posteriors[10], [0.05, 0.5, 0.95])
    assert q[0] < 10 < q[2] and q[2] - q[0] < 3
