"""The Gaussian-phase cylinder under a Watson or Bingham spread: the closed form of its rotational harmonics.

The signal along a gradient at angle ``theta`` to the axis is ``exp(-b lambda_par cos^2) * E_perp(g sin theta)``, and
``E_perp = exp(-beta sin^2)`` goes with the square of the gradient across, so the kernel is ``exp(-beta) exp(-(b
lambda_par - beta) cos^2)``: a zeppelin's with ``b lambda_perp`` replaced by ``beta``.

Every reference here is plain quadrature written in this file: the Watson (or Bingham) weight over the sphere times
the undispersed kernel ``exp(-b lambda_par t^2) E_perp(g sqrt(1 - t^2))`` (``E_perp`` the Van Gelderen closed form of
dmipy-analytic), never the package's harmonics.
"""
import functools

import numpy as np
import pytest
from dmipy_analytic.restricted import cylinder
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

from dmipy_fit.core.acquisition_scheme import acquisition_scheme_from_bvalues, g_from_b
from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed, SD2BinghamDistributed
from dmipy_fit.signal_models.cylinder_models import C4CylinderGaussianPhaseApproximation as C4
from dmipy_fit.utils import utils

D_PERP = 1.7e-9      # the default diffusion_perpendicular
DELTA, BIG_DELTA = 8e-3, 40e-3
LAMBDA = 1.1e-9
GRADIENTS = {'along': [0., 0., 1.], 'across': [1., 0., 0.], '45 degrees': [1., 0., 1.]}


def _ten_sample_harmonics(self, acquisition_scheme, **kwargs):
    """The harmonics as they were formed before: the model at ten angles in 0..90 degrees, fitted by least squares."""
    rh_scheme = acquisition_scheme.rotational_harmonics_scheme
    kwargs['mu'] = [0., 0.]
    sampled = self(rh_scheme, **kwargs).reshape([-1, rh_scheme.Nsamples])
    max_order = max(rh_scheme.shell_sh_orders.values())
    rh = np.zeros((len(sampled), max_order // 2 + 1))
    for i, order in enumerate(rh_scheme.shell_sh_orders.values()):
        rh[i, :order // 2 + 1] = rh_scheme.inverse_rh_matrix[order] @ sampled[i]
    return rh


def _scheme(bvalues, directions):
    """A b = 0 row, then each b with each direction (one shell per b)."""
    rows = [(0.0, [0., 0., 1.])] + [(b, d) for b in bvalues for d in directions]
    b = np.array([r[0] for r in rows])
    n = np.array([np.asarray(r[1], float) / np.linalg.norm(r[1]) for r in rows])
    return acquisition_scheme_from_bvalues(b, n, DELTA, BIG_DELTA)


@functools.lru_cache(maxsize=None)
def _shell_scheme(b):
    return _scheme([b], [[0., 0., 1.]])


def _kernel(b, diameter, lambda_par, c):
    """The undispersed signal at cosine ``c`` between the axis and the gradient (reference, not the package's)."""
    g = float(g_from_b(np.array([b]), DELTA, BIG_DELTA)[0])
    across = cylinder.gaussian_phase(g * np.sqrt(np.clip(1.0 - c ** 2, 0.0, 1.0)), DELTA, BIG_DELTA, diameter, D_PERP)
    return np.exp(-b * lambda_par * c ** 2) * across


def _sphere_nodes(n_theta=300, n_phi=360):
    t, w = leggauss(n_theta)
    phi = (np.arange(n_phi) + 0.5) * 2.0 * np.pi / n_phi
    st = np.sqrt(1.0 - t ** 2)
    n = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)), np.outer(t, np.ones(n_phi))], axis=-1)
    return n, np.outer(w, np.ones(n_phi))


def _dispersed_reference(b, diameter, lambda_par, gradient, log_weight):
    """``int w(n) E(n . g) dn / int w dn`` on a Gauss-Legendre x trapezoid grid; ``log_weight(n)`` the log density."""
    n, w = _sphere_nodes()
    g = np.asarray(gradient, float) / np.linalg.norm(gradient)
    lw = log_weight(n)
    weight = w * np.exp(lw - lw.max())
    return float(np.sum(weight * _kernel(b, diameter, lambda_par, n @ g)) / np.sum(weight))


def _watson_log_weight(odi):
    kappa = 1.0 / np.tan(odi * np.pi / 2.0)
    return lambda n: kappa * n[..., 2] ** 2


def _watson_signal(bvalues, odi, diameter, lambda_par=LAMBDA):
    scheme = _scheme(bvalues, GRADIENTS.values())
    model = SD1WatsonDistributed([C4()])
    E = model(scheme, SD1Watson_1_mu=[0., 0.], SD1Watson_1_odi=odi,
              C4CylinderGaussianPhaseApproximation_1_lambda_par=lambda_par,
              C4CylinderGaussianPhaseApproximation_1_diameter=diameter)
    return E[1:].reshape(len(bvalues), len(GRADIENTS))


def _kernel_rh_by_quadrature(b, diameter, lambda_par, n_levels):
    t, w = leggauss(2000)
    E = _kernel(b, diameter, lambda_par, t)
    return np.array([2 * np.pi * np.sqrt((4 * m + 1) / (4 * np.pi)) * np.sum(w * eval_legendre(2 * m, t) * E)
                     for m in range(n_levels)])


def _across_exponent(b, diameter):
    g = float(g_from_b(np.array([b]), DELTA, BIG_DELTA)[0])
    return -np.log(cylinder.gaussian_phase(g, DELTA, BIG_DELTA, diameter, D_PERP))


# ----------------------------------------------------------------------------------------------------------------
# the harmonics of the kernel
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('diameter', [1e-6, 4e-6, 10e-6])
@pytest.mark.parametrize('b', [2e9, 7e9, 42.8e9, 150e9])
@pytest.mark.parametrize('lambda_par', [LAMBDA, 1e-14], ids=['beta_below_axial', 'beta_above_axial'])
def test_c4_rotational_harmonics_match_quadrature_of_the_kernel(b, diameter, lambda_par):
    """Each shell's zonal harmonics, to every order the shell carries, against the quadrature of the kernel; with a
    tiny ``lambda_par`` the exponent across exceeds the one along (``kappa > 0``), the other sign of the closed form."""
    beta = _across_exponent(b, diameter)
    assert (beta > b * lambda_par) == (lambda_par < LAMBDA)
    scheme = _shell_scheme(b)
    rh = C4().rotational_harmonics_representation(scheme, lambda_par=lambda_par, diameter=diameter)[0]
    expected = _kernel_rh_by_quadrature(b, diameter, lambda_par, len(rh))
    np.testing.assert_allclose(rh, expected, rtol=0, atol=1e-9 * abs(expected).max() + 1e-14)


def test_c4_harmonics_where_the_two_exponents_meet():
    """``b lambda_par = beta``: the kernel is constant, only the zeroth harmonic is left (``exp(-beta) 2 sqrt(pi)``)."""
    b, diameter = 42.8e9, 2e-6
    beta = _across_exponent(b, diameter)
    rh = C4().rotational_harmonics_representation(
        _shell_scheme(b), lambda_par=beta / b, diameter=diameter)[0]
    np.testing.assert_allclose(rh[0], np.exp(-beta) * 4.0 * np.pi * np.sqrt(1 / (4 * np.pi)), rtol=1e-12)
    np.testing.assert_allclose(rh[1:], 0.0, atol=1e-12)


@pytest.mark.parametrize('diameter', [1e-6, 4e-6, 10e-6])
@pytest.mark.parametrize('b', [2e9, 42.8e9, 150e9])
def test_c4_spherical_mean_is_the_average_of_the_kernel(b, diameter):
    """The spherical mean of the same harmonics: ``1/2 int_{-1}^{1} E(t) dt``."""
    scheme = _shell_scheme(b)
    mean = C4().spherical_mean(scheme, lambda_par=LAMBDA, diameter=diameter)
    t, w = leggauss(2000)
    expected = 0.5 * np.sum(w * _kernel(b, diameter, LAMBDA, t))
    np.testing.assert_allclose(mean[scheme.unique_dwi_indices], expected, rtol=1e-9)


# ----------------------------------------------------------------------------------------------------------------
# the dispersed signal
# ----------------------------------------------------------------------------------------------------------------

BVALUES = np.array([6.8, 15.4, 27.4, 42.8, 61.6, 83.8, 123.5, 150.0]) * 1e9


@pytest.mark.parametrize('odi, diameter', [(0.25, 1e-6), (0.25, 2e-6), (0.25, 4e-6), (0.25, 10e-6), (0.1, 10e-6)])
def test_c4_watson_signal_matches_quadrature_over_the_sphere(odi, diameter):
    """Along, across and at 45 degrees, b 6.8 to 150 ms/um2, within 1e-4 of S0. (Narrower spreads, ODI 0.1 at small
    diameters, are limited by the harmonic order of the shells, not by the kernel: see the order tests.)"""
    E = _watson_signal(BVALUES, odi, diameter)
    reference = np.array([[_dispersed_reference(b, diameter, LAMBDA, g, _watson_log_weight(odi))
                           for g in GRADIENTS.values()] for b in BVALUES])
    np.testing.assert_allclose(E, reference, rtol=0, atol=1e-4)


# the second table of the ticket: gradient across the bundle, 2 um diameter, delta 8, Delta 40 ms, lambda_par 1.1
TICKET_TABLE = {
    0.10: {6.8: 0.6521, 15.4: 0.4961, 42.8: 0.3225, 83.8: 0.2341, 123.5: 0.1926},
    0.25: {6.8: 0.4573, 15.4: 0.3208, 42.8: 0.1971, 83.8: 0.1405, 123.5: 0.1148},
}


@pytest.mark.parametrize('odi', [0.10, 0.25])
def test_ticket_table_is_reproduced_by_the_quadrature(odi):
    for b_ms, expected in TICKET_TABLE[odi].items():
        got = _dispersed_reference(b_ms * 1e9, 2e-6, LAMBDA, GRADIENTS['across'], _watson_log_weight(odi))
        assert got == pytest.approx(expected, abs=1.5e-4), (odi, b_ms)


def test_c4_watson_signal_reproduces_the_ticket_table_at_odi_025():
    bs = [6.8, 15.4, 42.8, 83.8, 123.5]
    E = _watson_signal(np.array(bs) * 1e9, 0.25, 2e-6)[:, 1]
    np.testing.assert_allclose(E, [TICKET_TABLE[0.25][b] for b in bs], rtol=0, atol=2e-4)


def test_c4_watson_signal_odi_010_is_close_to_the_ticket_table():
    """ODI 0.10 keeps an error from the shell's harmonic order (14), 1e-3 at 2 um, where the ten samples gave 0.06."""
    bs = [6.8, 15.4, 42.8, 83.8, 123.5]
    E = _watson_signal(np.array(bs) * 1e9, 0.10, 2e-6)[:, 1]
    np.testing.assert_allclose(E, [TICKET_TABLE[0.10][b] for b in bs], rtol=0, atol=1e-3)


@pytest.mark.parametrize('odi', [0.1, 0.25])
def test_below_b7_the_change_from_the_ten_samples_is_under_1e4(odi, monkeypatch):
    """Where nothing was wrong (2 <= b < 7 ms/um2) the closed form changes the dispersed signal by less than 1e-4.
    (At b = 1, a shell of order 6, the two differ by 1.25e-4 at ODI 0.1: the ten samples fit the order-6 harmonics by
    least squares, the closed form takes the kernel's own; both are truncated there, 2e-4 bounds it.)"""
    bvalues = np.array([1.0, 2.0, 4.0, 5.5, 6.8]) * 1e9
    new = _watson_signal(bvalues, odi, 2e-6)
    monkeypatch.setattr(C4, 'rotational_harmonics_representation', _ten_sample_harmonics)
    old = _watson_signal(bvalues, odi, 2e-6)
    assert np.abs(new - old)[1:].max() < 1e-4
    assert np.abs(new - old)[0].max() < 2e-4


def test_the_ten_samples_are_wrong_where_the_ticket_says(monkeypatch):
    """A guard on the premise: the ten-sample harmonics miss the quadrature by more than 0.03 at b 123.5, ODI 0.10."""
    monkeypatch.setattr(C4, 'rotational_harmonics_representation', _ten_sample_harmonics)
    old = _watson_signal(np.array([123.5e9]), 0.10, 2e-6)[0, 1]
    assert old - TICKET_TABLE[0.10][123.5] > 0.03


def test_c4_bingham_signal_matches_quadrature_over_the_sphere():
    """Once with Bingham: kappa 3.2 (ODI 0.2), beta_fraction 0.5 about the second axis the package orients."""
    odi, beta_fraction, psi, diameter = 0.2, 0.5, 0.3, 4e-6
    mu = np.array([0.4, 0.7])
    kappa = 1.0 / np.tan(odi * np.pi / 2.0)
    mu1 = utils.unitsphere2cart_1d(mu)
    mu2 = utils.rotation_matrix_100_to_theta_phi_psi(mu[0], mu[1], psi) @ np.array([0., 1., 0.])
    log_weight = lambda n: kappa * (n @ mu1) ** 2 + beta_fraction * kappa * (n @ mu2) ** 2
    scheme = _scheme(BVALUES[[1, 3, 5]], GRADIENTS.values())
    E = SD2BinghamDistributed([C4()])(
        scheme, SD2Bingham_1_mu=mu, SD2Bingham_1_psi=psi, SD2Bingham_1_odi=odi,
        SD2Bingham_1_beta_fraction=beta_fraction,
        C4CylinderGaussianPhaseApproximation_1_lambda_par=LAMBDA,
        C4CylinderGaussianPhaseApproximation_1_diameter=diameter)[1:].reshape(3, 3)
    reference = np.array([[_dispersed_reference(b, diameter, LAMBDA, g, log_weight) for g in GRADIENTS.values()]
                          for b in BVALUES[[1, 3, 5]]])
    np.testing.assert_allclose(E, reference, rtol=0, atol=1e-4)


def test_c4_undispersed_call_is_the_kernel_the_references_use():
    """The reference kernel written in this file is the package's own undispersed signal."""
    b = 42.8e9
    scheme = _scheme([b], GRADIENTS.values())
    E = C4()(scheme, mu=[0., 0.], lambda_par=LAMBDA, diameter=2e-6)[1:]
    c = np.array([1.0, 0.0, 1 / np.sqrt(2)])
    np.testing.assert_allclose(E, _kernel(b, 2e-6, LAMBDA, c), rtol=1e-12)
