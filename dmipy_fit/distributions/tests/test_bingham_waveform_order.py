"""A Bingham spread on a drawn waveform takes its harmonic order from the same truncation bound as the Watson.

* A Bingham without a fan (``beta_fraction`` 0) IS a Watson: the two agree to 1e-4 at every row of the reported table
  (a stick, trapezoid pulses of 23 ms, the gradient across / along / slanted to the bundle).
* A Bingham with a fan (0.3 and 0.8) is compared with a plain sum over the sphere written here: the undispersed kernel
  of the model at the axes of a Gauss-Legendre x uniform grid, weighted by ``exp(kappa (n.mu)^2 + beta (n.mu_beta)^2)``.
* The warning is kept once per model and scheme by a weak mark (never by ``id``), and names the worst breach.
"""
import builtins
import gc
import warnings
from typing import Any

import numpy as np
import pytest
from dmipy_replay.sequences import ogse

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
from dmipy_fit.distributions import distribute_models
from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed, SD2BinghamDistributed
from dmipy_fit.signal_models.cylinder_models import C1Stick, C4CylinderGaussianPhaseApproximation as C4
from dmipy_fit.signal_models.gaussian_models import G2Zeppelin
from dmipy_fit.signal_models.tests.test_c4_dispersion_closed_form import GRADIENTS, _scheme as _pgse_scheme
from dmipy_fit.utils import utils

D = 1.7e-9
DELTA = 23e-3
DIAMETER = 3e-6
SLANTED = [0.6, 0.0, 0.8]
DIRECTIONS = {'across': [1.0, 0.0, 0.0], 'along': [0.0, 0.0, 1.0], 'slanted': SLANTED}


def _odi_of_kappa(kappa):
    return 2.0 / np.pi * np.arctan(1.0 / kappa)


def _trapezoid_scheme(directions, b_target):
    """One row per direction, a trapezoid pulse of 23 ms on each side of the 180, scaled to ``b_target`` [ms/um^2]."""
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    m = len(directions)

    def build(g):
        seq = ogse(directions, np.full(m, 1.0 / (2.0 * DELTA)), np.full(m, DELTA), shape="trapezoid",
                   Delta=DELTA + 5e-3, gradient_strengths=np.full(m, g))
        return AcquisitionScheme(seq, require_b0=False)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        g = 1e-3 * np.sqrt(b_target * 1e9 / build(1e-3).bvalues[0])      # b goes about as g^2: the ramps move with g
        for _ in range(30):
            scheme = build(g)
            if abs(scheme.bvalues[0] / (b_target * 1e9) - 1.0) < 1e-10:
                break
            g *= np.sqrt(b_target * 1e9 / scheme.bvalues[0])
    assert scheme.bvalues[0] == pytest.approx(b_target * 1e9, rel=1e-9)
    return scheme


def _parameters(model, odi, beta_fraction=None, **kernel):
    out: dict[str, Any] = {}
    for name in model.parameter_names:
        if name.endswith('_mu'):
            out[name] = [0.0, 0.0]
        elif name.endswith('_odi'):
            out[name] = odi
        elif name.endswith('_beta_fraction'):
            out[name] = beta_fraction
        elif name.endswith('_psi'):
            out[name] = 0.0
        else:
            out[name] = kernel[name.split('_1_')[-1]]
    return out


def _stick():
    return C1Stick, {'lambda_par': D}


# ---------------------------------------------------------------------------------------------------------
# 1. without a fan, the Bingham is the Watson
# ---------------------------------------------------------------------------------------------------------
TABLE = [(2.7, 0.02), (16.4, 0.02), (16.4, 0.10), (62.1, 0.02), (62.1, 0.10), (62.1, 0.30)]


@pytest.mark.parametrize('b, odi', TABLE, ids=lambda v: str(v))
def test_a_bingham_without_a_fan_equals_the_watson_on_a_waveform(b, odi):
    scheme = _trapezoid_scheme(list(DIRECTIONS.values()), b)
    watson = SD1WatsonDistributed([C1Stick()])
    bingham = SD2BinghamDistributed([C1Stick()])
    with warnings.catch_warnings():
        warnings.simplefilter('error')       # a stick in the declared range meets the bound: no warning either
        expected = watson(scheme, **_parameters(watson, odi, lambda_par=D))
        got = bingham(scheme, **_parameters(bingham, odi, beta_fraction=0.0, lambda_par=D))
    assert got == pytest.approx(expected, abs=1e-4)


# ---------------------------------------------------------------------------------------------------------
# 2. with a fan, against a plain sum over the sphere
# ---------------------------------------------------------------------------------------------------------
N_COS, N_PHI = 360, 512


def _sphere_grid():
    """Axes ``n`` on the whole sphere (Gauss-Legendre in z, uniform in the azimuth) and their quadrature weights."""
    z, wz = np.polynomial.legendre.leggauss(N_COS)
    phi = (np.arange(N_PHI) + 0.5) * 2.0 * np.pi / N_PHI
    zz, pp = np.meshgrid(z, phi, indexing='ij')
    s = np.sqrt(1.0 - zz ** 2)
    n = np.stack([s * np.cos(pp), s * np.sin(pp), zz], axis=-1).reshape(-1, 3)
    return n, np.repeat(wz, N_PHI) * 2.0 * np.pi / N_PHI


def _plain_sum(kernel_model, kernel, b, odi, beta_fraction, direction):
    """``sum_j w_j rho(n_j) E(n_j . g) / sum_j w_j rho(n_j)`` for a fibre axis ``n_j`` and the gradient ``g``.

    ``E`` is the model's own undispersed signal for an axis z and the gradient at the angle with ``n_j . g = s``; it is a
    smooth function of ``s`` (a Gaussian in s^2), tabulated at 160 Chebyshev nodes of [-1, 1] and read back as their
    interpolating polynomial. The density is written out: z is the principal axis, y the secondary one (psi = 0)."""
    kappa = 1.0 / np.tan(odi * np.pi / 2.0)
    beta = beta_fraction * kappa
    mu_beta = utils.rotation_matrix_100_to_theta_phi_psi(0.0, 0.0, 0.0) @ np.array([0.0, 1.0, 0.0])
    assert np.allclose(mu_beta, [0.0, 1.0, 0.0])
    nodes = np.cos((2 * np.arange(160) + 1) * np.pi / 320)
    gradients = np.stack([np.sqrt(1.0 - nodes ** 2), np.zeros_like(nodes), nodes], axis=1)
    scheme = _trapezoid_scheme(gradients, b)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        kernel_values = kernel_model(scheme, mu=[0.0, 0.0], **kernel)
    interpolant = np.polynomial.chebyshev.Chebyshev.fit(nodes, kernel_values, 159)
    n, w = _sphere_grid()
    log_rho = kappa * n[:, 2] ** 2 + beta * (n @ mu_beta) ** 2
    rho = w * np.exp(log_rho - log_rho.max())
    g = np.asarray(direction, float) / np.linalg.norm(direction)
    return float(np.sum(rho * interpolant(n @ g)) / np.sum(rho))


KERNELS = {
    'stick': (C1Stick, {'lambda_par': D}),
    'zeppelin': (G2Zeppelin, {'lambda_par': D, 'lambda_perp': 0.3 * D}),
    'c4': (C4, {'lambda_par': D, 'diameter': DIAMETER}),
}


@pytest.mark.parametrize('beta_fraction', [0.3, 0.8])
@pytest.mark.parametrize('b', [1.0, 16.0, 62.0])
@pytest.mark.parametrize('kernel_name', list(KERNELS))
def test_a_bingham_with_a_fan_equals_a_plain_sum_over_the_sphere(kernel_name, b, beta_fraction):
    kernel_class, kernel = KERNELS[kernel_name]
    kernel_model = kernel_class()
    model = SD2BinghamDistributed([kernel_class()])
    scheme = _trapezoid_scheme(list(DIRECTIONS.values()), b)
    for odi in (0.02, 0.10, 0.30):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            got = model(scheme, **_parameters(model, odi, beta_fraction=beta_fraction, **kernel))
        expected = [_plain_sum(kernel_model, kernel, b, odi, beta_fraction, d) for d in DIRECTIONS.values()]
        assert got == pytest.approx(expected, abs=model.sh_tolerance + 1e-5), (kernel_name, b, odi, beta_fraction)


# ---------------------------------------------------------------------------------------------------------
# 3. the bound is the same function for both densities; the JAX harmonics route refuses a waveform by name
# ---------------------------------------------------------------------------------------------------------
def test_the_two_densities_share_the_tail_energy_of_a_watson():
    """A Bingham without a fan has the energy per order of the Watson of its concentration (one tail, two densities)."""
    watson = SD1WatsonDistributed([C1Stick()])
    bingham = SD2BinghamDistributed([C1Stick()])
    for odi in (0.02, 0.1, 0.3):
        w = watson._distribution_tail_energy({'odi': odi}, 48)
        b = bingham._distribution_tail_energy({'odi': odi, 'beta_fraction': 0.0}, 48)
        assert b == pytest.approx(w, rel=1e-6, abs=1e-12)


def test_the_jax_harmonics_route_refuses_a_waveform_by_name():
    pytest.importorskip('jax')
    from dmipy_fit.jax.multicompartment_jax import _make_bingham_jax_fn, _make_watson_jax_fn
    scheme = _trapezoid_scheme([[1.0, 0.0, 0.0]], 2.7)
    for factory, model_class in ((_make_bingham_jax_fn, SD2BinghamDistributed), (_make_watson_jax_fn, SD1WatsonDistributed)):
        with pytest.raises(NotImplementedError, match=model_class.__name__ + ": no JAX route for a scheme with rows that play"):
            factory(model_class([C1Stick()]), scheme)


# ---------------------------------------------------------------------------------------------------------
# 4. the warning: once per model and scheme, kept by a weak mark; it names the worst breach
# ---------------------------------------------------------------------------------------------------------
def _breaching_call(model, scheme):
    """A stick of 1.7 um2/ms at b 62 in a bundle of odi 0.02 under a ceiling of 8: the bound is not met."""
    return model(scheme, **_parameters(model, 0.02, beta_fraction=0.5, lambda_par=D)) if isinstance(
        model, SD2BinghamDistributed) else model(scheme, **_parameters(model, 0.02, lambda_par=D))


def _low_ceiling(model_class):
    model = model_class([C1Stick()])
    model._WAVEFORM_L_MAX_CEILING = 8
    return model


def test_the_warning_is_once_per_model_and_scheme_and_a_new_model_is_not_silenced_by_the_id_of_a_deleted_one():
    scheme = _trapezoid_scheme([[1.0, 0.0, 0.0]], 62.0)
    model = _low_ceiling(SD2BinghamDistributed)
    with pytest.warns(UserWarning, match='no order up to 8 meets it') as record:
        _breaching_call(model, scheme)
        _breaching_call(model, scheme)
    assert len(record) == 1
    # a model deleted leaves no mark behind (the scheme holds it weakly)
    del model
    gc.collect()
    assert all(len(marks) == 0 for kinds in distribute_models._WARNED.get(scheme, {}).values() for marks in [kinds])
    # an id() shared with another live model is no reason for silence: every id() is the same here
    first, second = _low_ceiling(SD2BinghamDistributed), _low_ceiling(SD2BinghamDistributed)
    real_id = builtins.id
    builtins.id = lambda obj: 1
    try:
        with pytest.warns(UserWarning, match='no order up to 8 meets it') as record:
            _breaching_call(first, scheme)
            _breaching_call(second, scheme)
    finally:
        builtins.id = real_id
    assert len(record) == 2


def _warning_text(model, scheme, **parameters):
    with pytest.warns(UserWarning) as record:
        model(scheme, **parameters)
    assert len(record) == 1
    return str(record[0].message)


def _two_compartment_parameters(model, **by_prefix):
    out: dict[str, Any] = {}
    for name in model.parameter_names:
        if name.endswith('_mu'):
            out[name] = [0.0, 0.0]
        elif name.endswith('_odi'):
            out[name] = _odi_of_kappa(320.0)
        elif name.startswith('partial_volume'):
            out[name] = 0.5
        else:
            out[name] = by_prefix[name]
    return out


@pytest.mark.parametrize('order', ['stick_first', 'zeppelin_first'])
def test_the_warning_names_the_worst_breach_of_several_compartments(order):
    """Two compartments breach the bound at the ceiling (b 150 ms/um2, concentration 320, outside the declared range): the
    one warning names the compartment whose own bound is the larger, whichever is listed first."""
    scheme = _pgse_scheme([150e9], [GRADIENTS['across']])
    stick_kernel = {'C1Stick_1_lambda_par': 2.5e-9}
    zeppelin_kernel = {'G2Zeppelin_1_lambda_par': 3e-9, 'G2Zeppelin_1_lambda_perp': 0.0}

    def alone(model, kernel):
        return float(_warning_text(model, scheme, **_two_compartment_parameters(model, **kernel)).split(
            'leaves a truncation bound of ')[1].split(',')[0])

    bounds = {'C1Stick_1_': alone(SD1WatsonDistributed([C1Stick()]), stick_kernel),
              'G2Zeppelin_1_': alone(SD1WatsonDistributed([G2Zeppelin()]), zeppelin_kernel)}
    worst, mildest = sorted(bounds, key=lambda name: bounds[name], reverse=True)
    assert bounds[worst] > bounds[mildest] > SD1WatsonDistributed([C1Stick()]).sh_tolerance
    both = [C1Stick(), G2Zeppelin()] if order == 'stick_first' else [G2Zeppelin(), C1Stick()]
    model = SD1WatsonDistributed(both)
    message = _warning_text(model, scheme, **_two_compartment_parameters(model, **stick_kernel, **zeppelin_kernel))
    assert "'{}'".format(worst) in message and "'{}'".format(mildest) not in message
    assert 'leaves a truncation bound of {:.3g}'.format(bounds[worst]) in message


# ---------------------------------------------------------------------------------------------------------
# 5. a kernel with no order of its own to set takes its fixed order: said, once
# ---------------------------------------------------------------------------------------------------------
def test_a_kernel_without_a_truncation_bound_is_warned_about_by_name():
    stick_base: Any = C1Stick

    class FixedOrderStick(stick_base):
        """A stick whose ``signal_lm`` takes no order (the order 8 of its own)."""

        def signal_lm(self, acquisition_scheme, **kwargs):
            return C1Stick.signal_lm(self, acquisition_scheme, l_max=8, **kwargs)

    scheme = _trapezoid_scheme([[1.0, 0.0, 0.0]], 2.7)
    for model_class in (SD1WatsonDistributed, SD2BinghamDistributed):
        model = model_class([FixedOrderStick()])
        kwargs = _parameters(model, 0.1, beta_fraction=0.0, lambda_par=D)
        with pytest.warns(UserWarning, match=model_class.__name__ + ": 'FixedOrderStick_1_' has no truncation bound") as r:
            first = model(scheme, **kwargs)
            second = model(scheme, **kwargs)
        assert len(r) == 1 and np.all(first == second)
