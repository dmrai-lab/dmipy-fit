"""The JAX twin of the Gaussian-phase cylinder's closed-form harmonics under a Watson spread."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

jax = pytest.importorskip('jax')
import jax.numpy as jnp  # noqa: E402

from dmipy_fit.core.acquisition_scheme import acquisition_scheme_from_bvalues  # noqa: E402
from dmipy_fit.core.modeling_framework import MultiCompartmentModel  # noqa: E402
from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed  # noqa: E402
from dmipy_fit.jax.kernel_rh_jax import kernel_rh_jax, kernel_rh_nodes, pgse_exponent_across_jax  # noqa: E402
from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn  # noqa: E402
from dmipy_fit.signal_models.cylinder_models import C4CylinderGaussianPhaseApproximation as C4  # noqa: E402
from dmipy_fit.utils.sh_analytical import gaussian_kernel_rh  # noqa: E402

DELTA, BIG_DELTA = 8e-3, 40e-3
PREFIX = 'SD1WatsonDistributed_1_'


@pytest.mark.parametrize('along, across', [(0.0, 0.0), (5.0, 0.3), (100.0, 3.0), (300.0, 20.0), (0.3, 5.0),
                                           (1.0, 1.0), (50.0, 50.0), (2.0, 300.0)])
def test_kernel_rh_jax_equals_the_numpy_closed_form(along, across):
    """``exp(-along t^2 - across (1 - t^2))`` is a zeppelin with ``b lambda_perp = across`` and ``b lambda_par = along``."""
    t, weighted = kernel_rh_nodes(max(along, across), 8)
    got = np.asarray(kernel_rh_jax(along, across, t, weighted))
    expected = gaussian_kernel_rh(1.0, along, across, sh_order=14)
    assert_allclose(got, expected, rtol=0, atol=1e-9 * np.abs(expected).max())


def test_kernel_rh_jax_gradients_are_finite_and_smooth_where_the_exponents_meet():
    """``b lambda_par = beta``: no division by their difference, so the derivative is finite and equals a difference."""
    t, weighted = kernel_rh_nodes(60.0, 8)

    def loss(a, c):
        return jnp.sum(kernel_rh_jax(a, c, t, weighted) * jnp.arange(1.0, 9.0))

    for a, c in [(7.0, 7.0), (1e-9, 1e-9), (0.0, 0.0), (30.0, 30.0 + 1e-7)]:
        da, dc = jax.grad(loss, argnums=(0, 1))(a, c)
        assert np.isfinite(da) and np.isfinite(dc), (a, c)
    da, dc = jax.grad(loss, argnums=(0, 1))(7.0, 7.0)
    h = 1e-5
    assert_allclose(da, (loss(7.0 + h, 7.0) - loss(7.0 - h, 7.0)) / (2 * h), rtol=1e-6)
    assert_allclose(dc, (loss(7.0, 7.0 + h) - loss(7.0, 7.0 - h)) / (2 * h), rtol=1e-6)


@pytest.mark.parametrize('diameter', [0.5e-6, 2e-6, 10e-6])
def test_across_exponent_matches_the_numpy_one(diameter):
    delta = np.array([4e-3, 8e-3, 20e-3])
    Delta = np.array([20e-3, 40e-3, 60e-3])
    got = np.asarray(pgse_exponent_across_jax(0.05, delta, Delta, diameter, 1.7e-9))
    expected = np.array([C4()._pgse_exponent_across(np.array([0.05]), np.array([d]), np.array([D_]), diameter)[0]
                         for d, D_ in zip(delta, Delta)])
    assert_allclose(got, expected, rtol=1e-7)   # -log of a signal 1e-7 from 1 keeps 9 digits


def _model_and_scheme(b):
    scheme = acquisition_scheme_from_bvalues(
        np.array([0.0, b, b, b]), np.array([[0, 0, 1.], [0, 0, 1.], [1, 0, 0.], [1, 0, 1.]]) / np.array(
            [1, 1, 1, np.sqrt(2)])[:, None], DELTA, BIG_DELTA)
    return MultiCompartmentModel([SD1WatsonDistributed([C4()])]), scheme


def _vector(mc, odi, lambda_par, diameter):
    return mc.parameters_to_parameter_vector(**{
        PREFIX + 'SD1Watson_1_mu': np.array([0.0, 0.0]), PREFIX + 'SD1Watson_1_odi': odi,
        PREFIX + 'C4CylinderGaussianPhaseApproximation_1_lambda_par': lambda_par,
        PREFIX + 'C4CylinderGaussianPhaseApproximation_1_diameter': diameter})


@pytest.mark.parametrize('b', [7e9, 42.8e9, 123.5e9])
def test_c4_watson_in_jax_equals_numpy(b):
    """The SH path (closed-form harmonics) agrees with the numpy dispersed signal; before, C4 took the 362-vertex sum
    (a 7 degree grid, coarser than the kernel at strong b)."""
    mc, scheme = _model_and_scheme(b)
    vector = _vector(mc, 0.25, 1.1e-9, 2e-6)
    expected = mc.simulate_signal(scheme, vector)
    got = np.asarray(build_mc_forward_fn(mc, scheme)(jnp.array(vector)))
    assert_allclose(got, expected, rtol=0, atol=1e-3)


def test_c4_watson_in_jax_has_finite_gradients_also_where_b_lambda_par_equals_beta():
    b, diameter = 42.8e9, 2e-6
    mc, scheme = _model_and_scheme(b)
    beta = float(C4()._pgse_exponent_across(np.array([float(scheme.gradient_strengths[1])]), np.array([DELTA]),
                                            np.array([BIG_DELTA]), diameter)[0])
    fn = build_mc_forward_fn(mc, scheme)
    for lambda_par in (beta / b, 1.1e-9, 1e-12):
        vector = jnp.array(_vector(mc, 0.25, lambda_par, diameter))
        grad = jax.grad(lambda p: jnp.sum(fn(p)))(vector)
        assert jnp.isfinite(grad).all(), lambda_par


@pytest.mark.parametrize('b', [42.8e9, 123.5e9])
def test_watson_stick_and_zeppelin_in_jax_use_the_closed_form_at_strong_b(b):
    """The jax harmonics of a stick and a zeppelin were the ten-sample fit; they are now the closed form of the numpy
    models, so the two agree to 1e-3 where the ten samples were off by 0.01 to 0.05."""
    from dmipy_fit.signal_models.cylinder_models import C1Stick
    from dmipy_fit.signal_models.gaussian_models import G2Zeppelin
    scheme = acquisition_scheme_from_bvalues(
        np.array([0.0, b, b, b]), np.array([[0, 0, 1.], [0, 0, 1.], [1, 0, 0.], [1, 0, 1.]]) / np.array(
            [1, 1, 1, np.sqrt(2)])[:, None], DELTA, BIG_DELTA)
    for model, extra in ((C1Stick(), {}), (G2Zeppelin(), {'lambda_perp': 0.2e-9})):
        mc = MultiCompartmentModel([SD1WatsonDistributed([model])])
        names = type(model).__name__
        kwargs = {PREFIX + 'SD1Watson_1_mu': np.array([0.0, 0.0]), PREFIX + 'SD1Watson_1_odi': 0.25,
                  PREFIX + names + '_1_lambda_par': 1.7e-9}
        kwargs.update({PREFIX + names + '_1_' + k: v for k, v in extra.items()})
        vector = mc.parameters_to_parameter_vector(**kwargs)
        expected = mc.simulate_signal(scheme, vector)
        got = np.asarray(build_mc_forward_fn(mc, scheme)(jnp.array(vector)))
        assert_allclose(got, expected, rtol=0, atol=1e-3, err_msg=names)
