"""The harmonic order of a Watson- or Bingham-dispersed signal on a pulsed-gradient scheme follows a stated truncation
bound (``sh_tolerance``, 1e-4 of S0), not the shell's b alone, and a request the ceiling (48) cannot meet is warned about
by name, once. Held against plain quadrature over the sphere written in the tests.
"""
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline

from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed
from dmipy_fit.signal_models import cylinder_models as cm
from dmipy_fit.signal_models.tests.test_c4_dispersion_closed_form import (
    BVALUES, GRADIENTS, LAMBDA, _dispersed_reference, _scheme, _watson_log_weight, _watson_signal)
from dmipy_fit.signal_models.tests.test_rh_quadrature import _angles_scheme

TOLERANCE = 1e-4


def _odi_of_kappa(kappa):
    return 2.0 / np.pi * np.arctan(1.0 / kappa)


@pytest.mark.parametrize('b', [43e9, 60e9, 120e9])
def test_a_stick_along_a_narrow_bundle_is_within_the_tolerance_of_zero(b):
    """Watson concentration 16: the signal along the bundle was -0.003 for 0 from b 43 on (order 14 and the sampled
    ODF); it is the integral of the stick's kernel over the density to the tolerance (the ringing of the truncation
    is what is left of it, -3e-5 at most, not -3e-3)."""
    scheme = _scheme([b], [GRADIENTS['along']])
    odi = _odi_of_kappa(16.0)
    E = SD1WatsonDistributed([cm.C1Stick()])(
        scheme, SD1Watson_1_mu=[0., 0.], SD1Watson_1_odi=odi, C1Stick_1_lambda_par=1.7e-9)[1]
    t, w = leggauss(2000)
    weight = w * np.exp(16.0 * (t ** 2 - 1.0))
    expected = np.sum(weight * np.exp(-b * 1.7e-9 * t ** 2)) / np.sum(weight)
    assert E >= -TOLERANCE
    assert E == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize('odi', [0.02, 0.1, 0.5])
@pytest.mark.parametrize('diameter', [1e-6, 10e-6])
def test_c4_watson_matches_the_quadrature_up_to_b150_for_every_spread(odi, diameter):
    """ODI 0.02 to 0.5, radii 0.5 to 5 um, b 6.8 to 150 ms/um2, along / across / at 45 degrees: within 1e-4 of S0."""
    E = _watson_signal(BVALUES, odi, diameter)
    reference = np.array([[_dispersed_reference(b, diameter, LAMBDA, g, _watson_log_weight(odi))
                           for g in GRADIENTS.values()] for b in BVALUES])
    np.testing.assert_allclose(E, reference, rtol=0, atol=TOLERANCE)


def _kernel_spline(model, b, **parameters):
    """The undispersed model's signal as a function of the cosine between axis and gradient (a spline through 600
    angles of the model itself)."""
    c = np.r_[-1.0, -np.cos(np.linspace(np.pi, 0.0, 601)[1:-1]), 1.0]
    c = np.unique(np.clip(c, -1.0, 1.0))
    E = model(_angles_scheme(b, np.clip(c, -0.99999999, 0.99999999)), mu=[0., 0.], **parameters)[1:]
    return CubicSpline(c, E)


@pytest.mark.parametrize('name, model_class, diameter, odi, b', [
    ('C2', cm.C2CylinderStejskalTannerApproximation, 4e-6, 0.1, 42.8e9),
    ('C2', cm.C2CylinderStejskalTannerApproximation, 1e-6, 0.05, 123.5e9),
    ('C3', cm.C3CylinderCallaghanApproximation, 4e-6, 0.1, 42.8e9)])
def test_cylinders_without_a_closed_form_match_the_quadrature(name, model_class, diameter, odi, b):
    """C2 and C3 take the Gauss-Legendre harmonics and the bound-driven order; against the model's own signal
    integrated over the density, gradient across the bundle."""
    parameters = dict(lambda_par=1.7e-9, diameter=diameter)
    spline = _kernel_spline(model_class(), b, **parameters)
    t, w = leggauss(1500)
    phi = (np.arange(720) + 0.5) * 2.0 * np.pi / 720
    kappa = 1.0 / np.tan(odi * np.pi / 2.0)
    n_z = np.repeat(t[:, None], len(phi), axis=1)
    c = np.sqrt(1 - n_z ** 2) * np.cos(phi)[None, :]            # gradient along x
    weight = (w * np.exp(kappa * (t ** 2 - 1.0)))[:, None] * np.ones(len(phi))
    expected = np.sum(weight * spline(c)) / np.sum(weight)
    scheme = _scheme([b], [GRADIENTS['across']])
    E = SD1WatsonDistributed([model_class()])(
        scheme, SD1Watson_1_mu=[0., 0.], SD1Watson_1_odi=odi,
        **{name_ + '_1_' + k: v for name_, (k, v) in zip([model_class.__name__] * 2, parameters.items())})[1]
    assert E == pytest.approx(expected, abs=TOLERANCE)


def test_a_kernel_the_ceiling_cannot_carry_is_refused_by_name_with_the_b_it_holds_up_to():
    """A stick of 3 um2/ms at b 150 ms/um2 (kernel 0.05 rad wide) in a bundle of concentration 320 (outside the declared
    range): no order up to the ceiling meets 1e-4. The ceiling's order is taken, no exception, and ONE warning names the
    model, the compartment, the shell's b and the bound left."""
    scheme = _scheme([2e9, 150e9], [GRADIENTS['across']])
    model = SD1WatsonDistributed([cm.C1Stick()])
    with pytest.warns(UserWarning) as record:
        E = model(scheme, SD1Watson_1_mu=[0., 0.], SD1Watson_1_odi=_odi_of_kappa(320.0), C1Stick_1_lambda_par=3e-9)
        model(scheme, SD1Watson_1_mu=[0., 0.], SD1Watson_1_odi=_odi_of_kappa(320.0), C1Stick_1_lambda_par=3e-9)
    assert len(record) == 1
    message = str(record[0].message)
    assert 'SD1WatsonDistributed' in message and "'C1Stick_1_'" in message
    assert 'sh_tolerance=0.0001' in message and 'b = 1.5e+11' in message and 'harmonic order 48' in message
    assert np.all(np.isfinite(E)) and np.all((E >= 0.0) & (E <= 1.0))
    # what is still refused, at construction and by name: a tolerance below what the bound can resolve
    with pytest.raises(ValueError, match='below'):
        SD1WatsonDistributed([cm.C1Stick()], sh_tolerance=1e-9)


def test_a_fixed_l_max_that_cannot_meet_the_tolerance_is_refused():
    """The order the user chose is taken and warned about (once), never an exception."""
    scheme = _scheme([60e9], [GRADIENTS['across']])
    model = SD1WatsonDistributed([cm.C1Stick()], l_max=8)
    with pytest.warns(UserWarning, match='harmonic order 8 leaves a truncation bound of') as record:
        model(scheme, SD1Watson_1_mu=[0., 0.], SD1Watson_1_odi=0.02, C1Stick_1_lambda_par=1.7e-9)
    assert len(record) == 1 and 'l_max=8 was chosen' in str(record[0].message)
    with pytest.raises(ValueError, match='even'):          # an odd l_max is refused at construction
        SD1WatsonDistributed([cm.C1Stick()], l_max=7)


def test_the_order_is_the_shells_own_where_the_bound_allows_it():
    """Clinical weighting: the order stays what the shell's b gave, so the cost does not move."""
    scheme = _scheme([1e9], [GRADIENTS['across']])
    model = SD1WatsonDistributed([cm.C1Stick()])
    orders = model._pgse_shell_orders(
        scheme, [('stick', cm.C1Stick().rotational_harmonics_representation(scheme, lambda_par=1.7e-9, sh_order=20))],
        {'mu': [0., 0.], 'odi': 0.5}, {s: int(scheme.shell_sh_orders[s]) for s in scheme.unique_dwi_indices},
        top=20, final=False)
    assert orders == {s: int(scheme.shell_sh_orders[s]) for s in scheme.unique_dwi_indices}
