"""The rotational harmonics (and the spherical mean) of the models without a closed form, by Gauss-Legendre in
cos(theta) over as many angles as the kernel's width asks, against a plain reference written here: the model's own
undispersed signal at 1500 angles, projected on the Legendre polynomials.
"""
import functools

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

from dmipy_fit.core.acquisition_scheme import acquisition_scheme_from_bvalues
from dmipy_fit.core.signal_model_properties import (
    AnisotropicSignalModelProperties, RH_MAX_B_LAMBDA, quadrature_nodes)
from dmipy_fit.signal_models import cylinder_models as cm

DELTA, BIG_DELTA = 8e-3, 40e-3
N_REFERENCE = 1500


@functools.lru_cache(maxsize=None)
def _scheme(b):
    return acquisition_scheme_from_bvalues(np.array([0.0, b]), np.array([[0, 0, 1.], [0, 0, 1.]]), DELTA, BIG_DELTA)


def _angles_scheme(b, cosines):
    """One row per cosine ``t`` between the gradient and the axis z: gradient (sin, 0, cos)."""
    n = np.stack([np.sqrt(1 - cosines ** 2), np.zeros_like(cosines), cosines], axis=1)
    return acquisition_scheme_from_bvalues(np.r_[0.0, np.full(len(cosines), b)], np.vstack([[0, 0, 1.], n]),
                                           DELTA, BIG_DELTA)


def _reference_kernel(model, b, **parameters):
    """(t, w, E): the undispersed model's signal at the Gauss-Legendre cosines of ``N_REFERENCE`` nodes."""
    t, w = leggauss(N_REFERENCE)
    E = model(_angles_scheme(b, t), mu=[0., 0.], **parameters)[1:]
    return t, w, E


def _reference_rh(model, b, n_levels, **parameters):
    t, w, E = _reference_kernel(model, b, **parameters)
    return np.array([2 * np.pi * np.sqrt((4 * m + 1) / (4 * np.pi)) * np.sum(w * eval_legendre(2 * m, t) * E)
                     for m in range(n_levels)])


MODELS = {'C2': cm.C2CylinderStejskalTannerApproximation, 'C3': cm.C3CylinderCallaghanApproximation}


@pytest.mark.parametrize('name, diameter, b', [
    ('C2', 1e-6, 3e9), ('C2', 4e-6, 20e9), ('C2', 4e-6, 60e9), ('C2', 10e-6, 150e9), ('C2', 1e-6, 150e9),
    ('C3', 2e-6, 3e9), ('C3', 4e-6, 20e9), ('C3', 4e-6, 60e9)])
def test_rotational_harmonics_match_the_reference_projection(name, diameter, b):
    """Every order the shell carries, to 1e-8 of the largest harmonic (the ten samples were off by 10 per cent)."""
    model = MODELS[name]()
    parameters = dict(lambda_par=1.7e-9, diameter=diameter)
    rh = model.rotational_harmonics_representation(_scheme(b), **parameters)[0]
    expected = _reference_rh(model, b, len(rh), **parameters)
    np.testing.assert_allclose(rh, expected, rtol=0, atol=1e-8 * np.abs(expected).max())


@pytest.mark.parametrize('name, diameter, b', [
    ('C2', 4e-6, 1e9), ('C2', 4e-6, 7e9), ('C2', 4e-6, 42.8e9), ('C2', 4e-6, 150e9),
    ('C3', 4e-6, 1e9), ('C3', 4e-6, 7e9), ('C3', 4e-6, 42.8e9)])
def test_spherical_mean_is_the_average_of_the_kernel(name, diameter, b):
    """The spherical mean reads the zeroth harmonic of the same quadrature: ``1/2 int E dt``."""
    model = MODELS[name]()
    parameters = dict(lambda_par=1.7e-9, diameter=diameter)
    mean = model.spherical_mean(_scheme(b), **parameters)[_scheme(b).unique_dwi_indices][0]
    t, w, E = _reference_kernel(model, b, **parameters)
    np.testing.assert_allclose(mean, 0.5 * np.sum(w * E), rtol=0, atol=1e-8)


def test_the_ten_samples_are_wrong_for_c2_at_strong_weighting(monkeypatch):
    """The premise: the old sampling misses the reference by more than 5 per cent of the zeroth harmonic at b 60."""
    model = cm.C2CylinderStejskalTannerApproximation()
    parameters = dict(lambda_par=1.7e-9, diameter=4e-6)
    scheme = _scheme(60e9)
    rh_scheme = scheme.rotational_harmonics_scheme
    sampled = model(rh_scheme, mu=[0., 0.], **parameters).reshape(-1, rh_scheme.Nsamples)
    old = (rh_scheme.inverse_rh_matrix[14] @ sampled[0])
    expected = _reference_rh(model, 60e9, len(old), **parameters)
    assert abs(old[0] - expected[0]) > 0.05 * abs(expected[0])


def test_the_number_of_angles_follows_the_width_and_is_never_below_ten():
    counts = [len(quadrature_nodes(b_lambda)[0]) for b_lambda in (0.0, 1.0, 3.0, 9.0, 50.0, 300.0, 700.0)]
    assert counts[0] == 10 and counts[1] == 10      # clinical weighting costs what the ten samples cost
    assert counts == sorted(counts) and counts[-1] > 60


def test_a_kernel_beyond_the_resolved_width_is_refused_by_name_with_the_b_it_holds_up_to():
    model = cm.C2CylinderStejskalTannerApproximation()
    b = 300e9
    with pytest.raises(ValueError) as excinfo:
        model.rotational_harmonics_representation(_scheme(b), lambda_par=3e-9, diameter=4e-6)
    message = str(excinfo.value)
    assert 'C2CylinderStejskalTannerApproximation' in message
    assert 'hold up to b = {:g}'.format(RH_MAX_B_LAMBDA / 3e-9) in message


def test_the_quadrature_replaces_the_samples_for_the_base_class():
    """Each model that has no harmonics of its own takes the quadrature of the base class."""
    for cls in (cm.C2CylinderStejskalTannerApproximation, cm.C3CylinderCallaghanApproximation,
                cm.C5CylinderMatrixMethod):
        assert cls.rotational_harmonics_representation is AnisotropicSignalModelProperties.rotational_harmonics_representation
