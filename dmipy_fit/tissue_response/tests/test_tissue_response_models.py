from math import factorial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal, assert_array_equal, assert_raises
from scipy.special import eval_legendre

from dmipy_fit.signal_models.gaussian_models import G1Ball, G2Zeppelin
from dmipy_fit.distributions import distribute_models
from dmipy_fit.data.saved_acquisition_schemes import wu_minn_hcp_acquisition_scheme
from dmipy_fit.core.acquisition_scheme import acquisition_scheme_from_bvalues
from dmipy_fit.core.modeling_framework import (
    MultiCompartmentModel,
    MultiCompartmentSphericalMeanModel,
    MultiCompartmentSphericalHarmonicsModel)
from dmipy_fit.signal_models.tissue_response_models import (
    estimate_TR1_isotropic_tissue_response_model,
    estimate_TR2_anisotropic_tissue_response_model)
from dmipy_fit.utils.spherical_convolution import zonal_order
from dmipy_fit.utils.construct_observation_matrix import (
    construct_model_based_A_matrix)
scheme = wu_minn_hcp_acquisition_scheme()


def test_isotropic_response():
    ball = G1Ball(lambda_iso=2.5e-9)
    data = ball(scheme)
    S0_iso, iso_model = estimate_TR1_isotropic_tissue_response_model(
        scheme, np.atleast_2d(data))

    assert_array_almost_equal(
        iso_model.spherical_mean(scheme),
        ball.spherical_mean(scheme))
    assert_array_almost_equal(
        iso_model.rotational_harmonics_representation(scheme),
        ball.rotational_harmonics_representation(scheme))
    assert_array_almost_equal(
        iso_model(scheme),
        ball(scheme))


def test_anisotropic_response_rh_coef_attenuation(mu=[np.pi / 2, np.pi / 2]):
    zeppelin = G2Zeppelin(
        lambda_par=1.7e-9, lambda_perp=1e-9, mu=mu)
    data = zeppelin(scheme)
    S0_aniso, aniso_model = estimate_TR2_anisotropic_tissue_response_model(
        scheme, np.atleast_2d(data))

    assert_array_almost_equal(
        aniso_model.spherical_mean(scheme),
        zeppelin.spherical_mean(scheme), 3)
    assert_array_almost_equal(
        aniso_model.rotational_harmonics_representation(scheme),
        zeppelin.rotational_harmonics_representation(scheme), 3)
    assert_array_almost_equal(
        aniso_model(scheme, mu=mu), data, 3)


def test_anisotropic_response_rh_coef_signal(
        S0=100., mu=[np.pi / 2, np.pi / 2]):
    zeppelin = G2Zeppelin(
        lambda_par=1.7e-9, lambda_perp=1e-9, mu=mu)
    data = zeppelin(scheme) * S0
    S0_aniso, aniso_model = estimate_TR2_anisotropic_tissue_response_model(
        scheme, np.atleast_2d(data))

    assert_array_almost_equal(
        aniso_model.spherical_mean(scheme),
        zeppelin.spherical_mean(scheme), 3)
    assert_array_almost_equal(
        aniso_model.rotational_harmonics_representation(scheme),
        zeppelin.rotational_harmonics_representation(scheme), 3)
    assert_array_almost_equal(
        aniso_model(scheme, mu=mu), data / S0_aniso, 3)


@pytest.mark.parametrize("sampling, order", [("spiral", 10), ("random", 4)])
def test_anisotropic_response_uses_supported_order(sampling, order):
    if sampling == "spiral":
        i = np.arange(50) + 0.5
        z = i / len(i)
        phi = np.pi * (3 - np.sqrt(5)) * i
        r = np.sqrt(1 - z**2)
        dirs = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))
    else:
        dirs = np.random.default_rng(42).normal(size=(17, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    b = 3e9
    acquisition = acquisition_scheme_from_bvalues(
        np.r_[0., np.full(len(dirs), b)], np.vstack(([0., 0., 0.], dirs)),
    )
    d_par, d_perp = 0.85e-9, 0.8e-9
    zeppelin = G2Zeppelin(lambda_par=d_par, lambda_perp=d_perp, mu=[0., 0.])
    s0, response = estimate_TR2_anisotropic_tissue_response_model(
        acquisition, 100. * zeppelin(acquisition),
    )
    assert s0 == 100.
    coefficients = response.rotational_harmonics_representation(acquisition)[0]
    n_terms = order // 2 + 1
    assert_array_equal(coefficients[n_terms:], np.zeros(len(coefficients) - n_terms))

    degree = np.arange(0, order + 1, 2)
    basis = (eval_legendre(degree, dirs[:, 2, None]) *
             np.sqrt((2 * degree + 1) / (4 * np.pi)))
    kappa = b * (d_par - d_perp)
    signal = np.exp(-b * d_perp - kappa * dirs[:, 2]**2)
    expected, _, rank, _ = np.linalg.lstsq(basis, signal, rcond=None)
    assert rank == n_terms
    assert_allclose(coefficients[:n_terms], expected, rtol=0, atol=1e-12)
    # The first omitted power of cos² bounds the Taylor remainder pointwise.
    # Bound its projections onto the sampled and continuous harmonic bases.
    tail = np.exp(-b * d_perp) * kappa**n_terms / factorial(n_terms)
    sigma_min = np.linalg.svd(basis, compute_uv=False)[-1]
    error = tail * (np.sqrt(len(dirs)) / sigma_min + np.sqrt(4 * np.pi))
    x, weight = np.polynomial.legendre.leggauss(40)
    exact = 2 * np.pi * (weight * np.exp(-b * d_perp - kappa * x**2)) @ (
        eval_legendre(degree, x[:, None]) * np.sqrt((2 * degree + 1) / (4 * np.pi)))
    assert_allclose(coefficients[:n_terms], exact, rtol=0, atol=error + 1e-12)


@pytest.mark.parametrize("n", [1, 8])
def test_anisotropic_response_refuses_mean_only_shell(n):
    """One axis, however often it is measured, has one angle to every fibre."""
    dirs = np.tile([0., 0., 1.], (n + 1, 1))
    dirs[2::2] *= -1
    acquisition = acquisition_scheme_from_bvalues(np.r_[0., np.full(n, 3e9)], dirs)
    with pytest.raises(ValueError, match=r"shell 1 .*3e\+09.*determine the mean only"):
        estimate_TR2_anisotropic_tissue_response_model(acquisition, np.ones(n + 1))


def test_a_lowered_order_is_said_once_per_scheme():
    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(17 + 96, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    acquisition = acquisition_scheme_from_bvalues(
        np.r_[0., np.full(17, 3e9), np.full(96, 1e9)], np.vstack(([0., 0., 0.], dirs)))
    data = G2Zeppelin(lambda_par=1.7e-9, lambda_perp=0.4e-9, mu=[0., 0.])(acquisition)
    with pytest.warns(UserWarning, match="reduced harmonic order") as caught:
        estimate_TR2_anisotropic_tissue_response_model(acquisition, data)
        estimate_TR2_anisotropic_tissue_response_model(acquisition, data)
    said, = [str(w.message) for w in caught if "tissue response reduced" in str(w.message)]
    assert "b=3e+09 s/m², 17 directions): order 4 used, order 10 requested" in said
    assert "96 directions" not in said


def test_zonal_order_keeps_the_requested_order_where_the_directions_determine_it():
    """A shell of 96 random directions keeps order 10, which a full expansion of 66 terms would not support."""
    rng = np.random.default_rng(3)
    dirs = rng.normal(size=(96, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    assert zonal_order(dirs, 10) == 10
    assert zonal_order(np.eye(3), 10) == 0      # one angle to the fibre along the space diagonal
    assert zonal_order(dirs[:1], 2) == 0


def test_isotropic_convolution_kernel():
    ball = G1Ball(lambda_iso=2.5e-9)
    data = ball(scheme)
    S0_iso, iso_model = estimate_TR1_isotropic_tissue_response_model(
        scheme, np.atleast_2d(data))
    model_rh = iso_model.rotational_harmonics_representation(scheme)
    A = construct_model_based_A_matrix(scheme, model_rh, 0)
    sh_coef = 1 / (2 * np.sqrt(np.pi))
    data_pred = np.dot(A, np.r_[sh_coef])
    assert_array_almost_equal(data, data_pred)


def test_tissue_response_model_multi_compartment_models():
    ball = G1Ball(lambda_iso=2.5e-9)
    data_iso = ball(scheme)
    data_iso_sm = ball.spherical_mean(scheme)
    S0_iso, iso_model = estimate_TR1_isotropic_tissue_response_model(
        scheme, np.atleast_2d(data_iso))

    zeppelin = G2Zeppelin(
        lambda_par=1.7e-9, lambda_perp=1e-9, mu=[np.pi / 2, np.pi / 2])
    data_aniso = zeppelin(scheme)
    data_aniso_sm = zeppelin.spherical_mean(scheme)
    S0_aniso, aniso_model = estimate_TR2_anisotropic_tissue_response_model(
        scheme, np.atleast_2d(data_aniso))
    models = [iso_model, aniso_model]

    mc = MultiCompartmentModel(models)
    mc_smt = MultiCompartmentSphericalMeanModel(models)

    test_mc_data = 0.5 * data_iso + 0.5 * data_aniso
    test_mc_data_sm = 0.5 * data_iso_sm + 0.5 * data_aniso_sm
    test_data = [test_mc_data, test_mc_data_sm]

    params = {
        'partial_volume_0': [0.5],
        'partial_volume_1': [0.5],
        'TR2AnisotropicTissueResponseModel_1_mu': np.array(
            [np.pi / 2, np.pi / 2])
    }

    mc_models = [mc, mc_smt]
    for model, data in zip(mc_models, test_data):
        data_mc = model(scheme, **params)
        assert_array_almost_equal(data, data_mc, 3)

    # csd model with single models
    mc_csd = MultiCompartmentSphericalHarmonicsModel([aniso_model])
    watson_mod = distribute_models.SD1WatsonDistributed(
        [aniso_model])
    watson_params = {
        'SD1Watson_1_mu': np.array(
            [np.pi / 2, np.pi / 2]),
        'SD1Watson_1_odi': .3
    }
    data_watson = watson_mod(scheme, **watson_params)
    mc_csd_fit = mc_csd.fit(scheme, data_watson)
    assert_array_almost_equal(mc_csd_fit.predict()[0], data_watson, 2)

    # csd model with multiple models
    mc_csd = MultiCompartmentSphericalHarmonicsModel(models)
    watson_mod = distribute_models.SD1WatsonDistributed(
        [iso_model, aniso_model])
    watson_params = {
        'SD1Watson_1_mu': np.array(
            [np.pi / 2, np.pi / 2]),
        'SD1Watson_1_odi': .3,
        'partial_volume_0': 0.5
    }
    data_watson = watson_mod(scheme, **watson_params)
    mc_csd_fit = mc_csd.fit(scheme, data_watson)
    assert_array_almost_equal(mc_csd_fit.predict()[0], data_watson, 2)

    # Fit should raise ValueError when given an incompatible scheme
    # (different shells than the tissue response was estimated on).
    bvals_incompatible = np.array([0., 3000e6, 5000e6, 10000e6])
    dirs_incompatible = np.tile([0., 0., 1.], (4, 1))
    scheme_incompatible = acquisition_scheme_from_bvalues(
        bvals_incompatible, dirs_incompatible)
    assert_raises(ValueError,
                  mc_csd.fit,
                  acquisition_scheme=scheme_incompatible,
                  data=data_watson)
