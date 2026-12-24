"""Stick shell quadrature in float64, including poorly sampled directions.

The noise standard deviation relative to a plain mean is sqrt(N) * ||w||_2
for independent, equal-variance errors. With normalized weights it is at
least one, so even values just below one indicate a biased normalization.
The four direction sets below use 400 full-sphere stick axes to assess
orientation-dependent error. Random directions use NumPy PCG64 seed 42.
"""

from functools import lru_cache

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import erf

from dmipy_fit.core.acquisition_scheme import (
    acquisition_scheme_from_bvalues, get_sh_order_from_bval,
)
from dmipy_fit.core.spherical_mean_framework import (
    MultiCompartmentSphericalMeanModel, compute_sm_w_norms,
)
from dmipy_fit.data.saved_acquisition_schemes import (
    hcp_191841_acquisition_scheme, mgh_1010_acquisition_scheme,
    wu_minn_hcp_acquisition_scheme,
)
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.signal_models.sphere_models import S4SphereGaussianPhaseApproximation
from dmipy_fit.signal_models.tissue_response_models import (
    estimate_TR1_isotropic_tissue_response_model,
)
from dmipy_fit.utils import spherical_mean
from dmipy_fit.utils.sh_basis import real_sh_tournier


def _golden_spiral(n, half=False):
    i = np.arange(n) + 0.5
    z = 1 - (1 if half else 2) * i / n
    phi = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z**2)
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


def _unit_rows(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


@lru_cache(maxsize=None)
def _repulsion(n):
    """Minimize the Coulomb energy of directions and their antipodes."""
    rows, cols = np.triu_indices(n, 1)

    def energy(x):
        x = x.reshape(n, 3)
        lengths = np.linalg.norm(x, axis=1, keepdims=True)
        directions = x / lengths
        gradient = np.zeros_like(directions)
        value = 0.0
        for sign in (-1, 1):
            pairs = directions[rows] + sign * directions[cols]
            separation = np.linalg.norm(pairs, axis=1)
            value += np.sum(1 / separation)
            pair_gradient = -pairs / separation[:, None]**3
            np.add.at(gradient, rows, pair_gradient)
            np.add.at(gradient, cols, sign * pair_gradient)
        radial = (gradient * directions).sum(axis=1, keepdims=True) * directions
        return value, ((gradient - radial) / lengths).ravel()

    start = _golden_spiral(n, half=True).ravel()
    result = minimize(energy, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-12})
    assert result.success, result.message
    return _unit_rows(result.x.reshape(n, 3))


def _random_directions(n):
    return _unit_rows(np.random.default_rng(42).normal(size=(n, 3)))


def _stick(b, diffusivity, directions, axes):
    """Stick signal and exact angular average, with b and diffusivity in SI."""
    x = b * diffusivity
    return np.exp(-x * (directions @ axes.T)**2), np.sqrt(np.pi / x) * erf(np.sqrt(x)) / 2


def _old_mean(signal, basis):
    return (np.linalg.pinv(basis) @ signal)[0] / (2 * np.sqrt(np.pi))


def _scheme(b, directions):
    return acquisition_scheme_from_bvalues(
        np.r_[0, np.full(len(directions), b)], np.vstack(([0, 0, 0], directions)),
        delta=0.01, Delta=0.03,
    )


# Original full-sphere spiral table. The first three numeric columns after N
# are the reported old constant, old stick and plain mean. Near-singular old
# results depend strongly on the LAPACK rounding and are reproduced as such.
@pytest.mark.parametrize("b,n,old_constant,old_stick,plain,exact", [
    (1, 30, 0.9986, 0.5982, 0.5985, 0.5981),
    (2, 45, 0.9994, 2.0e9, 0.4408, 0.4410),
    (3, 64, 0.9992, -4.4e8, 0.3619, 0.3616),
    (4, 61, 0.717, 0.222, 0.3139, 0.3133),
    (6, 61, 0.472, 0.115, 0.2576, 0.2558),
    (10, 64, 0.527, 0.108, 0.2041, 0.1982),
    (10, 256, 1.0000, 0.1982, 0.1982, 0.1982),
])
def test_full_spiral_stick_table(b, n, old_constant, old_stick, plain, exact):
    directions = _golden_spiral(n)
    signal, reference = _stick(b * 1e9, 2e-9, directions, _unit_rows(np.array([0.3, 0.5, 0.8])))
    order = get_sh_order_from_bval(b * 1e9)
    basis = real_sh_tournier(order, directions)
    assert round(signal.mean(), 4) == plain
    assert round(reference, 4) == exact
    if n in (61, 256) or b == 10:
        assert abs(_old_mean(np.ones(n), basis) - old_constant) <= 5e-4
        assert abs(_old_mean(signal, basis) - old_stick) <= 5e-4

    average = spherical_mean.estimate_spherical_mean_shell(signal, directions, sh_mat=basis)
    constant = spherical_mean.estimate_spherical_mean_shell(np.ones(n), directions, order)
    assert abs(constant - 1) <= 1e-12
    assert abs(average - reference) <= 0.007
    if n == 256:
        # The plain mean happens to be closer for this axis. Preserve the
        # well-conditioned original quadrature as required.
        assert average.tobytes() == _old_mean(signal, basis).tobytes()
    else:
        assert abs(average - reference) <= 2 * abs(signal.mean() - reference)


# Each row of the direction-spread table is evaluated for all four direction sets.
@pytest.mark.parametrize("b,n", [
    (1, 30), (2, 32), (2, 60), (3, 64), (3, 90), (5, 64), (6, 60), (10, 60), (10, 128),
])
@pytest.mark.parametrize("directions_at", [
    pytest.param(_repulsion, id="repulsion"),
    pytest.param(lambda n: _golden_spiral(n, half=True), id="golden-half"),
    pytest.param(_golden_spiral, id="golden-full"),
    pytest.param(_random_directions, id="random"),
])
def test_direction_spread_table(b, n, directions_at):
    directions = directions_at(n)
    signal, reference = _stick(b * 1e9, 1.7e-9, directions, _golden_spiral(400))
    scheme = _scheme(b * 1e9, directions)
    data = np.vstack((np.ones(signal.shape[1]), signal))
    averages = np.array([
        spherical_mean.estimate_spherical_mean_multi_shell(voxel, scheme)[1]
        for voxel in data.T
    ])
    old = _old_mean(signal, scheme.shell_sh_matrices[1])
    error = np.max(np.abs(averages - reference))
    assert error <= np.max(np.abs(signal.mean(axis=0) - reference))
    if directions_at is _repulsion:
        assert error <= 0.003
    factor = np.sqrt(n) * compute_sm_w_norms(scheme)[1]
    assert 1 - 1e-12 <= factor <= 1.25
    print(f"{b=} {n=} old error={np.max(abs(old-reference)):.5g} "
          f"new error={error:.5g} new noise factor={factor:.5g}")


@pytest.mark.parametrize("removed", [5, 15, 30])
def test_repulsion_shell_after_volume_removal(removed):
    # The same removal order for all three counts, PCG64 seed 1729.
    n = 60 - removed
    indices = np.sort(np.random.default_rng(1729).permutation(60)[removed:])
    directions = _repulsion(60)[indices]
    b = 6e9
    signal, reference = _stick(b, 1.7e-9, directions, _golden_spiral(400))
    scheme = _scheme(b, directions)
    operator = scheme.shell_mean_operators[1]
    error = np.max(abs(operator.weights @ signal - reference))
    factor = np.sqrt(n) * compute_sm_w_norms(scheme)[1]
    assert error <= np.max(abs(signal.mean(axis=0) - reference))
    assert 1 - 1e-12 <= factor <= 1.25
    print(f"{removed=} order={operator.order} error={error:.5g} noise factor={factor:.5g}")


@pytest.mark.parametrize("order", range(2, 15, 2))
def test_constant_and_retained_harmonics_at_all_shell_sizes(order):
    # One case for every b-based order and every measurement count from 6 to 256.
    for n in range(6, 257):
        directions = _golden_spiral(n)
        basis = real_sh_tournier(order, directions)
        operator = spherical_mean.shell_mean_operator(basis)
        weights = operator.weights
        assert abs(weights.sum() - 1) <= 1e-12
        used = (operator.order + 1) * (operator.order + 2) // 2
        integral = np.zeros(used)
        integral[0] = 1 / (2 * np.sqrt(np.pi))
        assert_allclose(weights @ basis[:, :used], integral, atol=1e-12, rtol=0)
        assert used <= n


def test_rejects_bad_condition_even_with_enough_directions():
    scheme = _scheme(2e9, _golden_spiral(60))
    basis = scheme.shell_sh_matrices[1]
    limit = spherical_mean.MAX_SHELL_MEAN_CONDITION
    assert basis.shape == (60, 45)
    assert np.linalg.cond(basis) > limit
    assert np.linalg.cond(basis[:, :28]) <= limit
    with pytest.warns(UserWarning, match=r"shell 1 .*order 6 used, order 8 requested"):
        assert scheme.shell_mean_operators[1].order == 6


def test_undersampled_shell_warns_once_and_preserves_kernel_order():
    directions = _golden_spiral(61)
    scheme = acquisition_scheme_from_bvalues(
        np.r_[0, np.repeat([4e9, 6e9], len(directions))],
        np.vstack(([0, 0, 0], directions, directions)),
    )
    data = np.ones(scheme.number_of_measurements)
    with pytest.warns(UserWarning, match=r"Spherical mean reduced harmonic order") as caught:
        average = spherical_mean.estimate_spherical_mean_multi_shell(data, scheme)
        operator_norms = compute_sm_w_norms(scheme)
        _, response = estimate_TR1_isotropic_tissue_response_model(scheme, data)
        spherical_mean.estimate_spherical_mean_multi_shell(data, scheme)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "shell 1 (b=4e+09 s/m², 61 directions): order 6 used, order 12 requested by b" in message
    assert "shell 2 (b=6e+09 s/m², 61 directions): order 6 used, order 14 requested by b" in message
    assert_allclose(average, 1, atol=1e-12, rtol=0)
    assert_allclose(response.spherical_mean(scheme), average, atol=1e-12, rtol=0)
    for index in (1, 2):
        weights = scheme.shell_mean_operators[index].weights
        assert operator_norms[index] == np.linalg.norm(weights)
    assert scheme.shell_sh_matrices[2].shape == (61, 120)
    rh_scheme = scheme.rotational_harmonics_scheme
    assert rh_scheme.shell_sh_matrices[2].shape == (10, 120)
    stick = C1Stick(lambda_par=1.7e-9)
    kernel = stick.rotational_harmonics_representation(scheme)
    np.testing.assert_array_equal(kernel[1], rh_scheme.inverse_rh_matrix[14] @
                                  stick(rh_scheme, mu=[0, 0])[-10:])


@pytest.mark.parametrize("load_scheme", [
    wu_minn_hcp_acquisition_scheme, hcp_191841_acquisition_scheme,
    pytest.param(lambda: hcp_191841_acquisition_scheme("7T"), id="hcp-7T"),
    mgh_1010_acquisition_scheme,
])
def test_scanner_supported_shells_keep_the_same_bytes(load_scheme):
    scheme = load_scheme()
    data = np.random.default_rng(73).random(scheme.number_of_measurements)
    averages = spherical_mean.estimate_spherical_mean_multi_shell(data, scheme)
    unchanged = []
    for index, basis in scheme.shell_sh_matrices.items():
        n, terms = basis.shape
        if n >= terms and np.linalg.cond(basis) <= spherical_mean.MAX_SHELL_MEAN_CONDITION:
            shell_data = data[scheme.shell_indices == index]
            assert averages[index].tobytes() == _old_mean(shell_data, basis).tobytes()
            unchanged.append(index)
    assert unchanged


def test_sparse_sphere_and_stick_fit():
    # Independent rotations make the remaining angular integration error vary
    # across shells. The measurements still share one fixed physical stick axis.
    b = np.arange(1, 61) * 1e9
    rotations = Rotation.random(len(b), random_state=np.random.default_rng(0)).as_matrix()
    directions = (_repulsion(32) @ rotations).reshape(-1, 3)
    scheme = acquisition_scheme_from_bvalues(
        np.r_[0, np.repeat(b, 32)], np.vstack(([0, 0, 0], directions)),
        delta=0.01, Delta=0.03,
    )
    diameter, diffusivity, fraction = 8e-6, 2e-9, 0.05
    sphere = S4SphereGaussianPhaseApproximation(diameter=diameter, diffusion_constant=2e-9)
    stick = C1Stick(mu=[0.7, 1.0], lambda_par=diffusivity)
    data = fraction * sphere(scheme) + (1 - fraction) * stick(scheme)
    model = MultiCompartmentSphericalMeanModel([sphere, stick])
    fit = model.fit(scheme, data[None])
    diameter_name, diffusivity_name, fraction_name, _ = model.parameter_names
    estimate = fit.fitted_parameters
    assert_allclose(estimate[fraction_name], fraction, atol=0.01, rtol=0)
    assert_allclose(estimate[diameter_name], diameter, rtol=0.15)
    assert_allclose(estimate[diffusivity_name], diffusivity, rtol=0.03)
