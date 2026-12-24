"""Stick shell quadrature in float64, including poorly sampled directions.

The noise standard deviation relative to a plain mean is sqrt(N) * ||w||_2
for independent, equal-variance errors. With normalized weights it is at
least one, so even values just below one indicate a biased normalization.
The four direction sets below use 400 full-sphere stick axes to assess
orientation-dependent error. Random directions use NumPy PCG64 seed 42.
"""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import erf, eval_legendre

from dmipy_fit.core.acquisition_scheme import (
    acquisition_scheme_from_bvalues, get_sh_order_from_bval,
)
from dmipy_fit.core.spherical_mean_framework import (
    MultiCompartmentSphericalMeanModel, compute_sm_w_norms,
)
from dmipy_fit.data.saved_acquisition_schemes import (
    DATA_PATH, hcp_191841_acquisition_scheme, mgh_1010_acquisition_scheme,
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
def _repulsion(n, ftol=1e-12):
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
    result = minimize(energy, start, jac=True, method="L-BFGS-B", options={"ftol": ftol})
    assert result.success, result.message
    return _unit_rows(result.x.reshape(n, 3))


def _random_directions(n):
    return _unit_rows(np.random.default_rng(42).normal(size=(n, 3)))


def _stick(b, diffusivity, directions, axes):
    """Stick signal and exact angular average, with b and diffusivity in SI."""
    x = b * diffusivity
    return np.exp(-x * (directions @ axes.T)**2), np.sqrt(np.pi / x) * erf(np.sqrt(x)) / 2


def _old_mean(signal, basis):
    return np.dot(np.linalg.pinv(basis), signal)[0] / (2 * np.sqrt(np.pi))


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
    print(f"{b=} {n=} constant={_old_mean(np.ones(n), basis):.6g}->{constant:.6g} "
          f"stick={_old_mean(signal, basis):.6g}->{average:.6g} "
          f"plain={signal.mean():.6g} exact={reference:.6g}")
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
    basis = scheme.shell_sh_matrices[1]
    averages = spherical_mean.estimate_spherical_mean_shell(signal, directions, sh_mat=basis)
    old = _old_mean(signal, basis)
    error = np.max(np.abs(averages - reference))
    assert error <= np.max(np.abs(signal.mean(axis=0) - reference))
    if directions_at is _repulsion:
        assert error <= 0.003
    factor = np.sqrt(n) * compute_sm_w_norms(scheme)[1]
    assert 1 - 1e-12 <= factor <= 1.25
    old_factor = np.sqrt(n) * np.linalg.norm(np.linalg.pinv(basis)[0])
    old_factor /= 2 * np.sqrt(np.pi)
    print(f"{b=} {n=} error={np.max(abs(old-reference)):.5g}->{error:.5g} "
          f"noise={old_factor:.5g}->{factor:.5g}")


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


@pytest.mark.filterwarnings("ignore:Spherical mean reduced harmonic order")
@pytest.mark.parametrize(("b", "n", "ftol", "order", "atol"), [
    pytest.param(6e9, 30, 1e-12, 6, 0.01, id="30-at-b6000"),
    pytest.param(3e9, 64, 1e-3, 8, 0.0005, id="64-at-b3000"),
])
def test_undersampled_repulsion_stick_mean(b, n, ftol, order, atol):
    """Compare well-spread shells with the exact stick mean across fibre axes."""
    # Include a well-spread set with a looser repulsion convergence criterion
    # at b=3000 s/mm². A more converged 64-direction set can hide the old bias.
    directions = _repulsion(n, ftol)
    assert np.linalg.cond(real_sh_tournier(order, directions)) < 1.5
    scheme = _scheme(b, directions)
    signal, reference = _stick(b, 1.7e-9, directions, _golden_spiral(40))
    averages = [
        spherical_mean.estimate_spherical_mean_multi_shell(np.r_[1.0, column], scheme)[1]
        for column in signal.T
    ]
    # The higher b and lower retained order leave a larger angular
    # truncation error for the 30-direction shell.
    error = np.max(np.abs(np.asarray(averages) - reference))
    print(f"maximum absolute stick-mean error across 40 axes: {error:.6g}")
    assert error <= atol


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
    nodes, weights = np.polynomial.legendre.leggauss(64)
    expected = [
        np.sqrt(np.pi * (2 * l + 1)) * (weights @ (np.exp(-6e9 * 1.7e-9 * nodes**2)
                                                 * eval_legendre(l, nodes)))
        for l in range(0, 15, 2)
    ]
    assert_allclose(kernel[1], expected, atol=1e-12, rtol=0)


def test_repeated_axis_only_integrates_degree_zero():
    directions = np.tile([[1., 0., 0.], [-1., 0., 0.]], (16, 1))
    scheme = _scheme(6e9, directions)
    with pytest.warns(UserWarning, match=r"order 0 used, order 14 requested"):
        operator = scheme.shell_mean_operators[1]
    assert operator.order == 0
    assert_allclose(operator.weights, 1 / len(directions), atol=1e-12, rtol=0)


@pytest.mark.parametrize("load_scheme,paths,hashes", [
    (wu_minn_hcp_acquisition_scheme,
     ("gradient_tables/bvals_hcp_wu_minn.txt", "gradient_tables/bvecs_hcp_wu_minn.txt"),
     ("175270e901b270179e9f915424e0dad2c6f9dec839f57b6f338b2ef94328465d",
      "9c9e906ffcf1cf71d0d83ede7e57ce2b33bfe5a2ad2255667c59b91cc42a3234")),
    (hcp_191841_acquisition_scheme, ("hcp_191841/bvals_3T", "hcp_191841/bvecs_3T"),
     ("74be1d43c57f33d5750adc1a8c561c06de5af9f9741e53255510c7518533f917",
      "ee3431a3bf3df0b4d87d05bc9040c463e7d395b11a39fc7caa902ab34e9703aa")),
    pytest.param(
        lambda: hcp_191841_acquisition_scheme("7T"), ("hcp_191841/bvals_7T", "hcp_191841/bvecs_7T"),
        ("2d27c7f06d8963be4f16268f0d920fb2ec0b76d6aab70d0d468b21209b80d255",
         "0472d603f16728d3f90775b1b5fc5cbc55ef202058d8bc230878a5f73a9982b1"), id="hcp-7T"),
    (mgh_1010_acquisition_scheme, ("mgh_1010/bvals.txt", "mgh_1010/bvecs.txt"),
     ("f090cad7b50886038886c31e47a935813d65c7c22971026dfe2ae873e5ee652e",
      "b6ccb2eaae766d06291360ebe81291dfe3a4952c1512201b833212664179632a")),
], ids=["wu-minn", "hcp-3T", "hcp-7T", "mgh"])
def test_scanner_supported_shells_keep_the_same_bytes(load_scheme, paths, hashes):
    assert tuple(sha256((Path(DATA_PATH) / path).read_bytes()).hexdigest() for path in paths) == hashes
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
    rotations = Rotation.random(len(b), random_state=np.random.default_rng(2)).as_matrix()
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
    diameter_name, diffusivity_name, sphere_name, stick_name = model.parameter_names
    for name, start in zip(model.parameter_names, (7.5e-6, 1.9e-9, 0.06, 0.94)):
        model.set_initial_guess_parameter(name, start)
    # Check that the solver recovers the inputs from the exact per-shell signal.
    exact = fraction * sphere.spherical_mean(scheme) + (1 - fraction) * stick.spherical_mean(scheme)
    control = model.fit(scheme, exact[None]).fitted_parameters
    for name, truth in zip(model.parameter_names, (diameter, diffusivity, fraction, 1 - fraction)):
        assert_allclose(control[name], truth, rtol=1e-5, atol=0)

    fit = model.fit(scheme, data[None])
    estimate = fit.fitted_parameters
    print(f"32-direction recovery: {estimate}")
    # Finite angular sampling leaves truncation error in the high-b stick.
    assert_allclose(estimate[sphere_name], fraction, atol=0.01, rtol=0)
    assert_allclose(estimate[stick_name], 1 - fraction, atol=0.01, rtol=0)
    assert_allclose(estimate[diameter_name], diameter, rtol=0.05, atol=0)
    assert_allclose(estimate[diffusivity_name], diffusivity, rtol=0.03, atol=0)
