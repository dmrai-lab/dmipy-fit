"""Float64 references for the AMICO fitting path."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest
from scipy.optimize import nnls

from dmipy_fit.core.acquisition_scheme import (
    acquisition_scheme_from_bvalues, acquisition_scheme_from_gradient_strengths,
)
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.custom_optimizers.amico_presets import active_ax_amico, noddi_amico
from dmipy_fit.optimizers.amico import AMICOConfig
from dmipy_fit.signal_models.cylinder_models import C1Stick, C4CylinderGaussianPhaseApproximation
from dmipy_fit.signal_models.gaussian_models import G1Ball
from dmipy_fit.utils.utils import unitsphere2cart_1d


def _directions():
    rng = np.random.default_rng(746)
    directions = rng.normal(size=(24, 3))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def _ball_problem():
    b = np.linspace(0, 3e9, 20)
    scheme = acquisition_scheme_from_bvalues(b, np.tile((1., 0, 0), (b.size, 1)))
    diffusivities = np.array([0.3e-9, 1.1e-9, 2.8e-9])
    model = MultiCompartmentModel([G1Ball(), G1Ball()])
    grid = (tuple({"lambda_iso": d} for d in diffusivities[:2]),
            ({"lambda_iso": diffusivities[2]},))
    config = AMICOConfig(grid, l2=0, l1=0, direction=None, l1_compartments=(0,))
    return model, scheme, config, np.exp(-b[:, None] * diffusivities)


def _cvxpy_fit(matrix, signal, l2, costs):
    cp = pytest.importorskip("cvxpy", reason="cvxpy is the independent AMICO test oracle")
    x = cp.Variable(matrix.shape[1], nonneg=True)
    objective = 0.5 * cp.sum_squares(matrix @ x - signal) + l2 / 2 * cp.sum_squares(x) + costs @ x
    problem = cp.Problem(cp.Minimize(objective))
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    assert problem.status == cp.OPTIMAL
    return x.value


def test_unregularized_recovers_dictionary_columns_and_matches_nnls():
    model, scheme, config, matrix = _ball_problem()
    true = np.array([0.15, 0.6, 0.25])
    signals = np.stack((2 * (matrix @ true), 3 * matrix[:, 0], np.full(len(matrix), np.nan)))
    fit = model.fit(scheme, signals, solver="amico", amico=config, mask=[True, True, False])
    # Full rank with mild conditioning: let epsilon amplify by cond(A), plus
    # allowance for solver and forward evaluation rounding.
    tol = 32 * np.finfo(float).eps * np.linalg.cond(matrix)
    np.testing.assert_allclose(fit.weights[0], true, atol=tol, rtol=0)
    np.testing.assert_allclose(fit.weights[0], nnls(matrix, signals[0] / 2)[0], atol=tol, rtol=0)
    np.testing.assert_allclose(fit.weights[1], [1, 0, 0], atol=tol, rtol=0)
    np.testing.assert_allclose(fit.predict()[:2], signals[:2], atol=tol, rtol=0)
    name = model.model_names[0] + "lambda_iso"
    assert fit.fitted_parameters[name][0] == pytest.approx((0.15 * 0.3e-9 + 0.6 * 1.1e-9) / 0.75)
    assert np.isnan(fit.fitted_parameters[model.model_names[1] + "lambda_iso"][1])
    assert np.isnan(fit.weights[2]).all()
    assert fit.grid == config.grid


@pytest.mark.parametrize("l2", [0.023, 0])
def test_penalized_fit_satisfies_kkt_and_cvxpy(l2):
    model, scheme, config, matrix = _ball_problem()
    y = matrix @ [0.3, 0.03, 0.67]
    kkt_tol = 1e-8
    fit = model.fit(scheme, y, solver="amico",
                    amico=replace(config, l2=l2, l1=0.032, optimality_tolerance=kkt_tol))
    x = fit.weights[0]
    costs = np.array([0.032, 0.032, 0.])
    gradient = matrix.T @ (matrix @ x - y) + l2 * x + costs
    assert np.all(x >= 0)
    assert np.max(np.abs(np.where(x > 0, gradient, np.minimum(gradient, 0)))) <= kkt_tol
    expected = _cvxpy_fit(matrix, y, l2, costs)
    # Convert the stated KKT tolerance through strong convexity on this
    # full-column-rank example, allowing for both independent solves.
    curvature = np.linalg.svd(matrix, compute_uv=False)[-1] ** 2 + l2
    np.testing.assert_allclose(x, expected, rtol=0, atol=2 * np.sqrt(len(x)) * kkt_tol / curvature)


def test_dti_uses_the_largest_eigenvector():
    directions = _directions()
    b = np.repeat([0., 8e8, 1.5e9], len(directions))
    scheme = acquisition_scheme_from_bvalues(b, np.tile(directions, (3, 1)))
    stick = C1Stick()
    model = MultiCompartmentModel([stick])
    config = AMICOConfig((({"lambda_par": 1.7e-9},),), l2=0, l1=0,
                         direction="dti", l1_compartments=())
    direction = np.array([0.91, -0.5])
    signal = stick(scheme, mu=direction, lambda_par=1.7e-9)
    fit = model.fit(scheme, signal, solver="amico", amico=config)
    tol = 32 * np.finfo(float).eps
    alignment = unitsphere2cart_1d(fit.direction[0]) @ unitsphere2cart_1d(direction)
    assert abs(alignment) == pytest.approx(1, abs=tol, rel=0)
    np.testing.assert_allclose(fit.predict()[0], signal, atol=tol, rtol=0)


def test_staged_noddi_leaves_isotropic_weight_unpenalized():
    directions = _directions()
    scheme = acquisition_scheme_from_bvalues(
        np.repeat([0., 7e8, 2e9], len(directions)), np.tile(directions, (3, 1)),
        delta=0.0277, Delta=0.0322,
    )
    direction = (0.4, 0.6)
    # At zero the exact OD limit is 1. The model's reported OD must be
    # transformed after averaging kappa, as in Eq. (14) followed by Eq. (10).
    concentrations = [0., 4., 10.]
    fractions = [0.25, 0.8]
    threshold = 1e-8
    model, config = noddi_amico(intracellular_fractions=fractions, kappas=concentrations,
                               direction=direction, support_threshold=threshold)
    bundle, ball = model.models
    tissue = np.column_stack([
        bundle(scheme, partial_volume_0=f, SD1Watson_1_mu=direction,
               SD1Watson_1_odi=2 / np.pi * np.arctan2(1, kappa))
        for f in fractions for kappa in concentrations
    ])
    iso = ball(scheme, lambda_iso=3e-9)
    matrix = np.column_stack((tissue, iso))
    y = matrix @ [0., 0.2, 0., 0., 0., 0.55, 0.25]
    fit = model.fit(scheme, y, solver="amico", amico=config)
    initial = nnls(matrix, y)[0]
    residual = y - iso * initial[-1]
    chosen = _cvxpy_fit(tissue, residual, 0.001, np.full(tissue.shape[1], 0.5)) > threshold
    expected = np.zeros(len(initial))
    expected[-1] = initial[-1]
    expected[np.flatnonzero(chosen)] = nnls(tissue[:, chosen], residual)[0]
    tol = 64 * np.finfo(float).eps * np.linalg.cond(matrix)
    np.testing.assert_allclose(fit.weights[0], expected, atol=tol, rtol=0)
    assert fit.indices["nu_iso"][0] == pytest.approx(0.25, abs=tol, rel=0)
    kappa = np.average(np.tile(concentrations, len(fractions)), weights=expected[:-1])
    assert fit.indices["kappa"][0] == pytest.approx(kappa, abs=tol, rel=0)
    assert fit.indices["odi"][0] == pytest.approx(2 / np.pi * np.arctan2(1, kappa), abs=tol, rel=0)


@pytest.fixture
def diameter_experiment():
    directions = _directions()
    scheme = acquisition_scheme_from_gradient_strengths(
        np.repeat([0., 0.06, 0.11, 0.14, 0.14], len(directions)),
        np.tile(directions, (5, 1)),
        np.repeat([0.0102, 0.0102, 0.0102, 0.0076, 0.0177], len(directions)),
        np.repeat([0.0167, 0.0167, 0.0167, 0.0459, 0.0358], len(directions)),
    )
    direction = (0.5, 0.25)
    cylinder = C4CylinderGaussianPhaseApproximation(diffusion_perpendicular=0.6e-9)
    # Example grids within p. 34's bounds. The paper does not print the nodes.
    coarse_radii = np.array([0.01, 1.5, 3, 4.5, 6, 8, 10]) * 1e-6
    fine_radii = np.linspace(0.01, 10, 22) * 1e-6
    hindered = np.linspace(0.06, 0.42, 7) * 1e-9
    coarse_model, coarse = active_ax_amico(cylinder=cylinder, radii=coarse_radii,
                                          hindered_diffusivities=hindered, direction=direction)
    model, fine = active_ax_amico(cylinder=cylinder, radii=fine_radii,
                                  hindered_diffusivities=hindered, direction=direction)
    p_cyl, p_zep, p_ball = model.model_names
    truth = np.array([1.5, 3.5, 5.5, 7.5, 10.5])
    parameters = {
        p_cyl + "diameter": truth * 1e-6, p_cyl + "lambda_par": 0.6e-9, p_cyl + "mu": direction,
        p_zep + "lambda_par": 0.6e-9, p_zep + "lambda_perp": 0.22e-9, p_zep + "mu": direction,
        p_ball + "lambda_iso": 2e-9,
        **dict(zip(model.partial_volume_names, (0.55, 0.35, 0.10))),
    }
    # Simulation evaluates each voxel's own continuous diameter.
    signals = np.stack([model(scheme, **{**parameters, p_cyl + "diameter": d * 1e-6}) for d in truth])
    return scheme, coarse_model, coarse, model, fine, parameters, truth, signals


def test_diameter_bias_against_same_nonlinear_model(diameter_experiment):
    scheme, coarse_model, coarse, model, fine, physical, truth, signals = diameter_experiment
    # Hold the acquisition, signals and both grids fixed while reducing the
    # paper's ridge weight. Eq. (7) uses the same weighted index for every fit.
    for l2 in (fine.l2, 1e-3, 1e-6, 0.0):
        for grid_model, config in ((coarse_model, coarse), (model, fine)):
            fit = grid_model.fit(scheme, signals, solver="amico", amico=replace(config, l2=l2))
            diameters = np.array([row["diameter"] for row in config.grid[0]])
            cylinder_weights = fit.weights[:, :len(diameters)]
            normalized = cylinder_weights / cylinder_weights.sum(axis=1, keepdims=True)
            estimate = fit.indices["diameter"]
            np.testing.assert_allclose(estimate, normalized @ diameters, rtol=8 * np.finfo(float).eps)
            assert np.all((estimate >= min(diameters)) & (estimate <= max(diameters)))
            # Inverse concentration equals the number of radii for uniform
            # cylinder weights and equals one for a single occupied radius.
            effective_radii = 1 / np.sum(normalized**2, axis=1)
            rms_residual = np.sqrt(np.mean((fit.predict() - signals)**2, axis=1))
            print(f"\nλ={l2:g}, {len(diameters)} radii: signed error (µm), effective radii, RMS residual")
            for row in zip(truth, estimate * 1e6 - truth, effective_radii, rms_residual):
                print(" ".join(f"{value:+.8g}" for value in row))
    diameter = model.model_names[0] + "diameter"
    free = {diameter, model.model_names[1] + "lambda_perp", *model.partial_volume_names}
    for name in physical.keys() - free:
        model.set_fixed_parameter(name, physical[name])
    nonlinear = model.fit(scheme, signals, solver="brute2fine")
    nonlinear_estimate = nonlinear.fitted_parameters[diameter]
    bias = nonlinear_estimate * 1e6 - truth
    print("\nNonlinear signed diameter error in µm. Rows are truth and error.")
    for diameter_um, error in zip(truth, bias):
        print(f"{diameter_um:+.6f} {error:+.6f}")
    # The noiseless reference is continuous and locally identifiable. Bound
    # nonlinear recovery by 0.05 µm, well below either tested grid spacing.
    np.testing.assert_allclose(bias, 0, atol=0.05, rtol=0)


def test_time_per_voxel_for_10000_voxels(diameter_experiment):
    scheme, _, _, model, fine, _, _, signals = diameter_experiment
    # Use a varying population of neighboring signals, all at the fixed
    # preset direction, so the benchmark includes one dictionary build.
    fraction = np.linspace(0, 1, 10_000)[:, None]
    data = fraction * signals[1] + (1 - fraction) * signals[3]
    start = perf_counter()
    fit = model.fit(scheme, data, solver="amico", amico=fine)
    elapsed = perf_counter() - start
    assert fit.weights.shape == (10_000, 30)
    assert np.isfinite(fit.indices["diameter"]).all()
    print(f"\nAMICO ActiveAx fixed direction, 10,000 voxels: {elapsed:.6f} s ({elapsed / len(data):.9f} s/voxel)")
