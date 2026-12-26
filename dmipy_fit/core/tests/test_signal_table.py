"""Fixed-acquisition tables and their NumPy fit entry point."""
from time import perf_counter

import numpy as np
import pytest

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme, acquisition_scheme_from_gradient_strengths
from dmipy_fit.core.constants import CONSTANTS
from dmipy_fit.core.model_properties import ModelProperties
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.core.signal_table import tabulate_compartment
from dmipy_fit.signal_models.cylinder_models import C5CylinderMatrixMethod, C6MonteCarloReplayCylinder
from dmipy_fit.signal_models.gaussian_models import G1Ball


def _scheme(strengths=(0.0, 0.1, 0.2)):
    return acquisition_scheme_from_gradient_strengths(
        np.array(strengths), np.tile([0., 0., 1.], (len(strengths), 1)), 0.006, 0.04)


class _CurvedCompartment(ModelProperties):
    _model_type = "CompartmentModel"
    _required_acquisition_parameters = ()
    _parameter_ranges = {"x": (0., 1.), "y": (0., 1.)}
    _parameter_scales = {"x": 1., "y": 1.}
    _parameter_types = {"x": "normal", "y": "normal"}

    def __call__(self, scheme, *, x, y):
        return np.exp(-scheme.gradient_strengths * (x**4 + x * y + y**4))


@pytest.fixture
def curved_table():
    scheme = _scheme()
    table = tabulate_compartment(_CurvedCompartment(), scheme, axes={"x": (0., 1.)},
                                 fixed={"y": 0.4}, max_error=1e-5)
    return scheme, table


def test_wrong_acquisition_is_refused(curved_table):
    _, table = curved_table
    wrong = _scheme((0., 0.12, 0.2))
    with pytest.raises(ValueError, match="acquisition_scheme"):
        MultiCompartmentModel([table]).fit(wrong, np.ones(3), use_parallel_processing=False)


def test_coarse_grid_cannot_claim_requested_error():
    with pytest.raises(ValueError, match="max_error.*measured"):
        tabulate_compartment(_CurvedCompartment(), _scheme(), axes={"x": (0., 1.)},
                             fixed={"y": 0.4}, max_error=1e-8, max_refinements=0)


def test_reported_error_is_the_maximum_over_probes_and_measurements(curved_table):
    scheme, table = curved_table
    compartment = _CurvedCompartment()
    errors = [
        np.abs(table(scheme, x=x) - compartment(scheme, x=x, y=0.4))
        for lo, hi in zip(table.grid[0][:-1], table.grid[0][1:])
        for x in (lo + (hi - lo) / 3, (lo + hi) / 2, hi - (hi - lo) / 3)
    ]
    assert table.max_error == pytest.approx(np.max(errors), abs=4 * np.finfo(float).eps)


def test_outside_range_is_refused_by_parameter_name(curved_table):
    scheme, table = curved_table
    for value in (np.nextafter(0., -np.inf), np.nextafter(1., np.inf)):
        with pytest.raises(ValueError, match="x.*outside"):
            table(scheme, x=value)


def test_changed_fixed_value_is_refused(curved_table):
    scheme, table = curved_table
    with pytest.raises(ValueError, match="y.*fixed"):
        table(scheme, x=0.5, y=0.6)
    with pytest.raises(ValueError, match="x.*finite"):
        table(scheme)
    model = MultiCompartmentModel([table])
    name, = model.parameter_names
    changed = {name: 0.5, model.model_names[0] + "y": 0.6}
    with pytest.raises(ValueError, match="y.*fixed"):
        model(scheme, **changed)
    with pytest.raises(ValueError, match="y.*fixed"):
        model.simulate_signal(scheme, changed)


def test_two_axes_and_derivatives_at_and_between_nodes():
    scheme = _scheme()
    direct = _CurvedCompartment()
    table = tabulate_compartment(direct, scheme, axes={"x": (0., 1.), "y": (0., 1.)},
                                 fixed={}, max_error=2e-5)
    assert len(table.grid) == 2 and len(table.grid[0]) > 5
    for x, y in ((0., 1.), (0.25, 0.5), (0.314, 0.672)):
        np.testing.assert_allclose(table(scheme, x=x, y=y), direct(scheme, x=x, y=y), atol=2e-5, rtol=0)
        derivatives = table.signal_derivatives(scheme, x=x, y=y)
        for name, value in (("x", x), ("y", y)):
            h = 2e-6
            lo, hi = max(0., value - h), min(1., value + h)
            lower = {**{"x": x, "y": y}, name: lo}
            upper = {**{"x": x, "y": y}, name: hi}
            numerical = (table(scheme, **upper) - table(scheme, **lower)) / (hi - lo)
            np.testing.assert_allclose(derivatives[name], numerical, atol=2e-6, rtol=2e-6)


def test_cylinder_separable_axial_diffusivity():
    scheme = _scheme()
    cylinder = C5CylinderMatrixMethod(
        diffusion_perpendicular=CONSTANTS['water_in_axons_diffusion_constant'], n_modes=4)
    orientation = [0.65, 0.1]
    table = tabulate_compartment(cylinder, scheme, axes={"diameter": (4e-6, 8e-6)},
                                 fixed={"mu": orientation}, separable={"lambda_par": (1e-9, 3e-9)},
                                 max_error=1e-4)
    parameters = dict(diameter=6.17e-6, lambda_par=2.2e-9)
    signal = table(scheme, **parameters)
    np.testing.assert_allclose(signal, cylinder(scheme, mu=orientation, **parameters), atol=1e-4, rtol=0)
    assert table.axis_names == ("diameter",)
    difference = (table(scheme, **{**parameters, "lambda_par": 2.201e-9}) -
                  table(scheme, **{**parameters, "lambda_par": 2.199e-9})) / 2e-12
    np.testing.assert_allclose(table.signal_derivatives(scheme, **parameters)["lambda_par"], difference, rtol=2e-6)
    # The table's own axis is 4 um long, so a derivative that forgets the length is wrong by 2.5e5.
    h = 1e-10
    difference = (table(scheme, **{**parameters, "diameter": parameters["diameter"] + h}) -
                  table(scheme, **{**parameters, "diameter": parameters["diameter"] - h})) / (2 * h)
    np.testing.assert_allclose(table.signal_derivatives(scheme, **parameters)["diameter"], difference,
                               rtol=1e-5, atol=1e-5 * np.abs(difference).max())


def test_fit_uses_the_table_derivative_from_both_kinds_of_start(curved_table, monkeypatch):
    scheme, table = curved_table
    compartment = _CurvedCompartment()
    model = MultiCompartmentModel([table])
    name, = model.parameter_names
    derivative = table.signal_derivatives
    calls = []

    def record(acquisition_scheme, **parameters):
        calls.append(parameters["x"])
        return derivative(acquisition_scheme, **parameters)

    monkeypatch.setattr(table, "signal_derivatives", record)
    target = 0.63
    data = compartment(scheme, x=target, y=0.4)
    for start in (table.grid[0][2], np.mean(table.grid[0][2:4])):
        calls.clear()
        model.set_initial_guess_parameter(name, float(start))
        fit = model.fit(scheme, data, use_parallel_processing=False)
        assert calls[0] == start
        h = 1e-6
        slope = (compartment(scheme, x=target + h, y=0.4) -
                 compartment(scheme, x=target - h, y=0.4)) / (2 * h)
        budget = np.sqrt(len(data)) * 2 * table.max_error / np.linalg.norm(slope)
        assert abs(fit.fitted_parameters[name].item() - target) <= budget
        np.testing.assert_allclose(fit.predict()[0], data, atol=2 * table.max_error, rtol=0)


def test_replay_table_retains_walk_uncertainty_at_nodes(monkeypatch):
    from dmipy_fit.data import mc_replay
    from dmipy_fit.signal_models.replay_models import MonteCarloReplay
    from dmipy_fit.signal_models.tests._replay_packs import build_public_pack

    diffusivity = CONSTANTS['water_in_axons_diffusion_constant']
    diameters = (5e-6, 8e-6)
    packs = [build_public_pack("cylinder", d, diffusivity, n_walkers=240, seed=7 + i,
                              K=24, blt_temporal_K=16) for i, d in enumerate(diameters)]
    family = mc_replay.ReplayFamily("cylinder", diffusivity, diameters, packs)
    monkeypatch.setattr(mc_replay, "load_replay_family", lambda *args, **kwargs: family)
    scheme = AcquisitionScheme.from_pgse(
        [0., 1e9, 2e9], np.array([[1., 0., 0.], [1., 0., 0.], [1., 0., 0.]]), 0.008, 0.030)
    cylinder = C6MonteCarloReplayCylinder(diffusivity=diffusivity)
    table = tabulate_compartment(cylinder, scheme, axes={"diameter": diameters},
                                 fixed={"mu": [0., 0.]}, max_error=1e-4)
    assert table.node_standard_errors.shape == (len(table.grid[0]), 3)
    assert np.all(table.node_standard_errors[:, 1:] > 0)
    for d in table.grid[0]:
        np.testing.assert_allclose(table(scheme, diameter=d), cylinder(scheme, diameter=d, mu=[0., 0.]),
                                   atol=8 * np.finfo(float).eps, rtol=0)
    np.testing.assert_allclose(
        table.node_standard_errors[len(table.grid[0]) // 2],
        np.mean(table.node_standard_errors[[0, -1]], axis=0), rtol=2e-14)

    from dmipy_fit.optimizers.amico import AMICOConfig

    replay_model = MultiCompartmentModel([table])
    config = AMICOConfig((tuple({"diameter": d} for d in diameters),),
                         l2=0, l1=0, direction=None, l1_compartments=())
    responses = np.column_stack([table(scheme, diameter=d) for d in diameters])
    truth = np.array([0.3, 0.7])
    result = replay_model.fit(scheme, responses @ truth, solver="amico", amico=config)
    tol = 32 * np.finfo(float).eps * np.linalg.cond(responses)
    np.testing.assert_allclose(result.weights[0], truth, rtol=0, atol=tol)

    model = MonteCarloReplay(packs[0])
    expected = packs[0].replay(scheme.sequence, orientation=(0., 0., 1.), tol=None)
    signal, se = model.signal_with_standard_error(scheme, mu=[0., 0.])
    np.testing.assert_array_equal(signal, model(scheme, mu=[0., 0.]))
    np.testing.assert_array_equal(se, expected.se)


@pytest.mark.slow
def test_axcaliber_type_cylinder_and_ball():
    # AxCaliber-type perpendicular PGSE, with 8 separations and 16 strengths.
    # Assaf et al. (2008), doi:10.1002/mrm.21577, use perpendicular encoding
    # at several diffusion times to distinguish restricted and hindered water.
    strengths = np.tile(np.linspace(0.0, 0.28, 16), 8)
    separations = np.repeat(np.linspace(0.012, 0.075, 8), 16)
    scheme = acquisition_scheme_from_gradient_strengths(
        strengths, np.tile([1., 0., 0.], (128, 1)), 0.006, separations, b0_threshold=0.)
    diffusivity = CONSTANTS['water_in_axons_diffusion_constant']
    cylinder = C5CylinderMatrixMethod(diffusion_perpendicular=diffusivity, n_modes=6)
    ball = G1Ball()
    fixed = {"mu": [0., 0.], "lambda_par": diffusivity}
    diameter_range = (1e-6, 11e-6)
    error = 1e-4
    direct = MultiCompartmentModel([cylinder, ball])
    diameter_name = next(name for name in direct.parameter_names if name.endswith("_diameter"))
    direct.parameter_ranges[diameter_name] = tuple(x / direct.parameter_scales[diameter_name] for x in diameter_range)
    fraction_name = direct.partial_volume_names[0]
    ball_diffusivity = 1e-9

    def prepare(model):
        for suffix, value in (("_mu", fixed["mu"]), ("_lambda_par", fixed["lambda_par"]),
                              ("_lambda_iso", ball_diffusivity)):
            name = next((name for name in model.parameter_names if name.endswith(suffix)), None)
            if name is not None:
                model.set_fixed_parameter(name, value)

    prepare(direct)
    ball_signal = ball(scheme, lambda_iso=ball_diffusivity)
    diameter = np.linspace(*diameter_range, 11)
    cylinder_signals = np.array([cylinder(scheme, diameter=d, **fixed) for d in diameter])
    default_cylinder = C5CylinderMatrixMethod(diffusion_perpendicular=diffusivity)
    check_indices = (0, len(diameter) // 2, len(diameter) - 1)
    before = perf_counter()
    default_signals = np.array([default_cylinder(scheme, diameter=diameter[i], **fixed) for i in check_indices])
    default_time = (perf_counter() - before) / len(check_indices)
    mode_error = np.max(np.abs(default_signals - cylinder_signals[list(check_indices)]))
    assert mode_error < error
    print(f"Default-mode forward: {default_time:.3f} s, checked mode difference {mode_error:.6g}.", flush=True)
    y = 0.6 * cylinder_signals + 0.4 * ball_signal
    started = perf_counter()
    table = tabulate_compartment(cylinder, scheme, axes={"diameter": diameter_range}, fixed=fixed, max_error=error)
    build_time = perf_counter() - started
    assert 0 < table.max_error <= error
    print(f"Table: {build_time:.3f} s once, {len(table.grid[0])} nodes, error {table.max_error:.6g}.", flush=True)

    tabulated = MultiCompartmentModel([table, ball])
    prepare(tabulated)
    # Both starts are far from some targets, and some targets are themselves nodes.
    starts = (table.grid[0][len(table.grid[0]) // 2], np.mean(table.grid[0][1:3]))
    results = []
    for model, start in ((direct, starts[0]), (tabulated, starts[0]), (tabulated, starts[1])):
        model.set_initial_guess_parameter(diameter_name, float(start))
        # Supply the fraction start to keep brute2fine's coarse grid out of the
        # comparison. It is still an optimized linear mixture coefficient.
        model.set_initial_guess_parameter(fraction_name, 0.5)
        model.set_initial_guess_parameter(model.partial_volume_names[1], 0.5)
        before = perf_counter()
        fit = model.fit(scheme, y, use_parallel_processing=False)
        elapsed = (perf_counter() - before) / len(y)
        results.append((fit, elapsed))
        print(f"{model.models[0].__class__.__name__}: {elapsed:.6f} s/voxel from {start * 1e6:g} um.",
              flush=True)

    direct_fit = results[0][0].fitted_parameters[diameter_name]
    np.testing.assert_allclose(direct_fit, diameter, atol=5e-10, rtol=0)
    # Convert the signal-error budget into a diameter budget via the local
    # sensitivity orthogonal to the free fraction direction.
    budget = []
    for d, signal in zip(direct_fit, cylinder_signals):
        h = 1e-8
        slope = (cylinder(scheme, diameter=d + h, **fixed) -
                 cylinder(scheme, diameter=d - h, **fixed)) / (2 * h)
        contrast = signal - ball_signal
        projected = slope - contrast * (slope @ contrast) / (contrast @ contrast)
        budget.append(np.sqrt(scheme.number_of_measurements) * 2 * error / np.linalg.norm(0.6 * projected))
    for fit, _ in results[1:]:
        assert fit.tabulation_errors == {tabulated.model_names[0].rstrip("_"): table.max_error}
        fitted_d = fit.fitted_parameters[diameter_name]
        fitted_f = fit.fitted_parameters[fraction_name]
        # At a global optimum the table residual cannot exceed the error at
        # the true diameter. Re-evaluating the fitted signal directly adds
        # at most one more table error, each weighted by the cylinder fraction.
        for d, f, target in zip(fitted_d, fitted_f, y):
            direct_at_fit = f * cylinder(scheme, diameter=d, **fixed) + (1 - f) * ball_signal
            assert np.linalg.norm(direct_at_fit - target) <= np.sqrt(scheme.number_of_measurements) * error * (0.6 + f)
        distance = np.abs(fitted_d - direct_fit)
        assert np.all(distance <= budget)
        print(f"Largest diameter difference from direct fit: {np.max(distance) * 1e6:.6f} um.", flush=True)
