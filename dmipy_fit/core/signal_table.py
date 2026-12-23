"""Measured-error interpolation of a compartment on one fixed acquisition.

Computing slow responses once per acquisition follows AMICO [1]_, which solves a convex
problem for the weights of many such responses. Here the tabulated parameter itself is
fitted, by the nonlinear solver used without a table.

References
----------
.. [1] Daducci, A., et al. "Accelerated Microstructure Imaging via Convex Optimization
       (AMICO) from diffusion MRI data." NeuroImage 105 (2015): 32-44.
       https://doi.org/10.1016/j.neuroimage.2014.10.026
"""

from itertools import product

import numpy as np
from scipy.interpolate import make_interp_spline

from .model_properties import ModelProperties

__all__ = ["tabulate_compartment", "TabulatedCompartment"]


class _TensorSpline:
    """Tensor-product cubic spline with a shared basis for all measurements."""

    def __init__(self, axes, signals):
        self.bases = tuple(make_interp_spline(axis, np.eye(len(axis))) for axis in axes)
        self.signals = signals

    def __call__(self, point, derivative=None):
        value = self.signals
        for i, (basis, x) in enumerate(zip(self.bases, point)):
            value = np.tensordot(basis(x, nu=int(i == derivative)), value, axes=1)
        return value


def _scalar(value, name):
    if value is None or np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar")
    return value


def _bounds(bounds, name):
    lo, hi = (_scalar(x, name) for x in bounds)
    if lo >= hi:
        raise ValueError(f"{name} requires increasing bounds")
    return lo, hi


def _scaled_bounds(bounds, scale):
    lo, hi = bounds
    lower, upper = lo / scale, hi / scale
    if lower * scale < lo:
        lower = np.nextafter(lower, np.inf)
    if upper * scale > hi:
        upper = np.nextafter(upper, -np.inf)
    return lower, upper


class TabulatedCompartment(ModelProperties):
    """Fixed-acquisition compartment returned by :func:`tabulate_compartment`.

    `grid` gives the SI node coordinates in the order of `axis_names`.
    `max_error` is the maximum absolute attenuation error measured at the
    final off-node checks. `node_standard_errors`, when available, has one
    replay uncertainty per node and measurement, at the factor reference
    values. It is separate from the interpolation error.
    """

    _model_type = "CompartmentModel"
    _required_acquisition_parameters = ()

    def __init__(self, compartment, scheme, fixed, axes, factors, spline, grid,
                 max_error, node_standard_errors):
        self._compartment_name = compartment.compartment_name
        self._scheme = scheme
        self._fixed = fixed
        self._axes = axes
        self._factors = factors
        self._spline = spline
        self.axis_names = tuple(axes)
        self.grid = tuple(np.asarray(axis) for axis in grid)
        self.max_error = max_error
        self.node_standard_errors = node_standard_errors

        ranges = {**axes, **{name: bounds for name, (bounds, _) in factors.items()}}
        scales = compartment.parameter_scales
        types = compartment.parameter_types
        self._parameter_ranges = {name: _scaled_bounds(ranges[name], scales[name])
                                  for name in scales if name in ranges}
        self._parameter_scales = {name: scales[name] for name in self._parameter_ranges}
        self._parameter_types = {name: types[name] for name in self._parameter_ranges}

    @property
    def compartment_name(self):
        return self._compartment_name

    def check_acquisition(self, scheme):
        """Require the original acquisition object used to build this table."""
        if scheme is not self._scheme:
            raise ValueError("acquisition_scheme differs from the scheme used to tabulate this compartment")

    def check_fixed_parameters(self, parameters, prefix=""):
        """Check any explicitly supplied fixed value under its compartment prefix."""
        for name, fixed_value in self._fixed.items():
            qualified = prefix + name
            if qualified in parameters and not np.array_equal(parameters[qualified], fixed_value):
                raise ValueError(f"{qualified} differs from its fixed tabulation value")

    def _coordinates(self, scheme, parameters):
        self.check_acquisition(scheme)
        self.check_fixed_parameters(parameters)
        for name in parameters.keys() - self._fixed.keys() - self._parameter_ranges.keys():
            raise ValueError(f"Unknown tabulation parameter {name}")

        def checked(name, bounds):
            lo, hi = bounds
            value = _scalar(parameters.get(name), name)
            if value < lo or value > hi:
                raise ValueError(f"{name} is outside its tabulated range [{lo}, {hi}]")
            return value

        point = tuple((checked(name, (lo, hi)) - lo) / (hi - lo)
                      for name, (lo, hi) in self._axes.items())
        exponent = sum((checked(name, bounds) - bounds[0]) * slope
                       for name, (bounds, slope) in self._factors.items())
        return point, np.exp(exponent)

    def __call__(self, acquisition_scheme, **parameters):
        """Interpolate attenuation on the original scheme at scalar SI parameters."""
        point, factor = self._coordinates(acquisition_scheme, parameters)
        return self._spline(point) * factor

    def signal_derivatives(self, acquisition_scheme, **parameters):
        """Return the signal derivative per SI unit of each free parameter.

        The interpolating spline is continuously differentiable at interior
        nodes. At a range boundary the derivative is taken from inside.
        """
        point, factor = self._coordinates(acquisition_scheme, parameters)
        derivatives = {name: self._spline(point, derivative=i) * factor / (hi - lo)
                       for i, (name, (lo, hi)) in enumerate(self._axes.items())}
        if self._factors:
            signal = self._spline(point) * factor
            derivatives.update({name: signal * slope for name, (_, slope) in self._factors.items()})
        return derivatives


def tabulate_compartment(compartment, acquisition_scheme, *, axes, fixed, max_error,
                         separable=None, max_refinements=5):
    """Return a NumPy compartment with a measured interpolation error.

    Supply one or two scalar shape axes as `{parameter: (lower, upper)}` in SI,
    and every other model parameter in `fixed`. Keep the acquisition object
    unchanged and pass that same object when evaluating or fitting the table.
    Volume fractions belong to the enclosing mixture.

    `separable` optionally gives SI bounds for parameters the compartment
    declares to be exactly log-linear attenuations via `tabulation_exponents`.
    They are applied analytically. The lower bound gives the least attenuation
    and is used in direct comparisons, so the exact factors can only shrink
    the interpolation error.

    Each interval is checked at its midpoint and thirds. In two dimensions the
    checks also cross the node lines, omitting grid nodes. The maximum absolute
    difference from the direct forward across all checked points and measurements
    must be at most `max_error`. This is a sampled error estimate over the
    continuous domain. Exhausting `max_refinements` raises an error.
    """
    if not 1 <= len(axes) <= 2:
        raise ValueError("axes must name one or two scalar shape parameters")
    tolerance = _scalar(max_error, "max_error")
    if tolerance <= 0:
        raise ValueError("max_error must be positive")
    if not isinstance(max_refinements, int) or max_refinements < 0:
        raise ValueError("max_refinements must be a nonnegative integer")
    separable = {} if separable is None else dict(separable)
    names = compartment.parameter_cardinality
    specified = set(axes) | set(fixed) | set(separable)
    for name in names.keys() | specified:
        count = sum(name in group for group in (axes, fixed, separable))
        if name not in names:
            raise ValueError(f"Unknown tabulation parameter {name}")
        if count != 1:
            raise ValueError(f"{name} must be specified once in axes, fixed or separable")
    for name in axes.keys() | separable.keys():
        if names[name] != 1:
            raise ValueError(f"{name} must be scalar to vary in a table")

    axes = {name: _bounds(bounds, name) for name, bounds in axes.items()}
    fixed = {name: np.array(value, dtype=float, copy=True) for name, value in fixed.items()}
    for name, value in fixed.items():
        shape = () if names[name] == 1 else (names[name],)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} needs a finite fixed value of shape {shape}")
        value.setflags(write=False)
    n_meas = acquisition_scheme.number_of_measurements
    factors = {}
    if separable:
        exponents = compartment.tabulation_exponents(acquisition_scheme, fixed)
        for name, bounds in separable.items():
            if name not in exponents:
                raise ValueError(f"{name} has no declared separable attenuation with these fixed parameters")
            slope = np.array(exponents[name], dtype=float, copy=True)
            if slope.shape != (n_meas,) or not np.all(np.isfinite(slope) & (slope <= 0)):
                raise ValueError(f"{name} must have a finite nonpositive exponent per measurement")
            factors[name] = (_bounds(bounds, name), slope)

    references = {name: bounds[0] for name, (bounds, _) in factors.items()}
    estimate = getattr(compartment, "signal_with_standard_error", None)

    def physical(point):
        return {name: (1 - x) * lo + x * hi for x, (name, (lo, hi)) in zip(point, axes.items())}

    def signal_array(values, quantity):
        if np.iscomplexobj(values):
            raise ValueError(f"{quantity} must be real")
        values = np.array(values, dtype=float, copy=True)
        if values.shape != (n_meas,) or not np.all(np.isfinite(values)):
            raise ValueError(f"{quantity} must give a finite value per measurement")
        return values

    samples = {}
    errors = {}

    def sample(point, node=False):
        if point not in samples or (node and estimate is not None and point not in errors):
            parameters = {**fixed, **references, **physical(point)}
            if node and estimate is not None:
                values, se = estimate(acquisition_scheme, **parameters)
                errors[point] = signal_array(se, "walk standard error")
                if np.any(errors[point] < 0):
                    raise ValueError("walk standard error must be nonnegative")
            else:
                values = compartment(acquisition_scheme, **parameters)
            samples[point] = signal_array(values, "compartment forward")
        return samples[point]

    for refinement in range(max_refinements + 1):
        intervals = 4 * 2**refinement
        axis = np.linspace(0, 1, intervals + 1)
        grid = list(product(axis, repeat=len(axes)))
        grid_shape = (len(axis),) * len(axes)
        signals = np.array([sample(point, node=True) for point in grid]).reshape(*grid_shape, n_meas)
        spline = _TensorSpline((axis,) * len(axes), signals)
        probes = (np.arange(intervals)[:, None] + np.array([1 / 3, 1 / 2, 2 / 3])) / intervals
        coordinates = np.r_[axis, probes.ravel()]
        node_values = set(axis)
        achieved = max(float(np.max(np.abs(spline(point) - sample(point))))
                       for point in product(coordinates, repeat=len(axes))
                       if any(x not in node_values for x in point))
        if achieved <= tolerance:
            node_se = None if estimate is None else np.array([errors[point] for point in grid]).reshape(
                *grid_shape, n_meas)
            if node_se is not None:
                node_se.setflags(write=False)
            physical_grid = [(1 - axis) * lo + axis * hi for lo, hi in axes.values()]
            for dimension in physical_grid:
                dimension.setflags(write=False)
            return TabulatedCompartment(compartment, acquisition_scheme, fixed, axes, factors, spline,
                                        physical_grid, achieved, node_se)

    raise ValueError(f"max_error {tolerance:g} not met for {', '.join(axes)}: "
                     f"measured {achieved:g} after {max_refinements} refinements")
