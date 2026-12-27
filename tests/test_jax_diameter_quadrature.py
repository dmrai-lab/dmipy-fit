"""The JAX diameter integral of the gamma- and Poisson-distributed cylinders follows the distribution.

The JAX forward evaluates, inside the compiled function, NumPy's own quadrature rule (the tables of the distribution
object: ``Nsteps`` radii between its start and end points, the density times the normalisation, the trapezoid rule). It is
held, over the whole declared ranges of the parameters (the corners, the midpoint and random points),

* to the NumPy forward (they are one rule: 1e-9),
* to the integral of the density over the radius (adaptive quadrature to 1e-10 -- the integral the 30 points of NumPy
  approximate): the bound is what is left, which is NumPy's own truncation at the 0.5 per cent tails and its 30
  points, the same in both routes (``test_numpy_is_the_worse_of_the_two_against_the_integral``),

and the gradient with respect to every parameter is held to central differences.
"""
import numpy as np
import pytest
from scipy import integrate, stats

jax = pytest.importorskip("jax")

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
from dmipy_fit.core.constants import BETA_SCALING
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.distributions import distribute_models as dm
from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
from dmipy_fit.signal_models import cylinder_models as cm

BVALUES = np.array([0.0, 1e9, 3e9, 6e9, 1e9, 3e9, 6e9])
DIRECTIONS = np.array([[1.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
VS_NUMPY = 1e-9
# NumPy's own 30 points and 0.5 per cent tails against the integral: the worst over the sets below was 2.62e-3 (gamma)
# and 2.89e-2 (Poisson); JAX and NumPy have the same error to 1e-9
VS_INTEGRAL = {"gamma": 3e-3, "poisson": 3e-2}
GRADIENT_RTOL = 1e-5
N_RANDOM = 10                      # 50 were tried when this was written; the worst cases are corners
MU = np.array([1.0, 0.5])
LAMBDA_PAR = 1.7e-9


def _scheme():
    return AcquisitionScheme.from_pgse(BVALUES, DIRECTIONS, np.array([0.01, 0.01, 0.01, 0.01, 0.016, 0.016, 0.016]),
                                       np.array([0.03, 0.03, 0.03, 0.03, 0.04, 0.04, 0.04]), TE=0.09)


class Case:
    """A distributed C3 cylinder: ``kind`` is ``gamma`` or ``poisson``."""

    def __init__(self, kind):
        self.kind = kind
        inner = [cm.C3CylinderCallaghanApproximation()]
        wrapper = dm.DD1GammaDistributed(inner) if kind == "gamma" else dm.DD2PoissonDistributed(inner)
        self.model = MultiCompartmentModel([wrapper])
        self.scheme = _scheme()
        prefix = type(wrapper).__name__ + "_1_"
        dist = "DD1Gamma_1_" if kind == "gamma" else "DD2Poisson_1_"
        self.names = ([prefix + dist + "alpha", prefix + dist + "beta"] if kind == "gamma"
                      else [prefix + dist + "mean_diameter"])
        self.fixed = {prefix + "C3CylinderCallaghanApproximation_1_mu": MU,
                      prefix + "C3CylinderCallaghanApproximation_1_lambda_par": LAMBDA_PAR}
        self.forward = jax.jit(build_mc_forward_fn(self.model, self.scheme))
        self.c3 = cm.C3CylinderCallaghanApproximation()
        self.lo = np.array([self.model.parameter_ranges[n][0] * self.model.parameter_scales[n] for n in self.names])
        self.hi = np.array([self.model.parameter_ranges[n][1] * self.model.parameter_scales[n] for n in self.names])

    def vector(self, point):
        return self.model.parameters_to_parameter_vector(**dict(zip(self.names, point)), **self.fixed)

    def points(self):
        """The midpoint, the corners and random points of the declared ranges, in this order."""
        rng = np.random.default_rng(137)
        lo, hi = self.lo, self.hi
        corners = [lo, hi] if len(lo) == 1 else [np.array([a, b]) for a in (lo[0], hi[0]) for b in (lo[1], hi[1])]
        return [0.5 * (lo + hi)] + corners + list(lo + rng.random((N_RANDOM, len(lo))) * (hi - lo))

    def shape_scale(self, point):
        return (point[0], point[1]) if self.kind == "gamma" else (point[0] / BETA_SCALING, BETA_SCALING)

    def jax_signal(self, point):
        return np.asarray(self.forward(jax.numpy.asarray(self.vector(point))))

    def numpy_signal(self, point):
        return np.asarray(self.model.simulate_signal(self.scheme, self.vector(point)))

    def integral(self, point):
        """The surface-weighted gamma density of the radius integrated against the cylinder signal, adaptively."""
        shape, scale = self.shape_scale(point)

        def weight(r):
            return stats.gamma.pdf(r, shape, scale=scale) * np.pi * r ** 2

        def weighted_signal(r):
            return weight(r) * np.asarray(self.c3(self.scheme, diameter=2 * r, mu=MU, lambda_par=LAMBDA_PAR))

        breaks = stats.gamma.ppf([1e-9, 1e-6, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-6], shape, scale=scale)
        top = 3.0 * breaks[-1]
        inner = list(breaks[1:])
        numerator = integrate.quad_vec(weighted_signal, breaks[0], top, epsabs=1e-12, epsrel=1e-12, limit=2000,
                                       points=inner)[0]
        denominator = integrate.quad(weight, breaks[0], top, epsabs=1e-14, epsrel=1e-12, limit=500, points=inner)[0]
        return numerator / denominator


@pytest.fixture(scope="module", params=["gamma", "poisson"])
def case(request):
    return Case(request.param)


def test_jax_is_numpy_over_the_declared_ranges(case):
    worst = max(np.abs(case.jax_signal(p) - case.numpy_signal(p)).max() for p in case.points())
    assert worst < VS_NUMPY, worst


def test_numpy_is_the_worse_of_the_two_against_the_integral(case):
    worst_jax = worst_numpy = 0.0
    for p in case.points():
        truth = case.integral(p)
        worst_jax = max(worst_jax, np.abs(case.jax_signal(p) - truth).max())
        worst_numpy = max(worst_numpy, np.abs(case.numpy_signal(p) - truth).max())
    print("worst against the integral: jax {:.3e} numpy {:.3e}".format(worst_jax, worst_numpy))
    assert worst_jax <= VS_INTEGRAL[case.kind]
    assert worst_jax <= worst_numpy + VS_NUMPY      # the JAX integral is no worse than the rule it states


def test_a_distribution_inside_its_range_is_never_refused_or_non_finite(case):
    for p in case.points():
        signal = case.jax_signal(p)
        assert np.all(np.isfinite(signal)), p
        assert np.all((signal >= 0.0) & (signal <= 1.0 + 1e-9)), (p, signal)


def test_gradient_with_respect_to_every_parameter_is_the_central_difference(case):
    """``jax.grad`` of a fixed linear read-out of the signal against central differences, at 5 points, every parameter
    (the two orientation angles, the parallel diffusivity and the distribution parameters)."""
    weights = jax.numpy.asarray(np.random.default_rng(5).normal(size=case.scheme.number_of_measurements))
    forward = case.forward

    def readout(vector):
        return jax.numpy.sum(weights * forward(vector))

    grad = jax.jit(jax.grad(readout))
    points = case.points()
    chosen = points[:1] + points[-4:]       # the midpoint and four of the random points
    for p in chosen:
        vector = np.asarray(case.vector(p), dtype=float)
        got = np.asarray(grad(jax.numpy.asarray(vector)))
        for i in range(len(vector)):
            step = 1e-5 * abs(vector[i]) if abs(vector[i]) > 1e-12 else 1e-6
            up, down = vector.copy(), vector.copy()
            up[i] += step
            down[i] -= step
            numeric = (float(readout(jax.numpy.asarray(up))) - float(readout(jax.numpy.asarray(down)))) / (2 * step)
            scale = max(abs(numeric), abs(got[i]))
            assert abs(got[i] - numeric) <= GRADIENT_RTOL * scale, (case.kind, i, got[i], numeric)
