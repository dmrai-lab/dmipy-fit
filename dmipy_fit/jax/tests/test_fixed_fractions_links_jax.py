"""The JAX forwards of models with fixed volume fractions, chained links, and the Karger spherical mean equal the
NumPy model's ``simulate_signal`` (float64; tolerance 1e-12 absolute on signals of order 1: the same closed forms,
evaluated in a different order)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme  # noqa: E402
from dmipy_fit.core.modeling_framework import MultiCompartmentModel, MultiCompartmentSphericalMeanModel  # noqa: E402
from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn, build_mc_sm_forward_fn  # noqa: E402
from dmipy_fit.signal_models.cylinder_models import C1Stick  # noqa: E402
from dmipy_fit.signal_models.exchange_models import X0GeneralizedKarger  # noqa: E402
from dmipy_fit.signal_models.gaussian_models import G1Ball, G2Zeppelin  # noqa: E402

K = "X0GeneralizedKarger_1_"


def scheme():
    deltas, bs = [0.020, 0.029, 0.039, 0.049], [1e9, 2.5e9, 4e9, 6e9, 7.5e9]
    b = np.r_[0.0, [bb for _ in deltas for bb in bs]]
    Dl = np.r_[deltas[0], [d for d in deltas for _ in bs]]
    return AcquisitionScheme.from_pgse(b, np.tile([1.0, 0, 0], (len(b), 1)), 0.009, Dl)


def compare(model, forward, **params):
    sch = scheme()
    v = model.parameters_to_parameter_vector(**params)
    want = np.ravel(model.simulate_signal(sch, v))
    with jax.enable_x64(True):
        got = np.asarray(forward(model, sch)(jnp.asarray(v)))
    np.testing.assert_allclose(got, want, atol=1e-12, rtol=0)
    return want


def test_fixed_fractions_and_chained_links():
    """Karger(Ball, Ball) + Ball: fractions fixed, the third Ball's D equal to the intra D, itself a fraction of D_e."""
    m = MultiCompartmentModel([X0GeneralizedKarger(G1Ball(), G1Ball()), G1Ball()])
    m.set_parameter_optimization_bounds(K + "G1Ball_2_lambda_iso", [0.0, 3e-9])
    m.set_equal_parameter(K + "G1Ball_1_lambda_iso", "G1Ball_1_lambda_iso")
    m.set_fractional_parameter(K + "G1Ball_1_lambda_iso", K + "G1Ball_2_lambda_iso")
    m.set_fixed_parameter("partial_volume_0", 0.7)
    m.set_fixed_parameter("partial_volume_1", 0.3)
    for frac, de, f, kappa in [(0.1, 0.8e-9, 0.3, 20.0), (0.9, 2.5e-9, 0.6, 150.0)]:
        compare(m, build_mc_forward_fn, **{K + "G1Ball_1_lambda_iso_fraction": frac, K + "G1Ball_2_lambda_iso": de,
                                           K + "f": f, K + "kappa": kappa})


@pytest.mark.parametrize("kappa", [0.5, 20.0, 150.0])
def test_karger_stick_zeppelin_spherical_mean(kappa):
    m = MultiCompartmentSphericalMeanModel([X0GeneralizedKarger(C1Stick(), G2Zeppelin()), C1Stick()])
    m.set_equal_parameter(K + "C1Stick_1_lambda_par", "C1Stick_1_lambda_par")
    m.set_fixed_parameter("partial_volume_0", 0.7)
    m.set_fixed_parameter("partial_volume_1", 0.3)
    p = {K + "C1Stick_1_lambda_par": 2.2e-9, K + "G2Zeppelin_1_lambda_par": 2.0e-9,
         K + "G2Zeppelin_1_lambda_perp": 0.6e-9, K + "f": 0.3, K + "kappa": kappa}
    s = compare(m, lambda mm, ss: build_mc_sm_forward_fn(mm, ss, broadcast=True), **p)
    # teeth: the zeppelin's two diffusivities enter differently (swapping them moves the signal)
    q = dict(p)
    q[K + "G2Zeppelin_1_lambda_par"], q[K + "G2Zeppelin_1_lambda_perp"] = p[K + "G2Zeppelin_1_lambda_perp"], \
        p[K + "G2Zeppelin_1_lambda_par"]
    assert np.abs(np.ravel(m.simulate_signal(scheme(), m.parameters_to_parameter_vector(**q))) - s).max() > 1e-3


def test_karger_ball_ball_spherical_mean():
    m = MultiCompartmentSphericalMeanModel([X0GeneralizedKarger(G1Ball(), G1Ball())])
    compare(m, lambda mm, ss: build_mc_sm_forward_fn(mm, ss, broadcast=True),
            **{K + "G1Ball_1_lambda_iso": 0.5e-9, K + "G1Ball_2_lambda_iso": 1.5e-9, K + "f": 0.4, K + "kappa": 30.0})


def test_karger_spherical_mean_refuses_unwired_pairs():
    from dmipy_fit.signal_models.sphere_models import S1Dot
    m = MultiCompartmentSphericalMeanModel([X0GeneralizedKarger(S1Dot(), G1Ball())])
    with pytest.raises(NotImplementedError, match="X0GeneralizedKarger of S1Dot and G1Ball"):
        build_mc_sm_forward_fn(m, scheme())
