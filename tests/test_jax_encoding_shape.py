"""The JAX forward honours the encoding shape of the scheme (linear, planar, spherical) or refuses it by name.

The cases are the composites of the parity harness (``tests/parity_analytic/harness.py``) on every scheme each is
recorded for. The JAX forward (64 bit: the module is in conftest's float64 set) is held to the NumPy route to ``TOLERANCE``, after the one constant factor a
composite may differ by (the JAX forward divides by its own b = 0 signal, which is the sum of the volume fractions the
midpoint gives); the cases in ``LOOSER`` differ by something else, stated beside each. A case the JAX forward refuses
must be in ``REFUSED`` and the refusal must name the compartment or the scheme.
"""
import importlib.util
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")

HARNESS = os.path.join(os.path.dirname(__file__), "parity_analytic", "harness.py")
TOLERANCE = 2e-6

_S4 = ("the JAX Gaussian-phase sphere is the closed form of the pulsed gradient; NumPy integrates the 1000-sample "
       "waveform of the scheme (the waveform-free scheme of the same timing agrees to 0)")
_GAMMA = ("the JAX diameter integral is a fixed 64-point grid of 0.2 to 25 um, which cuts the tail of the harness's "
          "midpoint distribution (mean diameter 16 um, 5.7 per cent of it above 25 um); NumPy integrates the "
          "distribution's own radii (30 points, 6.8 to 32 um)")
_QUADRATURE = ("a compartment the spherical-harmonic route has no closed form for is integrated by JAX over the "
               "362-vertex hemisphere; NumPy expands it in harmonics")
LOOSER = {   # (composite, scheme or None for every scheme) -> (bound, reason)
    ("single.s4", "pgse2"): (1e-4, _S4),
    ("karger.sphere_ball", "pgse2"): (1e-4, _S4),
    ("ref.verdict", "pgse2"): (1e-4, _S4),
    ("ref.impulsed", "mixed"): (1e-4, _S4),
    ("ref.exchange_impulsed", "pgse2"): (1e-4, _S4),
    ("dist.watson_c2", "legacy"): (1e-3, _QUADRATURE),
    ("dist.watson_stick_T2", "legacy"): (1e-3, _QUADRATURE),
    ("dist.bingham_stick_zeppelin", "pgse"): (1e-5, "the Bingham harmonics at the shell's order, NumPy's at the "
                                                    "order its sh_tolerance (1e-4) bound asks for"),
    ("ref.axcaliber", None): (0.2, _GAMMA),
    ("dist.gamma_c3", None): (0.2, _GAMMA),
    ("dist.gamma_c4", None): (0.2, _GAMMA),
    ("dist.poisson_c3", None): (0.2, _GAMMA),
}

_NO_PGSE_TIMING = "needs"          # the refusal names what the scheme lacks
REFUSED = {  # (composite, scheme or None) -> a text the refusal must contain
    ("ref.sandi", None): "spherical-mean model",
    ("ref.sandix", None): "spherical-mean model",
    ("dist.sh_stick", None): "SD3SphericalHarmonicsDistributed",
    ("dist.gamma_s4", None): "no C3 or C4 cylinder",
    ("dist.gamma_c2", None): "no C3 or C4 cylinder",
    ("dist.poisson_c4", None): "C3 cylinder only",
    ("dist.bundle", None): "BundleModel",
    ("single.c4", "ogse"): "C4CylinderGaussianPhaseApproximation",
    ("karger.stick_zeppelin_T2_rf", None): "finite",
    ("karger.ball_ball_T2_T1_rf", None): "finite",
}


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("parity_harness_for_encoding_shape", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lookup(table, cid, sch):
    return table.get((cid, sch), table.get((cid, None)))


def _cases():
    spec = importlib.util.spec_from_file_location("parity_harness_for_encoding_shape_ids", HARNESS)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    return [(cid, sch) for cid, _, schemes in h._composites() for sch in schemes]


CASES = _cases()


def _builder(harness, cid):
    return next(b for c, b, _ in harness._composites() if c == cid)


@pytest.mark.parametrize("cid,sch", CASES, ids=["{}-{}".format(c, s) for c, s in CASES])
def test_jax_forward_matches_numpy_or_refuses_by_name(harness, cid, sch):
    from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
    builder, scheme = _builder(harness, cid), harness.scheme(sch)
    model = builder()
    overrides = harness.OVERRIDES.get(cid, lambda: None)()
    vector = harness.midpoint_vector(model, overrides=overrides)
    expected_refusal = _lookup(REFUSED, cid, sch)
    try:
        forward = build_mc_forward_fn(model, scheme)
        got = np.asarray(forward(jax.numpy.asarray(vector)))
    except NotImplementedError as refusal:
        assert expected_refusal is not None, "unexpected refusal: {}".format(refusal)
        assert expected_refusal in str(refusal)
        return
    assert expected_refusal is None, "{} {} was expected to be refused ({!r}) and was evaluated".format(
        cid, sch, expected_refusal)
    ref = np.asarray(model.simulate_signal(scheme, vector))
    b0 = np.asarray(scheme.bvalues) < 1e4
    factor = ref[b0].mean() / got[b0].mean() if b0.any() and got[b0].mean() > 0 else 1.0
    bound, _ = _lookup(LOOSER, cid, sch) or (TOLERANCE, None)
    if cid in harness.TRIVIAL_COMPOSITES:
        bound = TOLERANCE
    np.testing.assert_allclose(got * factor, ref, rtol=0, atol=bound)


def _closed_form(b, f, l_stick, l_par, l_perp):
    """``f exp(-b l/3) + (1 - f) exp(-b (l_par + 2 l_perp)/3)``: a spherical encoding takes no orientation."""
    return f * np.exp(-b * l_stick / 3.0) + (1.0 - f) * np.exp(-b * (l_par + 2.0 * l_perp) / 3.0)


@pytest.mark.parametrize("cid", ["dist.watson_stick_zeppelin", "dist.bingham_stick_zeppelin"])
@pytest.mark.parametrize("unequal", [False, True], ids=["midpoint", "lambda_perp_unequal"])
def test_spherical_encoding_is_the_closed_form_in_both_routes(harness, cid, unequal):
    """The stick and zeppelin in a dispersed bundle on STE (b 0, 1, 2, 3 ms/um2): both routes give the closed form."""
    from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
    model, scheme = _builder(harness, cid)(), harness.scheme("ste")
    names = list(model.parameter_names)
    stick = next(n for n in names if "C1Stick" in n and n.endswith("lambda_par"))
    par = next(n for n in names if "G2Zeppelin" in n and n.endswith("lambda_par"))
    perp = next(n for n in names if "G2Zeppelin" in n and n.endswith("lambda_perp"))
    pv = next(n for n in names if n.endswith("partial_volume_0"))
    overrides = {perp: 0.4e-9, par: 2.1e-9} if unequal else None
    vector = harness.midpoint_vector(model, overrides=overrides)
    values = model.parameter_vector_to_parameters(vector)
    theory = _closed_form(np.asarray(scheme.bvalues), float(values[pv]), float(values[stick]), float(values[par]),
                          float(values[perp]))
    np.testing.assert_allclose(np.asarray(model.simulate_signal(scheme, vector)), theory, rtol=0, atol=TOLERANCE)
    got = np.asarray(build_mc_forward_fn(model, scheme)(jax.numpy.asarray(vector)))
    np.testing.assert_allclose(got, theory, rtol=0, atol=TOLERANCE)


def test_the_midpoint_numbers_of_the_report(harness):
    """The reported case: ``dist.watson_stick_zeppelin`` on ``ste``, b 0..3 ms/um2: 1, 0.44616, 0.23054, 0.13389."""
    from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
    model, scheme = _builder(harness, "dist.watson_stick_zeppelin")(), harness.scheme("ste")
    got = np.asarray(build_mc_forward_fn(model, scheme)(jax.numpy.asarray(harness.midpoint_vector(model))))
    np.testing.assert_allclose(got, [1.0, 0.44616, 0.23054, 0.13389], rtol=0, atol=5e-6)


def test_planar_encoding_of_the_watson_bundle_differs_from_the_linear_answer(harness):
    """PTE at b 1 ms/um2 is 0.44413 (NumPy); the linear answer the forward used to give is 0.45663."""
    from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
    model, scheme = _builder(harness, "dist.watson_stick_zeppelin")(), harness.scheme("pte")
    got = np.asarray(build_mc_forward_fn(model, scheme)(jax.numpy.asarray(harness.midpoint_vector(model))))
    assert abs(got[1] - 0.44413) < 5e-6


def _nonlinear_refusal_models(harness):
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    from dmipy_fit.signal_models import cylinder_models as cm
    from dmipy_fit.signal_models import gaussian_models as gm
    from dmipy_fit.signal_models import plane_models as pm
    from dmipy_fit.signal_models import sphere_models as sm
    from dmipy_fit.signal_models.exchange_models import X0GeneralizedKarger
    return {
        "X0GeneralizedKarger": lambda: MultiCompartmentModel([X0GeneralizedKarger(gm.G1Ball(), gm.G1Ball())]),
        "C2CylinderStejskalTannerApproximation": lambda: MultiCompartmentModel(
            [cm.C2CylinderStejskalTannerApproximation()]),
        "C4CylinderGaussianPhaseApproximation": lambda: MultiCompartmentModel(
            [cm.C4CylinderGaussianPhaseApproximation()]),
        "S2SphereStejskalTannerApproximation": lambda: MultiCompartmentModel(
            [sm.S2SphereStejskalTannerApproximation()]),
        "P2PlaneStejskalTannerApproximation": lambda: MultiCompartmentModel(
            [pm.P2PlaneStejskalTannerApproximation()]),
        "G3TemporalZeppelin": lambda: MultiCompartmentModel([gm.G3TemporalZeppelin()]),
    }


@pytest.mark.parametrize("name", ["X0GeneralizedKarger", "C2CylinderStejskalTannerApproximation",
                                  "C4CylinderGaussianPhaseApproximation",
                                  "S2SphereStejskalTannerApproximation", "P2PlaneStejskalTannerApproximation",
                                  "G3TemporalZeppelin"])
@pytest.mark.parametrize("sch", ["ste", "pte"])
def test_compartments_without_a_shape_aware_form_are_refused_by_name(harness, name, sch):
    from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
    model = _nonlinear_refusal_models(harness)[name]()
    with pytest.raises(NotImplementedError, match="non-linear encoding") as info:
        build_mc_forward_fn(model, harness.scheme(sch))
    assert name in str(info.value)


def test_a_distributed_model_with_a_cylinder_is_refused_on_a_spherical_scheme(harness):
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    from dmipy_fit.distributions import distribute_models as dm
    from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
    from dmipy_fit.signal_models import cylinder_models as cm, gaussian_models as gm
    model = MultiCompartmentModel([dm.SD1WatsonDistributed(
        [cm.C4CylinderGaussianPhaseApproximation(), gm.G2Zeppelin()])])
    with pytest.raises(NotImplementedError, match="C4CylinderGaussianPhaseApproximation"):
        build_mc_forward_fn(model, harness.scheme("ste"))


@pytest.mark.parametrize("sch", ["ste", "pte"])
def test_spherical_mean_forward_is_refused_where_it_reads_a_linear_shell(harness, sch):
    from dmipy_fit.core.modeling_framework import MultiCompartmentSphericalMeanModel
    from dmipy_fit.jax.multicompartment_jax import build_mc_sm_forward_fn
    from dmipy_fit.signal_models import cylinder_models as cm, gaussian_models as gm
    scheme = harness.scheme(sch)
    for compartments, refused in (([gm.G1Ball(), cm.C1Stick()], "C1Stick"), ([gm.G2Zeppelin()], "G2Zeppelin")):
        with pytest.raises(NotImplementedError, match="non-linear encoding") as info:
            build_mc_sm_forward_fn(MultiCompartmentSphericalMeanModel(compartments), scheme)
        assert refused in str(info.value)
    # an isotropic compartment reads the trace alone: right on any encoding
    build_mc_sm_forward_fn(MultiCompartmentSphericalMeanModel([gm.G1Ball()]), scheme)


def test_tensor_and_deconvolution_routes_are_refused_on_a_non_linear_scheme(harness):
    from dmipy_fit.jax.csd_jax import CsdOsqpOptimizer
    from dmipy_fit.jax.csd_tournier_jax import CsdTournierJaxOptimizer
    from dmipy_fit.jax.dti_jax import build_dti_fitter
    scheme = harness.scheme("ste")
    with pytest.raises(NotImplementedError, match="log-linear tensor fit"):
        build_dti_fitter(scheme)
    with pytest.raises(NotImplementedError, match="csd_jax"):
        CsdOsqpOptimizer(scheme, None)
    with pytest.raises(NotImplementedError, match="csd_tournier07_jax"):
        CsdTournierJaxOptimizer(scheme, None)


def test_linear_schemes_do_not_move(harness):
    """On a linear encoding the forward is the b g g^T form to rounding: stick, zeppelin, and a Watson bundle."""
    from dmipy_fit.jax import jax_compat
    from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
    from dmipy_fit.signal_models import cylinder_models as cm, gaussian_models as gm
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    from dmipy_fit.jax import encoding_shape
    for sch in ("pgse", "legacy", "ogse", "pgste"):
        scheme = harness.scheme(sch)
        assert encoding_shape.is_linear_encoding(scheme), sch
        model = MultiCompartmentModel([cm.C1Stick(), gm.G2Zeppelin()])
        vector = harness.midpoint_vector(model)
        got = np.asarray(build_mc_forward_fn(model, scheme)(jax.numpy.asarray(vector)))
        s = jax_compat.scheme_to_jax(scheme)
        from dmipy_analytic.jax import gaussian as g
        params = model.parameter_vector_to_parameters(vector)
        mu = jax_compat.unitsphere2cart_1d_jax(jax.numpy.asarray(params["C1Stick_1_mu"]))
        f0, f1 = float(params["partial_volume_0"]), float(params["partial_volume_1"])
        old = f0 * g.stick(s["bvalues"], s["gradient_directions"], mu, params["C1Stick_1_lambda_par"]) + f1 * g.zeppelin(
            s["bvalues"], s["gradient_directions"], mu, params["G2Zeppelin_1_lambda_par"],
            params["G2Zeppelin_1_lambda_perp"])
        old = np.asarray(old)
        old = old / old[np.asarray(scheme.bvalues) < 1e4].mean()      # the forward divides by its own b = 0 signal
        np.testing.assert_allclose(got, old, rtol=0, atol=1e-12)


def test_encoding_shape_classification(harness):
    from dmipy_fit.jax.encoding_shape import nonlinear_rows
    assert not nonlinear_rows(harness.scheme("pgse")).any()
    assert not nonlinear_rows(harness.scheme("ogse")).any()
    assert not nonlinear_rows(harness.scheme("mixed")).any()
    np.testing.assert_array_equal(nonlinear_rows(harness.scheme("ste")), [False, True, True, True])
    np.testing.assert_array_equal(nonlinear_rows(harness.scheme("pte")), [False, True, True, True])


def test_spherical_mean_fraction_basis_is_refused_on_a_non_linear_scheme(harness):
    """The multi-tissue fraction fit's basis is the spherical mean per shell: the same refusal as the forward."""
    from dmipy_fit.core.modeling_framework import MultiCompartmentSphericalMeanModel
    from dmipy_fit.jax.fractions_jax import _sm_compartment_basis
    from dmipy_fit.signal_models import cylinder_models as cm, gaussian_models as gm
    model = MultiCompartmentSphericalMeanModel([gm.G1Ball(), cm.C1Stick()])
    with pytest.raises(NotImplementedError, match="C1Stick"):
        _sm_compartment_basis(model, harness.scheme("ste"))


def test_gated_watson_bundle_on_spherical_encoding_is_its_gated_compartments(harness):
    """NumPy has no harmonics for a gated compartment inside a bundle (it refuses); the JAX forward evaluates it. On a
    spherical encoding the bundle is the volume-weighted sum of its compartments (no orientation enters), each
    held to NumPy's own single gated compartment, which agrees with the closed form."""
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    from dmipy_fit.distributions import distribute_models as dm
    from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn
    from dmipy_fit.signal_models import attenuation as att, cylinder_models as cm, gaussian_models as gm
    scheme = harness.scheme("ste")
    T2 = att.TransverseRelaxation
    bundle = MultiCompartmentModel([dm.SD1WatsonDistributed(
        [att.OccupancyGatedModel(cm.C1Stick(), [T2()]), att.OccupancyGatedModel(gm.G2Zeppelin(), [T2()])])])
    stick = MultiCompartmentModel([att.OccupancyGatedModel(cm.C1Stick(), [T2()])])
    zeppelin = MultiCompartmentModel([att.OccupancyGatedModel(gm.G2Zeppelin(), [T2()])])
    p = bundle.parameter_vector_to_parameters(harness.midpoint_vector(bundle))
    pre = "SD1WatsonDistributed_1_OccupancyGatedModel_"
    f = float(p["SD1WatsonDistributed_1_partial_volume_0"])
    mu = np.array([0.3, 0.2])
    s = stick.simulate_signal(scheme, stick.parameters_to_parameter_vector(
        OccupancyGatedModel_1_mu=mu, OccupancyGatedModel_1_lambda_par=p[pre + "1_lambda_par"],
        OccupancyGatedModel_1_T2=p[pre + "1_T2"]))
    z = zeppelin.simulate_signal(scheme, zeppelin.parameters_to_parameter_vector(
        OccupancyGatedModel_1_mu=mu, OccupancyGatedModel_1_lambda_par=p[pre + "2_lambda_par"],
        OccupancyGatedModel_1_lambda_perp=p[pre + "2_lambda_perp"], OccupancyGatedModel_1_T2=p[pre + "2_T2"]))
    got = np.asarray(build_mc_forward_fn(bundle, scheme)(jax.numpy.asarray(harness.midpoint_vector(bundle))))
    np.testing.assert_allclose(got, f * s + (1.0 - f) * z, rtol=0, atol=TOLERANCE)
