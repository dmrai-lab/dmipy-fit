"""The restricted sphere and plane models take their intra-pore diffusivity only when stated.

Same contract as the cylinders (see test_matrix_method.py): a fixed tissue diffusivity is
never assumed inside a fitted model, so omitting the argument stops with the argument's
name instead of silently using one tissue's value for another's. The soma factories that
build the sphere compartment pass the caller's value through.
"""
import pytest

from dmipy_fit.custom_optimizers import reference_models as rm
from dmipy_fit.signal_models.plane_models import (
    P3PlaneCallaghanApproximation, P4PlaneGaussianPhaseApproximation, P5PlaneMatrixMethod)
from dmipy_fit.signal_models.sphere_models import (
    S3SphereCallaghanApproximation, S4SphereGaussianPhaseApproximation, S5SphereMatrixMethod)

MODELS = [
    pytest.param(S3SphereCallaghanApproximation, id="S3"),
    pytest.param(S4SphereGaussianPhaseApproximation, id="S4"),
    pytest.param(S5SphereMatrixMethod, id="S5"),
    pytest.param(P3PlaneCallaghanApproximation, id="P3"),
    pytest.param(P4PlaneGaussianPhaseApproximation, id="P4"),
    pytest.param(P5PlaneMatrixMethod, id="P5"),
]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("kwargs", [{}, {"diffusion_constant": None}], ids=["omitted", "none"])
def test_restricted_sphere_plane_require_diffusion_constant(model, kwargs):
    with pytest.raises(TypeError, match=r"requires diffusion_constant.*diffusion_constant=1\.7e-9"):
        model(diameter=8e-6, **kwargs)


@pytest.mark.parametrize("model", MODELS)
def test_restricted_sphere_plane_use_the_stated_diffusivity(model):
    diffusivity = 1.2e-9
    compartment = model(diffusion_constant=diffusivity, diameter=8e-6)
    stored = compartment.Dintra if hasattr(compartment, 'Dintra') else compartment.diffusion_constant
    assert stored == diffusivity


@pytest.mark.parametrize("name", ["verdict", "mte_impulsed"])
def test_soma_factories_require_and_use_diffusion_constant(name):
    factory = getattr(rm, name)
    with pytest.raises(TypeError, match="diffusion_constant"):
        factory()

    diffusivity = 1.2e-9
    model = factory(diffusion_constant=diffusivity)
    compartment = model.models[0]
    sphere = getattr(compartment, 'model', compartment)   # OccupancyGatedModel wraps the sphere
    assert sphere.diffusion_constant == diffusivity
