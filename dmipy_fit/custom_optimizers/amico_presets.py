"""Compartment dictionaries from Daducci et al. (2015), pp. 34–36."""

from itertools import product

import numpy as np

from ..core.modeling_framework import MultiCompartmentModel
from ..optimizers.amico import AMICOConfig
from ..signal_models.gaussian_models import G1Ball, G2Zeppelin
from .reference_models import noddi


def _nodes(values, name, low, high):
    nodes = np.asarray(values, dtype=float)
    if (nodes.ndim != 1 or not nodes.size or not np.isfinite(nodes).all()
        or np.any((nodes < low) | (nodes > high)) or np.unique(nodes).size != nodes.size):
        raise ValueError(f"{name} must supply distinct, finite nodes within [{low}, {high}]")
    return nodes


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, where=denominator > 0,
                     out=np.full(np.shape(denominator), np.nan))


def active_ax_amico(*, cylinder, radii, hindered_diffusivities, direction):
    """Return a model and AMICO settings for the ex-vivo ActiveAx dictionary.

    radii (m) and hindered_diffusivities (m²/s) explicitly specify the two
    grids of Eq. (4), p. 34. cylinder is a package cylinder accepting
    diameter, lambda_par and mu. Its radial kernel and settings are chosen
    by the caller because p. 36 does not give the numerical forward details.
    direction uses the AMICOConfig convention.
    """
    radii = _nodes(radii, "radii", 0.01e-6, 10e-6)
    radial = _nodes(hindered_diffusivities, "hindered_diffusivities", 0.06e-9, 0.42e-9)
    model = MultiCompartmentModel([cylinder, G2Zeppelin(), G1Ball()])
    # Eq. (4), p. 34. Eq. (7) uses the diameter 2R.
    grid = (
        tuple({"diameter": 2 * r, "lambda_par": 0.6e-9} for r in radii),
        tuple({"lambda_perp": d, "lambda_par": 0.6e-9} for d in radial),
        ({"lambda_iso": 2e-9},),
    )
    diameter_name = model.model_names[0] + "diameter"
    restricted, hindered, _ = model.partial_volume_names

    def summarize(parameters, weights):
        diameter = parameters[diameter_name]
        # Eqs. (6)–(8), p. 34. Density is in m⁻².
        fraction = _ratio(parameters[restricted], parameters[restricted] + parameters[hindered])
        return {"nu_prime": fraction, "diameter": diameter,
                "rho_prime": _ratio(4 * fraction, np.pi * diameter**2)}

    # Eq. (5) and Fig. 1, p. 36.
    return model, AMICOConfig(grid, l2=0.1, l1=0, direction=direction,
                             l1_compartments=(), summarize=summarize)


def noddi_amico(*, intracellular_fractions, kappas, direction, support_threshold):
    """Return a NODDI model and the staged AMICO settings of p. 35.

    The caller supplies the product-grid nodes for the unitless tissue
    fractions and Watson concentrations and the absolute support threshold.
    The package's noddi() factory implements the Watson-averaged zeppelin
    signal. See its docstring for the extracellular forward convention.
    """
    fractions = _nodes(intracellular_fractions, "intracellular_fractions", 0.1, 1)
    kappas = _nodes(kappas, "kappas", 0, 20)
    model = noddi()
    prefix = model.model_names[0]
    tissue, isotropic = model.partial_volume_names
    rows = tuple(product(fractions, kappas))
    # Eqs. (9)–(11), p. 35. The named forward fixes d_parallel and d_iso
    # to the paper's tissue and isotropic values.
    isotropic_atom: dict[str, float] = {}
    grid = (tuple({"partial_volume_0": fraction, "SD1Watson_1_odi":
                   2 / np.pi * np.arctan2(1, kappa)} for fraction, kappa in rows), (isotropic_atom,))
    atom_kappas = np.asarray([kappa for _, kappa in rows])

    def summarize(parameters, weights):
        # Eqs. (10), (13)–(15), p. 35: transform the averaged kappa into OD.
        kappa = _ratio(weights[..., :len(rows)] @ atom_kappas, parameters[tissue])
        return {"nu_ic": parameters[prefix + "partial_volume_0"],
                "kappa": kappa, "odi": 2 / np.pi * np.arctan2(1, kappa),
                "nu_iso": parameters[isotropic]}

    # Eq. (12) with the p. 35 three-stage procedure and the Fig. 1 weights.
    return model, AMICOConfig(grid, l2=0.001, l1=0.5, direction=direction,
                             l1_compartments=(0,), support_threshold=support_threshold,
                             summarize=summarize)
