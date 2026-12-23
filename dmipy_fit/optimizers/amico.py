"""Nonnegative compartment-dictionary fitting (Daducci et al., 2015)."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize, nnls


@dataclass(frozen=True)
class AMICOConfig:
    """Dictionary rows by compartment in model order, with parameters in SI.

    Each row maps local compartment parameter names to physical values.
    direction is 'dti', a fixed (theta, phi) in radians, or None to use the
    directions in the grid. A shared direction fills omitted orientation
    parameters. l2 and l1 are lambda and gamma in Eqs. (5) and (12).
    l1_compartments identifies the blocks subject to the L1 penalty.
    A support_threshold enables the staged fit of p. 35. Blocks outside
    l1_compartments are frozen from an initial NNLS fit, and the selected
    support is debiased. optimality_tolerance is required for L1 without L2.
    """

    grid: Sequence[Sequence[Mapping]]
    l2: float
    l1: float
    direction: str | Sequence[float] | None
    l1_compartments: Sequence[int]
    support_threshold: float | None = None
    optimality_tolerance: float | None = None
    summarize: Callable[[dict, np.ndarray], dict] | None = None

    def __post_init__(self):
        blocks = tuple(tuple(MappingProxyType({
            name: float(value) if np.ndim(value) == 0 else tuple(value)
            for name, value in row.items()
        }) for row in block) for block in self.grid)
        if not blocks or any(not block for block in blocks):
            raise ValueError("AMICO grid requires at least one row per compartment")
        if not np.isfinite([self.l2, self.l1]).all() or min(self.l2, self.l1) < 0:
            raise ValueError("AMICO l2 and l1 must be finite and nonnegative")
        selected = tuple(self.l1_compartments)
        if len(set(selected)) != len(selected) or not set(selected) <= set(range(len(blocks))):
            raise ValueError("AMICO l1_compartments must identify distinct grid blocks")
        if self.l1 and not selected:
            raise ValueError("AMICO l1_compartments is required for a positive l1")
        if self.support_threshold is not None:
            if not np.isfinite(self.support_threshold) or self.support_threshold < 0:
                raise ValueError("AMICO support_threshold must be finite and nonnegative")
            if not selected or len(selected) == len(blocks):
                raise ValueError("AMICO staged fitting requires both tissue and unpenalized blocks")
        if self.optimality_tolerance is not None and (
            not np.isfinite(self.optimality_tolerance) or self.optimality_tolerance <= 0
        ):
            raise ValueError("AMICO optimality_tolerance must be finite and positive")
        if self.l1 and not self.l2 and self.optimality_tolerance is None:
            raise ValueError("AMICO optimality_tolerance is required for L1 without L2")
        if isinstance(self.direction, str):
            if self.direction != "dti":
                raise ValueError("AMICO direction must be 'dti', a (theta, phi) pair, or None")
        elif self.direction is not None:
            direction = np.asarray(self.direction, dtype=float)
            if direction.shape != (2,) or not np.isfinite(direction).all():
                raise ValueError("AMICO direction requires finite (theta, phi) in radians")
            object.__setattr__(self, "direction", tuple(direction))
        object.__setattr__(self, "grid", blocks)
        object.__setattr__(self, "l1_compartments", selected)


@dataclass(frozen=True)
class FittedAMICO:
    """AMICO weights, weighted parameter maps, and the settings used to fit.

    Weights follow the compartment blocks and rows of config.grid. The last
    axis indexes atoms. fitted_parameters uses model parameter names and SI
    units. Absent compartment means and masked voxels are NaN.
    """

    weights: np.ndarray
    fitted_parameters: dict
    config: AMICOConfig
    mask: np.ndarray
    direction: np.ndarray | None
    normalized_signal: np.ndarray
    S0: np.ndarray
    indices: dict

    @property
    def grid(self):
        """Compartment grid in the same order as the coefficient axis."""
        return self.config.grid

    def predict(self):
        """Reconstruct the original acquisition in data units from the grid weights."""
        scale = self.S0[..., None] if self.S0.shape == self.mask.shape else self.S0
        return self.normalized_signal * scale


def _principal_directions(scheme, signals):
    """OLS log-signal tensor fit and principal eigenvectors (p. 36)."""
    if np.any(signals <= 0):
        raise ValueError("AMICO DTI direction requires strictly positive normalized signals")
    # Use s/mm² here for a well-scaled least-squares design.
    tensor = scheme.btensor() / 1e6
    i, j = np.triu_indices(3)
    design = -tensor[:, i, j] * np.where(i == j, 1, 2)
    coefficients, _, rank, _ = np.linalg.lstsq(design, np.log(signals).T, rcond=None)
    if rank != 6:
        raise ValueError("AMICO DTI direction requires a rank-six tensor design")
    fitted = np.empty((len(signals), 3, 3))
    fitted[:, i, j] = fitted[:, j, i] = coefficients.T
    eigenvalues, vectors = np.linalg.eigh(fitted)
    gap = eigenvalues[:, -1] - eigenvalues[:, -2]
    error = 3 * np.finfo(float).eps * np.max(np.abs(eigenvalues), axis=-1)
    if np.any(gap <= error):
        raise ValueError("AMICO DTI direction is undefined for a tied largest eigenvalue")
    axes = vectors[..., -1]
    # Fix the sign of the principal axis before converting to polar angles.
    signs = axes[np.arange(len(axes)), np.argmax(np.abs(axes), axis=1)]
    axes = np.copysign(1, signs[:, None]) * axes
    theta = np.arctan2(np.linalg.norm(axes[:, :2], axis=1), axes[:, 2])
    return np.column_stack((theta, np.arctan2(axes[:, 1], axes[:, 0])))


def _regularized_solver(matrix, l2, l1_cost, optimality_tolerance):
    # Eqs. (5), (12): ridge and the linear cost on nonnegative weights
    # are represented by shifted identity rows, up to a constant.
    if l2:
        root = np.sqrt(l2)
        augmented = np.vstack((matrix, root * np.eye(matrix.shape[1])))
        shift = -l1_cost / root
        return lambda y: nnls(augmented, np.concatenate((y, shift)))[0]
    if not np.any(l1_cost):
        return lambda y: nnls(matrix, y)[0]

    def solve(y):
        def objective(x):
            residual = matrix @ x - y
            return 0.5 * (residual @ residual) + l1_cost @ x, matrix.T @ residual + l1_cost

        result = minimize(
            objective, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B",
            bounds=[(0, None)] * matrix.shape[1],
            options={"gtol": optimality_tolerance, "ftol": 0.0},
        )
        projected = np.where(result.x > 0, result.jac, np.minimum(result.jac, 0))
        if np.max(np.abs(projected)) > optimality_tolerance:
            raise RuntimeError(f"AMICO L1 optimization did not meet its KKT tolerance: {result.message}")
        return result.x

    return solve


def _dictionary_solver(matrix, config, sparse):
    cost = config.l1 * sparse
    threshold = config.support_threshold
    if threshold is None:
        return _regularized_solver(matrix, config.l2, cost, config.optimality_tolerance)
    if not (config.l1 or config.l2):
        return _regularized_solver(matrix, 0, cost, config.optimality_tolerance)

    # NODDI p. 35: estimate isotropic weights by NNLS, solve Eq. (12)
    # on the tissue residual, then refit only the selected tissue atoms.
    tissue = matrix[:, sparse]
    isotropic = matrix[:, ~sparse]
    select = _regularized_solver(tissue, config.l2, cost[sparse], config.optimality_tolerance)

    def staged(y):
        weights = nnls(matrix, y)[0]
        residual = y - isotropic @ weights[~sparse]
        support = select(residual) > threshold
        refit = np.zeros(tissue.shape[1])
        if support.any():
            refit[support] = nnls(tissue[:, support], residual)[0]
        weights[sparse] = refit
        return weights

    return staged


def _evaluate_dictionary(model, scheme, grid, direction):
    columns = []
    evaluated = []
    for compartment, prefix, block, scale in zip(
        model.models, model.model_names, grid, model.S0_responses
    ):
        for row in block:
            parameters = dict(row)
            for name in row:
                if prefix + name not in model.parameter_names:
                    raise ValueError(f"AMICO grid contains unknown or linked parameter {prefix + name}")
            if direction is not None:
                for name, kind in compartment.parameter_types.items():
                    if kind == "orientation" and prefix + name in model.parameter_names:
                        if name in parameters:
                            raise ValueError(f"AMICO direction and grid both supply {prefix + name}")
                        parameters[name] = direction
            qualified = model.add_linked_parameters_to_parameters({
                prefix + name: value for name, value in parameters.items()
            })
            for name in compartment.parameter_names:
                qualified_name = prefix + name
                if qualified_name not in qualified or not np.isfinite(qualified[qualified_name]).all():
                    raise ValueError(f"AMICO grid requires finite {qualified_name}")
                parameters[name] = qualified[qualified_name]
            column = np.asarray(compartment(scheme, **parameters), dtype=float)
            if column.shape != (scheme.number_of_measurements,) or not np.isfinite(column).all():
                raise ValueError(f"AMICO compartment {prefix} must return finite per-measurement signals")
            # Eqs. (2), (4), (11): preserve the physical response scale.
            columns.append(scale * column)
            evaluated.append({prefix + name: value for name, value in parameters.items()})
    return np.column_stack(columns), evaluated


def _weighted_means(weights, evaluated, model, grid):
    maps = {}
    start = 0
    for index, block in enumerate(grid):
        stop = start + len(block)
        local_weights = weights[..., start:stop]
        mass = local_weights.sum(axis=-1)
        for name in evaluated[start]:
            # Eqs. (7), (13), (14): normalize within the contributing block.
            values = np.asarray([row[name] for row in evaluated[start:stop]])
            flat = values.reshape((len(block), -1))
            mean = np.divide(
                local_weights @ flat, mass[..., None],
                out=np.full(weights.shape[:-1] + (flat.shape[1],), np.nan),
                where=mass[..., None] > 0,
            )
            maps[name] = mean.reshape(weights.shape[:-1] + values.shape[1:])
        if model.partial_volume_names:
            maps[model.partial_volume_names[index]] = mass
        start = stop
    return maps


def fit_amico(model, scheme, data, s0, mask, config):
    """Fit normalized data with the model's compartments on config.grid."""
    if not isinstance(config, AMICOConfig):
        raise ValueError("solver='amico' requires an AMICOConfig passed as amico")
    if len(config.grid) != model.N_models:
        raise ValueError("AMICO grid must have one block per model compartment")
    if any(link[3] for link in model.parameter_links):
        raise ValueError("AMICO requires independently evaluable blocks; put parameter links inside a compartment")
    if {"eta", "S0_global"} & set(model.parameter_names):
        raise ValueError("AMICO does not fit eta or S0_global")
    if any(not model.parameter_optimization_flags[name] for name in model.parameter_names):
        raise ValueError("AMICO requires fixed values in the grid or scalar model parameter links")
    s0_masked = s0[mask]
    if s0_masked.ndim == 1:
        s0_masked = s0_masked[:, None]
    if np.any(~np.isfinite(s0_masked) | (s0_masked <= 0)):
        raise ValueError("AMICO requires a finite positive S0 for every fitted measurement")
    signals = np.asarray(data[mask], dtype=float) / s0_masked
    if not np.isfinite(signals).all():
        raise ValueError("AMICO requires finite data in the fitted voxels")

    blocks = config.grid
    sparse = np.repeat([i in config.l1_compartments for i in range(len(blocks))],
                       [len(block) for block in blocks])
    weights = np.full(mask.shape + (sparse.size,), np.nan)
    prediction = np.full(data.shape, np.nan)
    voxel_groups: Iterable[tuple[Sequence[float] | np.ndarray | None, np.ndarray]]
    if not len(signals):
        directions = None
        voxel_groups = []
    elif isinstance(config.direction, str):
        directions = _principal_directions(scheme, signals)
        unique, groups = np.unique(directions, axis=0, return_inverse=True)
        order = np.argsort(groups, kind="stable")
        voxel_groups = zip(unique, np.split(order, np.flatnonzero(np.diff(groups[order])) + 1))
    else:
        directions = config.direction
        voxel_groups = [(directions, np.arange(len(signals)))]

    direction_map = None
    if config.direction is not None:
        direction_map = np.full(mask.shape + (2,), np.nan)
        if len(signals):
            direction_map[mask] = directions

    indices = np.flatnonzero(mask)
    fitted_weights = np.empty((len(signals), sparse.size))
    fitted_prediction = np.empty_like(signals)
    parameters = {
        name: np.full(mask.shape + ((size,) if size > 1 else ()), np.nan)
        for name, size in model.parameter_cardinality.items()
    }
    for direction, voxels in voxel_groups:
        dictionary, evaluated = _evaluate_dictionary(model, scheme, blocks, direction)
        solve = _dictionary_solver(dictionary, config, sparse)
        local = np.asarray([solve(signals[i]) for i in voxels]).reshape(-1, sparse.size)
        fitted_weights[voxels] = local
        fitted_prediction[voxels] = local @ dictionary.T
        for name, values in _weighted_means(local, evaluated, model, blocks).items():
            if name not in parameters:
                parameters[name] = np.full(mask.shape + values.shape[1:], np.nan)
            parameters[name][np.unravel_index(indices[voxels], mask.shape)] = values

    weights[mask] = fitted_weights
    prediction[mask] = fitted_prediction
    indices = config.summarize(parameters, weights) if config.summarize is not None else {}
    return FittedAMICO(weights, parameters, config, mask, direction_map, prediction, s0, indices)
