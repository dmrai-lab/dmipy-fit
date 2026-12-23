"""Nonnegative compartment-dictionary fitting (Daducci et al., 2015)."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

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
