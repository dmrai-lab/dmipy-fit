"""The encoding shape of a scheme, as the JAX forwards must treat it.

A linear (single-direction, PGSE-like) encoding has the rank-1 b-tensor ``b n n^T``; a planar one (PTE) has rank 2
and a spherical one (STE) rank 3. A forward that reads ``bvalues`` and ``gradient_directions`` (or ``qvalues``)
evaluates every row as linear. The NumPy route reads the scheme's own b-tensor (``acquisition_scheme.btensor()``) for the
Gaussian compartments, so the JAX forwards do the same (``scheme_jax['btensor']``) and, for a compartment that has no
shape-aware form here, refuse the scheme by name (:func:`require_encoding_shape`) before anything is computed.
"""

import numpy as np

# 1 - ||B||_F / tr(B) is zero for a rank-1 tensor and 1 - 1/sqrt(2) (planar) or 1 - 1/sqrt(3) (spherical) otherwise
_LINEAR_TOLERANCE = 1e-6


def nonlinear_rows(acquisition_scheme):
    """Boolean ``(n_m,)``: the measurements whose b-tensor is not rank 1 (planar, spherical, or any other shape).

    A row with no diffusion weighting (``tr B = 0``) is linear by definition. The tensor is the scheme's own
    (``btensor()``): the one the NumPy Gaussian models read.
    """
    B = np.asarray(acquisition_scheme.btensor(), dtype=np.float64)
    trace = np.trace(B, axis1=1, axis2=2)
    fro = np.linalg.norm(B, axis=(1, 2))
    weighted = trace > 0
    ratio = np.where(weighted, fro / np.where(weighted, trace, 1.0), 1.0)
    return weighted & (1.0 - ratio > _LINEAR_TOLERANCE)


def is_linear_encoding(acquisition_scheme):
    """True where every measurement of the scheme is a linear encoding."""
    return not bool(np.any(nonlinear_rows(acquisition_scheme)))


def _describe(acquisition_scheme, rows):
    """``"3 of 4 rows (spherical: ...)"``: the count and the shapes found, for the refusal's text."""
    B = np.asarray(acquisition_scheme.btensor(), dtype=np.float64)[rows]
    trace = np.trace(B, axis1=1, axis2=2)
    ranks = np.linalg.matrix_rank(B / trace[:, None, None], tol=1e-6)
    names = {2: 'planar', 3: 'spherical'}
    found = sorted({names.get(int(r), 'rank {}'.format(int(r))) for r in ranks})
    return "{} of {} rows ({})".format(int(rows.sum()), len(rows), ', '.join(found))


def _compartments(model):
    """The leaf compartments of a model tree: through a distributed model's ``models`` and an occupancy-gated model's
    ``model``. Everything else is a leaf, an exchange pair (Kärger, NEXI) included: its own forward decides."""
    from ..distributions.distribute_models import DistributedModel
    from ..signal_models.attenuation import OccupancyGatedModel
    from ..signal_models.exchange_models import X0GeneralizedKarger, X1NEXI
    if isinstance(model, OccupancyGatedModel):
        yield from _compartments(model.model)
    elif isinstance(model, (X0GeneralizedKarger, X1NEXI)):
        yield model                                   # an exchange pair is one compartment (it is a DistributedModel)
    elif isinstance(model, DistributedModel):
        for m in model.models:
            yield from _compartments(m)
    else:
        yield model


def shape_aware_types(spherical_mean=False):
    """The compartment classes whose JAX forward reads the b-tensor (or depends on the trace alone). A spherical-mean
    forward is the powder average of a linear shell: only the isotropic compartments (the trace alone) are right."""
    from ..signal_models.cylinder_models import C1Stick
    from ..signal_models.gaussian_models import G1Ball, G2Zeppelin
    from ..signal_models.sphere_models import S1Dot, S4SphereGaussianPhaseApproximation
    if spherical_mean:
        return (G1Ball, S1Dot)
    return (G1Ball, G2Zeppelin, C1Stick, S1Dot, S4SphereGaussianPhaseApproximation)


def require_encoding_shape(model, acquisition_scheme, route, spherical_mean=False):
    """Refuse, by name, a scheme with a non-linear encoding for a JAX forward that cannot evaluate it.

    ``route`` names the forward in the message. A compartment of a class in :func:`shape_aware_types` passes, and any
    other class is refused. A linear scheme is never refused here.
    """
    rows = nonlinear_rows(acquisition_scheme)
    if not rows.any():
        return
    aware = shape_aware_types(spherical_mean)
    bad = [type(m).__name__ for top in model.models for m in _compartments(top) if not isinstance(m, aware)]
    if bad:
        raise NotImplementedError(
            "{}: the scheme has a non-linear encoding ({}) and the JAX forward of {} reads the gradient direction "
            "and b-value of a linear encoding, so it would answer as if every row were linear. Use the NumPy route "
            "(e.g. solver='brute2fine'), or a linear scheme.".format(
                route, _describe(acquisition_scheme, rows), ', '.join(sorted(set(bad)))))


def require_linear_encoding(acquisition_scheme, route):
    """Refuse, by name, a scheme with a non-linear encoding for a JAX route that is built on the gradient direction
    and the shell b-value of a linear encoding (the log-linear tensor fit, the deconvolution kernels)."""
    rows = nonlinear_rows(acquisition_scheme)
    if rows.any():
        raise NotImplementedError(
            "{}: the scheme has a non-linear encoding ({}) and this route is built on the gradient direction and "
            "b-value of a linear encoding, so it would answer as if every row were linear. Use a linear scheme."
            .format(route, _describe(acquisition_scheme, rows)))


# the scalar PGSE quantities a scheme built from a waveform or a b-tensor may not carry; scheme_to_jax leaves their
# keys out and a forward that reads one would stop on a bare KeyError
_SCALAR_TIMING = ('gradient_strengths', 'delta', 'Delta', 'qvalues', 'tau')


def require_scheme_parameters(model, acquisition_scheme, route):
    """Refuse, by name, a compartment whose JAX forward needs a scalar PGSE quantity (the gradient strength, the
    timings, ``q``) that the scheme does not carry. The NumPy route lists what a model needs in
    ``_required_acquisition_parameters``; the Gaussian-phase sphere is exempt where the scheme stores its waveform (its
    JAX forward integrates it)."""
    from ..signal_models.sphere_models import S4SphereGaussianPhaseApproximation
    waveform = getattr(acquisition_scheme, '_G', None) is not None
    for top in model.models:
        for m in _compartments(top):
            if waveform and isinstance(m, S4SphereGaussianPhaseApproximation):
                continue
            missing = [p for p in getattr(m, '_required_acquisition_parameters', ())
                       if p in _SCALAR_TIMING and getattr(acquisition_scheme, p, None) is None]
            if missing:
                raise NotImplementedError(
                    "{}: the JAX forward of {} needs {} of the scheme, which this scheme does not carry (a waveform "
                    "or b-tensor scheme); the NumPy route evaluates it from the waveform. Use solver='brute2fine', or "
                    "a PGSE scheme.".format(route, type(m).__name__, ', '.join(missing)))
