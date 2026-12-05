"""A bounded Levenberg-Marquardt least-squares solver, vectorised over starts and voxels with ``jax.vmap``.

Every start of every voxel (or bootstrap replicate) is one problem of one compiled solve, so a whole image, or a
thousand bootstrap replicates of a fit, is fitted in one call on CPU or GPU. The iteration is Levenberg's damped
Gauss-Newton step with Marquardt's diagonal scaling (Levenberg K (1944), Q. Appl. Math. 2:164-168; Marquardt DW
(1963), J. Soc. Ind. Appl. Math. 11:431-441), projected onto the box of the bounds:

- step ``dx`` solves ``(J^T J + mu diag(J^T J)) dx = -J^T r`` over the FREE coordinates; a coordinate at a bound
  whose gradient pushes outward is held fixed for the step;
- the trial point is clipped to the bounds and accepted only if it lowers the cost ``0.5 sum r^2``; on acceptance
  ``mu`` is divided by 3, on rejection multiplied by 4 (within ``[1e-15, 1e15]``), starting at ``1e-3``;
- a fixed number of iterations (no convergence test: the shape of the computation is static); the cost never rises.

Marquardt's diagonal scaling makes the step invariant to the scale of each parameter, as ``x_scale='jac'`` does in
SciPy's ``least_squares``. The best start of each problem is the one of lowest cost (the first on ties).

:func:`levenberg_marquardt_fit` fits a dmipy-fit model with it: the model's own JAX forward
(:func:`~dmipy_fit.jax.multicompartment_jax.build_mc_forward_fn`, or ``build_mc_sm_forward_fn`` for a
spherical-mean model), its free parameters, bounds and scales (:func:`~dmipy_fit.optimizers.multistart_least_squares.
free_parameters`) and the start sets of :mod:`dmipy_fit.optimizers.multistart_least_squares`. Everything runs in
float64.
"""
import numpy as np
import jax
import jax.numpy as jnp

__all__ = ["projected_levenberg_marquardt", "best_of_starts", "run_chunked", "model_signal_function",
           "levenberg_marquardt_fit"]


def projected_levenberg_marquardt(residual, lower, upper, iterations=400):
    """``solve(x0, args) -> (x, cost)``: the bounded Levenberg-Marquardt iteration of this module on
    ``residual(x, args) -> (n,)``, ``cost = 0.5 sum residual^2``, ``lower <= x <= upper``. Pure JAX: vmap and jit
    it (:func:`best_of_starts` does both)."""
    lo, hi = jnp.asarray(lower), jnp.asarray(upper)

    def solve(x0, args):
        f = lambda x: residual(x, args)
        cost = lambda x: 0.5 * jnp.sum(f(x) ** 2)

        def body(_, state):
            x, c, mu = state
            r = f(x)
            J = jax.jacfwd(f)(x)
            g = J.T @ r
            A = J.T @ J
            d = jnp.diag(A)
            d = jnp.maximum(d, 1e-14 * jnp.max(d) + 1e-300)
            free = ~(((x <= lo) & (g > 0)) | ((x >= hi) & (g < 0)))
            fm = free.astype(x.dtype)
            Af = A * fm[:, None] * fm[None, :] + jnp.diag(mu * d * fm + (1.0 - fm))
            dx = jnp.linalg.solve(Af, -g * fm)
            xt = jnp.clip(x + dx, lo, hi)
            ct = cost(xt)
            ok = jnp.isfinite(ct) & (ct < c)
            return (jnp.where(ok, xt, x), jnp.where(ok, ct, c),
                    jnp.where(ok, jnp.maximum(mu / 3.0, 1e-15), jnp.minimum(mu * 4.0, 1e15)))
        x, c, _ = jax.lax.fori_loop(0, iterations, body, (x0, cost(x0), jnp.asarray(1e-3, x0.dtype)))
        return x, c
    return solve


def best_of_starts(solve):
    """``fn(x0s (N, S, p), args (N, ...)) -> (x (N, p), cost (N,))``: ``solve`` from each of the ``S`` starts of
    each of the ``N`` problems, keeping the start of lowest cost (the first on ties); jit-compiled."""
    def one(x0s, args):
        xs, cs = jax.vmap(solve, in_axes=(0, None))(x0s, args)
        k = jnp.argmin(cs)
        return xs[k], cs[k]
    return jax.jit(jax.vmap(one, in_axes=(0, 0)))


def run_chunked(fn, X0, ARGS, chunk):
    """``fn`` of :func:`best_of_starts` over ``N`` problems in chunks of ``chunk`` (one compiled shape: the last
    chunk is padded with repeats of its first row). Returns numpy ``(x (N, p), cost (N,))``."""
    xs, cs = [], []
    n = X0.shape[0]
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        pad = chunk - (sl.stop - sl.start)
        x0, a = X0[sl], ARGS[sl]
        if pad:
            x0 = np.concatenate([x0, np.repeat(x0[:1], pad, 0)])
            a = np.concatenate([a, np.repeat(a[:1], pad, 0)])
        x, c = fn(jnp.asarray(x0), jnp.asarray(a))
        xs.append(np.asarray(x)[: sl.stop - sl.start])
        cs.append(np.asarray(c)[: sl.stop - sl.start])
    return np.concatenate(xs), np.concatenate(cs)


def model_signal_function(model, acquisition_scheme):
    """``signal(x) -> (n_meas,)``: the JAX forward of ``model`` on ``acquisition_scheme`` as a function of its free
    parameters in the optimiser's units (fixed and linked parameters resolved as the model defines them). Call it
    with ``jax_enable_x64`` on."""
    from ..core.modeling_framework import MultiCompartmentSphericalMeanModel
    from ..optimizers.multistart_least_squares import free_parameters
    from .multicompartment_jax import build_mc_forward_fn, build_mc_sm_forward_fn
    names, _, _, sc = free_parameters(model)
    if list(names) != list(model.parameter_names):
        raise ValueError("levenberg_marquardt_fit fits every parameter of the model's vector; a parameter with "
                         "parameter_optimization_flags False is not supported (fix it with set_fixed_parameter)")
    if isinstance(model, MultiCompartmentSphericalMeanModel):
        forward = build_mc_sm_forward_fn(model, acquisition_scheme, broadcast=True)
    else:
        forward = build_mc_forward_fn(model, acquisition_scheme)
    scales = jnp.asarray(sc)
    return lambda x: forward(x * scales)


def levenberg_marquardt_fit(model, acquisition_scheme, data, starts=None, n_random=6, seed=0, extra_starts=None,
                            iterations=400, chunk=1024):
    """Fit ``model`` to every voxel of ``data`` with the batched bounded Levenberg-Marquardt solver.

    The problem is that of :func:`~dmipy_fit.optimizers.multistart_least_squares.multistart_least_squares` (same
    parameters, bounds, scales, starts and best-of-starts rule); only the solver differs: ``iterations`` fixed
    projected Levenberg-Marquardt steps instead of SciPy's trust-region-reflective method, all starts and voxels at
    once.

    Parameters
    ----------
    model : a ``MultiCompartmentModel`` or ``MultiCompartmentSphericalMeanModel`` with a JAX forward and scalar free
        parameters; fixed and linked parameters (including fixed volume fractions and chained links) are honoured.
    acquisition_scheme : the scheme of ``data``.
    data : ``(..., n_meas)``, scaled as the model's signal (b0 = 1 for a diffusion-only model; a b0 row then adds
        nothing to the residual).
    starts : ``(n_starts, n_free)`` (optimiser's units), shared by all voxels; default
        :func:`~dmipy_fit.optimizers.multistart_least_squares.exchange_starts`.
    n_random, seed : ``n_random`` uniform starts per voxel from one ``default_rng(seed)``, drawn voxel after voxel.
    extra_starts : ``(..., n_free)``, one more start per voxel, tried last.
    iterations, chunk : the fixed iteration count; voxels per compiled call.

    Returns
    -------
    :class:`~dmipy_fit.optimizers.multistart_least_squares.MultiStartFit`.
    """
    from ..optimizers.multistart_least_squares import (free_parameters, exchange_starts, random_starts,
                                                         _result, _clip)
    names, lo, hi, sc = free_parameters(model)
    if starts is None:
        starts = exchange_starts(model)
    starts = np.atleast_2d(np.asarray(starts, float))
    data = np.asarray(data, float)
    shape = data.shape[:-1]
    Y = data.reshape(-1, data.shape[-1])
    n = len(Y)
    rng = np.random.default_rng(seed)
    rnd = np.array([random_starts(model, n_random, rng) for _ in range(n)]).reshape(n, n_random, len(names))
    X0 = np.concatenate([np.broadcast_to(starts, (n,) + starts.shape), rnd], 1)
    if extra_starts is not None:
        X0 = np.concatenate([X0, np.asarray(extra_starts, float).reshape(n, 1, len(names))], 1)
    X0 = _clip(X0, lo, hi)
    with jax.enable_x64(True):
        signal = model_signal_function(model, acquisition_scheme)
        fn = best_of_starts(projected_levenberg_marquardt(lambda x, y: signal(x) - y, lo, hi, iterations))
        X, C = run_chunked(fn, X0, Y, min(chunk, max(n, 1)))
    return _result(model, acquisition_scheme, names, sc, X, 2.0 * C, shape)
