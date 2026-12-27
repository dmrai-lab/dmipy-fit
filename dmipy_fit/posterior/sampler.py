"""The sampler: adaptive Metropolis whose adaptation ends with the burn-in.

**Why this one.** A random-walk Metropolis kernel with a Gaussian proposal needs two numbers the user should not
have to give: the proposal's shape and its size. Both are learnt from the chains during the burn-in (Haario, Saksman &
Tamminen 2001, Bernoulli 7:223, the proposal covariance from the history of the chain; Roberts & Rosenthal 2009,
J Comput Graph Stat 18:349, its ``2.38^2 / d`` scaling; Andrieu & Thoms 2008, Stat Comput 18:343, the Robbins-Monro
tuning of the scale to the acceptance rate 0.234, or 0.44 in one dimension, Roberts, Gelman & Gilks 1997, Ann Appl
Probab 7:110). **The adaptation stops at the end of the burn-in**: from then on the kernel is fixed, so the draws that
are kept come from a plain Markov chain with a stationary target, with no adaptation bias to argue about. The chains
are independent of one another (each its own start and random numbers), which the split R-hat needs; an
affine-invariant ensemble (Goodman & Weare 2010) would need ``>= 2 d`` walkers per voxel that are not independent
chains, and the posteriors here are small (``d`` of 2 to about 10) with one model call per chain and step.

The proposal covariance is re-estimated at fixed checkpoints from the second half of the burn-in so far (the part
after the start has been forgotten), pooled over the chains, up to three quarters of the burn-in; the last quarter
re-tunes the scale only.
"""
import numpy as np

__all__ = ["adaptive_metropolis"]

_INIT_STEP = 0.3     # proposal standard deviation per working coordinate before any adaptation
_COV_UPDATES = 20    # number of covariance checkpoints in the first three quarters of the burn-in
_FLIP_EVERY = 5      # every 5th iteration is an antipodal flip of one orientation block, when there is one
_RM_EXPONENT = 0.6   # Robbins-Monro step (t + 1) ** -0.6, in (0.5, 1] as the theory asks


def adaptive_metropolis(logp, u0, rngs, *, n_burn, n_draws, thin, flip_blocks=()):
    """Run ``chains`` independent chains in each of ``V`` problems at once.

    Parameters
    ----------
    logp : callable ``(V, C, d) -> (target, report)``, each ``(V, C)``: the log density of the target in the working
        coordinates, and a second quantity stored with every draw (the log posterior in the native units).
    u0 : ``(V, C, d)`` starts, with finite ``target``.
    rngs : ``V`` ``numpy.random.Generator``, one per problem: a problem's draws do not depend on the others.
    n_burn : iterations of adaptation, discarded.
    flip_blocks : column slices of ``u`` that are three-vectors of an orientation. Every ``_FLIP_EVERY``-th iteration
        is not a random-walk step but a flip ``z -> -z`` of one block chosen at random: an involution, accepted with
        ``min(1, pi(-z) / pi(z))``, so it keeps the target (as every kernel of a fixed cycle does). It lets a chain
        cross between the two antipodal modes of an orientation whose signal is symmetric (a stick, a cylinder); where
        the posterior is not symmetric it is rejected and costs one model call.
    n_draws, thin : ``n_draws`` states are kept, every ``thin``-th iteration after the burn-in.

    Returns
    -------
    dict with ``draws (V, C, n_draws, d)``, ``target`` and ``report`` ``(V, C, n_draws)``, ``acceptance (V, C)`` (over
    the iterations after the burn-in), ``kernel_scale (V,)`` and ``kernel_cholesky (V, d, d)``: the kernel used from
    the end of the burn-in on, unchanged for every kept draw.
    """
    V, C, d = u0.shape
    n_iter = n_burn + n_draws * thin
    # one stream per kind of random number and problem, so that the first iterations do not depend on how many follow
    streams = [g.spawn(3) for g in rngs]
    Z = np.stack([sg[0].standard_normal((n_iter, C, d)) for sg in streams])
    LU = np.log(np.stack([sg[1].random((n_iter, C)) for sg in streams]))
    pick = np.stack([sg[2].integers(0, max(len(flip_blocks), 1), size=n_iter) for sg in streams])
    target_acc = 0.44 if d == 1 else 0.234
    base = 2.38 / np.sqrt(d)
    log_s = np.full(V, np.log(_INIT_STEP / base))
    chol = np.tile(np.eye(d), (V, 1, 1))
    u = u0.copy()
    tgt, rep = logp(u)
    hist = np.empty((n_burn, V, C, d))
    out_u = np.empty((V, C, n_draws, d))
    out_t = np.empty((V, C, n_draws))
    out_r = np.empty((V, C, n_draws))
    accepted = np.zeros((V, C))
    n_walk_kept = 0
    k = 0
    cov_end = (3 * n_burn) // 4
    every = max(1, cov_end // _COV_UPDATES)
    for t in range(n_iter):
        flip = bool(flip_blocks) and t % _FLIP_EVERY == _FLIP_EVERY - 1
        if flip:
            prop = u.copy()
            for b, block in enumerate(flip_blocks):
                chosen = pick[:, t] == b
                prop[chosen, :, block] = -u[chosen][:, :, block]
        else:
            step = (base * np.exp(log_s))[:, None, None] * np.einsum("vij,vcj->vci", chol, Z[:, t])
            prop = u + step
        tgt_p, rep_p = logp(prop)
        with np.errstate(invalid="ignore"):
            log_ratio = tgt_p - tgt
            accept = LU[:, t] < log_ratio
        accept &= np.isfinite(tgt_p)
        u = np.where(accept[..., None], prop, u)
        tgt = np.where(accept, tgt_p, tgt)
        rep = np.where(accept, rep_p, rep)
        if t < n_burn:
            hist[t] = u
            if flip:
                continue
            alpha = np.where(np.isfinite(log_ratio), np.exp(np.minimum(log_ratio, 0.0)), 0.0).mean(axis=1)
            log_s = log_s + (t + 1.0) ** -_RM_EXPONENT * (alpha - target_acc)
            n_seen = t + 1
            if n_seen <= cov_end and n_seen % every == 0 and (n_seen // 2) * C >= 5 * d:
                chol = _update_cholesky(hist[n_seen // 2:n_seen], chol)
        else:
            if not flip:
                accepted += accept
                n_walk_kept += 1
            if (t - n_burn + 1) % thin == 0:
                out_u[:, :, k] = u
                out_t[:, :, k] = tgt
                out_r[:, :, k] = rep
                k += 1
    return {"draws": out_u, "target": out_t, "report": out_r, "acceptance": accepted / max(n_walk_kept, 1),
            "kernel_scale": base * np.exp(log_s), "kernel_cholesky": chol}


def _update_cholesky(window, previous):
    """Cholesky factor of the covariance of ``window`` ``(T, V, C, d)`` pooled over T and C; ``previous`` where the
    window does not move (a stuck chain gives a zero covariance)."""
    T, V, C, d = window.shape
    x = window.transpose(1, 0, 2, 3).reshape(V, T * C, d)
    xc = x - x.mean(axis=1, keepdims=True)
    cov = np.einsum("vnd,vne->vde", xc, xc) / (T * C - 1.0)
    scale = np.trace(cov, axis1=1, axis2=2) / d
    cov = cov + (1e-6 * scale + 1e-300)[:, None, None] * np.eye(d)
    new = previous.copy()
    for v in np.flatnonzero(scale > 1e-12):
        try:
            new[v] = np.linalg.cholesky(cov[v])
        except np.linalg.LinAlgError:
            pass
    return new
