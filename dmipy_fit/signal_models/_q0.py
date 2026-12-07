"""The timings of a q = 0 row.

A measurement with no diffusion weighting (b = 0, q = 0) has no diffusion time: its attenuation is exactly 1 for
every diffusion model, whatever ``delta``, ``Delta`` or ``tau`` the acquisition states on that row (an acquisition
reader may state none, NaN, or any value there). A forward whose closed form reads a timing per row therefore reads,
on the q = 0 rows, the stand-in timing below instead of the stated one: the form then evaluates its own q = 0 limit
(``exp(-0) = 1``, a Karger signal of zero exponents = 1, ...) and the stated timing never enters it.

The substitution is elementwise and keeps every array's shape, so the q > 0 rows are computed by exactly the same
operations as before, and on finite stated timings the q = 0 rows give the same value as before (the forms are
independent of the timing at q = 0). The JAX twins use ``jnp.where``, jit-safe (no data-dependent shape).
"""
import numpy as np

# The stand-in PGSE timing of a q = 0 row (s): any finite pair with 0 < delta < Delta does, it never reaches a
# q > 0 row. tau = Delta - delta / 3 is the matching effective diffusion time.
Q0_DELTA = 0.01
Q0_BIG_DELTA = 0.03
Q0_TAU = Q0_BIG_DELTA - Q0_DELTA / 3.


def q0_rows(bvalues):
    """The rows with no diffusion weighting, ``b == 0`` exactly (a b0 *shell* of small nonzero b keeps its timing)."""
    return np.asarray(bvalues) == 0


def q0_safe(bvalues, timing, stand_in):
    """``timing`` with its q = 0 rows replaced by ``stand_in``; ``None`` and a scalar timing pass through (a scalar
    states one timing for every row, which the q > 0 rows read)."""
    if timing is None or np.ndim(timing) == 0:
        return timing
    timing = np.asarray(timing, dtype=float)
    q0 = q0_rows(bvalues)
    if q0.shape != timing.shape or not q0.any():
        return timing
    return np.where(q0, stand_in, timing)


def q0_safe_pgse(bvalues, delta, Delta):
    """``(delta, Delta)`` with the q = 0 rows on the stand-in timing."""
    return q0_safe(bvalues, delta, Q0_DELTA), q0_safe(bvalues, Delta, Q0_BIG_DELTA)


def q0_safe_jax(bvalues, timing, stand_in):
    """The JAX twin of :func:`q0_safe`: ``jnp.where(b == 0, stand_in, timing)``, shape-preserving and jit-safe."""
    import jax.numpy as jnp
    if timing is None or jnp.ndim(timing) == 0 or jnp.shape(timing) != jnp.shape(bvalues):
        return timing
    timing = jnp.asarray(timing)
    return jnp.where(jnp.asarray(bvalues) == 0, jnp.asarray(stand_in, timing.dtype), timing)


def q0_safe_pgse_jax(bvalues, delta, Delta):
    """``(delta, Delta)`` with the q = 0 rows on the stand-in timing (JAX)."""
    return q0_safe_jax(bvalues, delta, Q0_DELTA), q0_safe_jax(bvalues, Delta, Q0_BIG_DELTA)
