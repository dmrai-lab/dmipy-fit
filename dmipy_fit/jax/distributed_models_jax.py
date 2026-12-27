"""JAX implementations of Watson- and Bingham-distributed forward models.

Two strategies are available and selected automatically at factory time:

SH convolution (fast, default when acquisition_scheme is supplied)
------------------------------------------------------------------
Mirrors the original dmipy CPU path:

    1. Evaluate Watson/Bingham PDF on the 362-vertex hemisphere to get a
       spherical function (SF).
    2. Project SF → SH via the precomputed pseudo-inverse (static matmul).
    3. Evaluate each inner model at 10 z-axis-aligned angles (the RH
       sampling scheme) and project those to rotational harmonics (RH).
    4. SH convolution: element-wise multiply dist_sh by rh_inner broadcast
       to each coefficient, scaled by sqrt(4π/(2l+1)).
    5. Reconstruct per-shell: shell_sh_mat @ convolved_sh.

All matrices in steps 2–5 are precomputed at factory time (static).
Runtime cost: O(362) exp + a few small matmuls — no vmap over 362
full forward evals.

Numerical integration (fallback for unsupported inner models)
-------------------------------------------------------------
Original implementation: jax.vmap evaluates the inner model at 362
hemisphere directions, weights by the ODF, and sums.  Used when the inner
model has no JAX RH function (e.g. C2/C3/C4 cylinders).

Normalization (SH path):
    unnorm_sf = exp(kappa * (n·mu)^2) on 362 vertices
    dist_sh   = inv_sh_mat @ unnorm_sf                  # (N_sh,)
    Normalise: dist_sh /= dist_sh[0] * sqrt(4π)
    (l=0 coeff of a unit-integral ODF equals 1/sqrt(4π))
"""

import numpy as np
import jax
import jax.numpy as jnp
from dmipy_analytic.jax import gaussian as jgaussian
from dmipy_analytic.jax import relaxation as jrelaxation

from .jax_compat import unitsphere2cart_1d_jax

# ---------------------------------------------------------------------------
# Hemisphere quadrature (shared by both strategies)
# ---------------------------------------------------------------------------

def _hemisphere_vertices_jax():
    """The stored hemisphere of the symmetric 724-point sphere as a jnp array (362, 3)."""
    from ..utils.sh_basis import positivity_hemisphere
    return jnp.array(positivity_hemisphere())


_HEMI_VERTS_JAX = None


def _get_hemi_verts():
    global _HEMI_VERTS_JAX
    if _HEMI_VERTS_JAX is None:
        _HEMI_VERTS_JAX = _hemisphere_vertices_jax()
    return _HEMI_VERTS_JAX


def hemisphere_rule(degree):
    """``(nodes (n, 3), weights (n,))``: a product Gauss-Legendre rule on the hemisphere ``z > 0`` that is exact for
    a polynomial of the given ``degree`` in the direction, for any axis. Every integrand of the orientation average
    is even in the direction (an encoding is quadratic in it, a Watson or Bingham density is axial), so the
    hemisphere carries the sphere's integral."""
    n_nodes = int(degree) // 2 + 1
    n_nodes += n_nodes % 2                       # an even count: the nodes come in pairs +-z
    z, w = np.polynomial.legendre.leggauss(n_nodes)
    z, w = z[z > 0], w[z > 0]
    n_phi = int(degree) + 1
    n_phi += n_phi % 2                           # even: phi -> phi + pi maps the grid onto itself (the pairing +-n)
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    sin_t = np.sqrt(1.0 - z ** 2)
    nodes = np.stack([np.outer(sin_t, np.cos(phi)), np.outer(sin_t, np.sin(phi)),
                      np.outer(z, np.ones(n_phi))], axis=-1).reshape(-1, 3)
    weights = np.repeat(w, n_phi) * (2.0 * np.pi / n_phi)
    return nodes, weights


_RULE_DEGREE_MAX = 400


def encoding_shape_rule(model_obj, acquisition_scheme):
    """The orientation rule of a Watson or Bingham model on a scheme with a non-linear encoding.

    The degree is what the sharpest density of the declared ranges and the strongest encoding the scheme carries need
    (the integrand is ``exp(kappa_total (n.mu)^2) * exp(-n^T M n)``, an entire function of that effective order): the
    rule is exact for a polynomial of that degree and converges geometrically beyond it.
    """
    dist = model_obj.distribution
    odi_min = float(np.min(dist.parameter_ranges['odi'])) * float(np.max(dist.parameter_scales['odi']))
    kappa = 1.0 / np.tan(odi_min * np.pi / 2.0)
    if 'beta_fraction' in dist.parameter_ranges:
        kappa *= 1.0 + float(np.max(dist.parameter_ranges['beta_fraction']))
    lam = 0.0
    for m in model_obj.models:
        base = getattr(m, 'model', m)                    # an occupancy-gated compartment: its diffusion model
        for name, rng in base.parameter_ranges.items():
            if name.startswith('lambda'):
                lam = max(lam, float(np.max(rng)) * float(np.max(base.parameter_scales[name])))
    exponent = float(np.max(np.trace(np.asarray(acquisition_scheme.btensor()), axis1=1, axis2=2))) * lam
    total = kappa + exponent
    degree = int(np.ceil(total + 10.0 * np.sqrt(total + 1.0) + 12.0))
    return hemisphere_rule(min(degree, _RULE_DEGREE_MAX))


# ---------------------------------------------------------------------------
# Rotation matrix helpers (Bingham second axis) — unchanged
# ---------------------------------------------------------------------------

def _rotation_matrix_100_to_xyz_jax(x, y, z):
    y2 = y ** 2
    z2 = z ** 2
    yz = y * z
    denom = y2 + z2
    safe_denom = jnp.where(denom > 1e-30, denom, jnp.ones_like(denom))
    return jnp.array([
        [x,  -y,  -z],
        [y,   (x * y2 + z2) / safe_denom,  ((x - 1.) * yz) / safe_denom],
        [z,   ((x - 1.) * yz) / safe_denom,  (y2 + x * z2) / safe_denom],
    ])


def _rotation_matrix_100_to_theta_phi_jax(theta, phi):
    sin_t, cos_t = jnp.sin(theta), jnp.cos(theta)
    sin_p, cos_p = jnp.sin(phi),   jnp.cos(phi)
    return _rotation_matrix_100_to_xyz_jax(
        sin_t * cos_p, sin_t * sin_p, cos_t)


def _rotation_matrix_around_100_jax(psi):
    cos_p, sin_p = jnp.cos(psi), jnp.sin(psi)
    return jnp.array([
        [1.,  0.,    0.   ],
        [0.,  cos_p, -sin_p],
        [0.,  sin_p,  cos_p],
    ])


def _rotation_matrix_100_to_theta_phi_psi_jax(theta, phi, psi):
    R1 = _rotation_matrix_100_to_theta_phi_jax(theta, phi)
    R2 = _rotation_matrix_around_100_jax(psi)
    return jnp.dot(R1, R2)


# ---------------------------------------------------------------------------
# SH convolution helpers (factory-time, numpy)
# ---------------------------------------------------------------------------

def _build_sh_conv_arrays(max_sh_order):
    """Build per-SH-coefficient order index and convolution scale vectors.

    For SH order n, all (2n+1) coefficients share the same RH index (n//2)
    and the same convolution scale sqrt(4π/(2n+1)).

    Returns
    -------
    order_rh_idx : np.ndarray, shape (N_sh,), int
        For each SH coefficient, the index into the RH array (0 = l=0, 1 = l=2, …)
    conv_scales : np.ndarray, shape (N_sh,), float
        sqrt(4π/(2n+1)) broadcast to every coefficient in order n.
    """
    order_rh_idx = []
    conv_scales  = []
    rh_idx = 0
    for n in range(0, max_sh_order + 1, 2):
        n_coef = 2 * n + 1
        order_rh_idx.extend([rh_idx] * n_coef)
        conv_scales.extend([np.sqrt(4.0 * np.pi / (2 * n + 1))] * n_coef)
        rh_idx += 1
    return np.array(order_rh_idx, dtype=np.int32), np.array(conv_scales)


# ---------------------------------------------------------------------------
# JAX RH functions for supported inner models
# (evaluate model at z-axis mu=[0,0] on the 10-point RH scheme)
# ---------------------------------------------------------------------------

def _c1stick_rh_fn(b_shell, cos_sq_rh, _sin_sq_rh, params):
    """C1Stick at z-axis: exp(-b * lambda_par * cos²θ)."""
    return jgaussian.stick_squared_cosine(b_shell, cos_sq_rh, params['lambda_par'])


def _g2zeppelin_rh_fn(b_shell, cos_sq_rh, sin_sq_rh, params):
    """G2Zeppelin at z-axis: exp(-b*(lambda_par*cos²θ + lambda_perp*sin²θ))."""
    return jgaussian.zeppelin_squared_cosines(b_shell, cos_sq_rh, sin_sq_rh,
                                              params['lambda_par'], params['lambda_perp'])


def _g1ball_rh_fn(b_shell, cos_sq_rh, _sin_sq_rh, params):
    """G1Ball: isotropic → constant across angles."""
    return jgaussian.ball(b_shell, params['lambda_iso']) * jnp.ones_like(cos_sq_rh)


# Map from model class to RH function
from ..signal_models.gaussian_models import G1Ball, G2Zeppelin
from ..signal_models.cylinder_models import C1Stick, C4CylinderGaussianPhaseApproximation

_JAX_RH_FNS = {
    G1Ball:      _g1ball_rh_fn,
    C1Stick:     _c1stick_rh_fn,
    G2Zeppelin:  _g2zeppelin_rh_fn,
}


def _c4cylinder_closed_form_rh(inner_model, acquisition_scheme, max_sh_order):
    """The closed-form harmonics of the Gaussian-phase cylinder: ``(shell_rh)(shell_entry, params) -> (N_rh,)``.

    The kernel along the gradient is ``exp(-b lambda_par t^2) exp(-beta (1 - t^2))`` (see
    ``C4CylinderGaussianPhaseApproximation.rotational_harmonics_representation``), summed by Gauss-Legendre with the
    nodes of ``jax.kernel_rh_jax`` for the largest exponent the scheme and the parameter ranges allow.
    """
    from .kernel_rh_jax import kernel_rh_jax, kernel_rh_nodes, pgse_exponent_across_jax
    lambda_max = max(float(inner_model.parameter_ranges['lambda_par'][1]) * 1e-9, inner_model.diffusion_perpendicular)
    t, weighted = kernel_rh_nodes(float(np.max(acquisition_scheme.shell_bvalues)) * lambda_max, max_sh_order // 2 + 1)
    D, gamma = float(inner_model.diffusion_perpendicular), float(inner_model.gyromagnetic_ratio)

    def shell_rh(entry, params):
        beta = pgse_exponent_across_jax(entry['g'], entry['delta'], entry['Delta'], params['diameter'], D, gamma)
        return kernel_rh_jax(entry['b'] * params['lambda_par'], beta, t, weighted)[:entry['N_rh']]
    return shell_rh


def _gaussian_closed_form_rh(inner_model, acquisition_scheme, max_sh_order):
    """The closed-form harmonics of a stick (``across`` = 0) or a zeppelin: kernel ``exp(-b lambda_par t^2 - b
    lambda_perp (1 - t^2))``, the Gauss-Legendre sum of ``jax.kernel_rh_jax`` (the sampled harmonics it replaces
    were the ten-angle fit the numpy models dropped for ``gaussian_kernel_rh``)."""
    from .kernel_rh_jax import kernel_rh_jax, kernel_rh_nodes
    zeppelin = 'lambda_perp' in inner_model.parameter_ranges
    lambda_max = float(inner_model.parameter_ranges['lambda_par'][1]) * 1e-9
    if zeppelin:
        lambda_max = max(lambda_max, float(inner_model.parameter_ranges['lambda_perp'][1]) * 1e-9)
    t, weighted = kernel_rh_nodes(float(np.max(acquisition_scheme.shell_bvalues)) * lambda_max, max_sh_order // 2 + 1)

    def shell_rh(entry, params):
        across = entry['b'] * params['lambda_perp'] if zeppelin else 0.0
        return kernel_rh_jax(entry['b'] * params['lambda_par'], across, t, weighted)[:entry['N_rh']]
    return shell_rh


_JAX_CLOSED_FORM_RH = {C4CylinderGaussianPhaseApproximation: _c4cylinder_closed_form_rh,
                       C1Stick: _gaussian_closed_form_rh, G2Zeppelin: _gaussian_closed_form_rh}


def _shell_rh_function(inner_model, acquisition_scheme, max_sh_order, cos_sq_rh, sin_sq_rh):
    """``(entry, params) -> (N_rh,)``: one inner model's rotational harmonics of a shell, in closed form where the
    model has one and by the angular samples otherwise."""
    closed = _JAX_CLOSED_FORM_RH.get(type(inner_model))
    if closed is not None:
        return closed(inner_model, acquisition_scheme, max_sh_order)
    rh_fn = _JAX_RH_FNS[type(inner_model)]

    def shell_rh(entry, params):
        return jnp.dot(entry['inv_rh_mat'], rh_fn(entry['b'], cos_sq_rh, sin_sq_rh, params))[:entry['N_rh']]
    return shell_rh


def _all_inner_models_have_rh(model_obj):
    """Return True iff every inner model has a JAX RH function."""
    return all(type(m) in _JAX_RH_FNS or type(m) in _JAX_CLOSED_FORM_RH for m in model_obj.models)


# ---------------------------------------------------------------------------
# SH-based Watson distributed factory
# ---------------------------------------------------------------------------

def build_watson_sh_jax_fn(model_obj, acquisition_scheme):
    """Build an SH-convolution JAX forward function for SD1WatsonDistributed.

    Uses the precomputed shell_sh_matrices and inverse_rh_matrix from
    acquisition_scheme to evaluate the convolution via static matmuls,
    avoiding 362 full inner-model evaluations.

    Parameters
    ----------
    model_obj : SD1WatsonDistributed
    acquisition_scheme : DmipyAcquisitionScheme

    Returns
    -------
    fn : callable (scheme_jax, params_dist) -> jnp.array (N_meas,)
    """
    from ..distributions.distributions import inverse_sh_matrix_kernel

    hemi_verts = _get_hemi_verts()                       # (362, 3), static

    # Maximum SH order across all DWI shells
    max_sh_order = max(
        int(acquisition_scheme.shell_sh_orders[idx])
        for idx in acquisition_scheme.unique_dwi_indices
    )

    # ODF → SH projection matrix  (N_sh_max × 362)
    inv_sh_mat_jax = jnp.array(inverse_sh_matrix_kernel[max_sh_order])

    # Per-coefficient RH index and convolution scale
    order_rh_idx_np, conv_scales_np = _build_sh_conv_arrays(max_sh_order)
    order_rh_idx_jax = jnp.array(order_rh_idx_np)   # (N_sh_max,)
    conv_scales_jax  = jnp.array(conv_scales_np)     # (N_sh_max,)

    # RH sampling: cos²θ and sin²θ at 10 z-axis angles
    rh_scheme  = acquisition_scheme.rotational_harmonics_scheme
    rh_thetas  = np.linspace(0.0, np.pi / 2.0, rh_scheme.Nsamples)
    cos_sq_rh_jax = jnp.array(np.cos(rh_thetas) ** 2)   # (10,)
    sin_sq_rh_jax = 1.0 - cos_sq_rh_jax                  # (10,)

    # Per-DWI-shell static data
    shell_entries = []
    for shell_idx in acquisition_scheme.unique_dwi_indices:
        sh_order = int(acquisition_scheme.shell_sh_orders[shell_idx])
        N_sh     = int((sh_order + 2) * (sh_order + 1) // 2)
        N_rh     = sh_order // 2 + 1
        b_shell  = float(acquisition_scheme.shell_bvalues[shell_idx])
        indices  = np.where(acquisition_scheme.shell_indices == shell_idx)[0]
        shell_entries.append({
            'b':           b_shell,
            'g':           None if acquisition_scheme.shell_gradient_strengths is None else float(acquisition_scheme.shell_gradient_strengths[shell_idx]),
            'delta':       None if acquisition_scheme.shell_delta is None else float(acquisition_scheme.shell_delta[shell_idx]),
            'Delta':       None if acquisition_scheme.shell_Delta is None else float(acquisition_scheme.shell_Delta[shell_idx]),
            'N_sh':        N_sh,
            'N_rh':        N_rh,
            'indices':     jnp.array(indices, dtype=jnp.int32),
            'shell_sh_mat':jnp.array(
                acquisition_scheme.shell_sh_matrices[shell_idx]),   # (N_meas_shell, N_sh)
            'inv_rh_mat':  jnp.array(
                rh_scheme.inverse_rh_matrix[sh_order]),              # (N_rh, 10)
        })

    # Watson distribution parameter keys
    watson_mu_key  = model_obj._inverted_parameter_map[(model_obj.distribution, 'mu')]
    watson_odi_key = model_obj._inverted_parameter_map[(model_obj.distribution, 'odi')]

    # Inner model data
    inner_models     = model_obj.models
    inner_rh_fns     = [_shell_rh_function(m, acquisition_scheme, max_sh_order, cos_sq_rh_jax, sin_sq_rh_jax)
                        for m in inner_models]
    inner_param_maps = []
    for m in inner_models:
        pm = [(lp, model_obj._inverted_parameter_map[(m, lp)])
              for lp in m.parameter_ranges
              if m.parameter_types[lp] != 'orientation']
        inner_param_maps.append(pm)

    has_pv   = len(inner_models) > 1
    pv_names = list(model_obj.partial_volume_names) if has_pv else []

    N_meas = acquisition_scheme.number_of_measurements

    def watson_sh_fn(scheme_jax, params_dist):
        params_dist = model_obj.add_linked_parameters_to_parameters(params_dist)

        # Step 1: Watson ODF → SH coefficients
        mu      = params_dist[watson_mu_key]
        odi     = params_dist[watson_odi_key]
        mu_cart = unitsphere2cart_1d_jax(mu)
        kappa   = 1.0 / jnp.tan(odi * jnp.pi / 2.0)
        cos_sq  = jnp.dot(hemi_verts, mu_cart) ** 2     # (362,)
        sf_unnorm = jnp.exp(kappa * cos_sq)              # (362,)
        dist_sh   = jnp.dot(inv_sh_mat_jax, sf_unnorm)  # (N_sh_max,)
        # Normalise: the l=0,m=0 coeff of a unit-sphere-integral ODF is 1/√(4π)
        dist_sh   = dist_sh / (dist_sh[0] * jnp.sqrt(4.0 * jnp.pi))

        # Steps 2–5: per-shell, per-inner-model convolution with T2
        E = jnp.ones(N_meas)
        TE_arr = scheme_jax.get('TE')

        for entry in shell_entries:
            N_sh   = entry['N_sh']

            remaining_vf = jnp.array(1.0)
            E_shell = jnp.zeros(len(entry['indices']))
            for i, (inner_model, rh_fn, pm) in enumerate(
                    zip(inner_models, inner_rh_fns, inner_param_maps)):
                inner_p = {lp: params_dist[dp] for lp, dp in pm}
                if has_pv and i < len(inner_models) - 1:
                    pv           = params_dist[pv_names[i]]
                    vf           = remaining_vf * pv
                    remaining_vf = remaining_vf - vf
                else:
                    vf = remaining_vf

                rh_inner = rh_fn(entry, inner_p)                              # (N_rh,)

                # Per-inner-model SH convolution
                rh_per_coef  = rh_inner[order_rh_idx_jax[:N_sh]]
                convolved_sh = dist_sh[:N_sh] * rh_per_coef * conv_scales_jax[:N_sh]
                E_inner_shell = jnp.dot(entry['shell_sh_mat'], convolved_sh)

                # Apply T2 weighting: exp(-TE/T2) factored out of spherical integral
                T2_val = inner_p.get('T2')
                if T2_val is not None and TE_arr is not None:
                    TE_shell = TE_arr[entry['indices']]
                    t2_factor = jnp.where(
                        jnp.isfinite(T2_val), jrelaxation.transverse_decay(TE_shell, T2_val), 1.0)
                    E_inner_shell = E_inner_shell * t2_factor

                E_shell = E_shell + vf * E_inner_shell

            E = E.at[entry['indices']].set(E_shell)

        return E

    return watson_sh_fn


# ---------------------------------------------------------------------------
# SH-based Bingham distributed factory
# ---------------------------------------------------------------------------

def build_bingham_sh_jax_fn(model_obj, acquisition_scheme):
    """Build an SH-convolution JAX forward function for SD2BinghamDistributed.

    Same structure as the Watson SH factory; only the ODF weights differ.
    """
    from ..distributions.distributions import inverse_sh_matrix_kernel

    hemi_verts = _get_hemi_verts()

    max_sh_order = max(
        int(acquisition_scheme.shell_sh_orders[idx])
        for idx in acquisition_scheme.unique_dwi_indices
    )
    inv_sh_mat_jax = jnp.array(inverse_sh_matrix_kernel[max_sh_order])

    order_rh_idx_np, conv_scales_np = _build_sh_conv_arrays(max_sh_order)
    order_rh_idx_jax = jnp.array(order_rh_idx_np)
    conv_scales_jax  = jnp.array(conv_scales_np)

    rh_scheme     = acquisition_scheme.rotational_harmonics_scheme
    rh_thetas     = np.linspace(0.0, np.pi / 2.0, rh_scheme.Nsamples)
    cos_sq_rh_jax = jnp.array(np.cos(rh_thetas) ** 2)
    sin_sq_rh_jax = 1.0 - cos_sq_rh_jax

    shell_entries = []
    for shell_idx in acquisition_scheme.unique_dwi_indices:
        sh_order = int(acquisition_scheme.shell_sh_orders[shell_idx])
        N_sh     = int((sh_order + 2) * (sh_order + 1) // 2)
        N_rh     = sh_order // 2 + 1
        b_shell  = float(acquisition_scheme.shell_bvalues[shell_idx])
        indices  = np.where(acquisition_scheme.shell_indices == shell_idx)[0]
        shell_entries.append({
            'b':           b_shell,
            'g':           None if acquisition_scheme.shell_gradient_strengths is None else float(acquisition_scheme.shell_gradient_strengths[shell_idx]),
            'delta':       None if acquisition_scheme.shell_delta is None else float(acquisition_scheme.shell_delta[shell_idx]),
            'Delta':       None if acquisition_scheme.shell_Delta is None else float(acquisition_scheme.shell_Delta[shell_idx]),
            'N_sh':        N_sh,
            'N_rh':        N_rh,
            'indices':     jnp.array(indices, dtype=jnp.int32),
            'shell_sh_mat':jnp.array(
                acquisition_scheme.shell_sh_matrices[shell_idx]),
            'inv_rh_mat':  jnp.array(
                rh_scheme.inverse_rh_matrix[sh_order]),
        })

    bingham_mu_key           = model_obj._inverted_parameter_map[
        (model_obj.distribution, 'mu')]
    bingham_psi_key          = model_obj._inverted_parameter_map[
        (model_obj.distribution, 'psi')]
    bingham_odi_key          = model_obj._inverted_parameter_map[
        (model_obj.distribution, 'odi')]
    bingham_beta_fraction_key = model_obj._inverted_parameter_map[
        (model_obj.distribution, 'beta_fraction')]

    inner_models     = model_obj.models
    inner_rh_fns     = [_shell_rh_function(m, acquisition_scheme, max_sh_order, cos_sq_rh_jax, sin_sq_rh_jax)
                        for m in inner_models]
    inner_param_maps = []
    for m in inner_models:
        pm = [(lp, model_obj._inverted_parameter_map[(m, lp)])
              for lp in m.parameter_ranges
              if m.parameter_types[lp] != 'orientation']
        inner_param_maps.append(pm)

    has_pv   = len(inner_models) > 1
    pv_names = list(model_obj.partial_volume_names) if has_pv else []

    N_meas = acquisition_scheme.number_of_measurements

    def bingham_sh_fn(scheme_jax, params_dist):
        params_dist = model_obj.add_linked_parameters_to_parameters(params_dist)

        # Step 1: Bingham ODF → SH coefficients
        mu            = params_dist[bingham_mu_key]
        psi           = params_dist[bingham_psi_key]
        odi           = params_dist[bingham_odi_key]
        beta_fraction = params_dist[bingham_beta_fraction_key]

        mu_cart = unitsphere2cart_1d_jax(mu)
        kappa   = 1.0 / jnp.tan(odi * jnp.pi / 2.0)
        beta    = beta_fraction * kappa

        R       = _rotation_matrix_100_to_theta_phi_psi_jax(mu[0], mu[1], psi)
        mu_beta = jnp.dot(R, jnp.array([0.0, 1.0, 0.0]))

        cos_sq1   = jnp.dot(hemi_verts, mu_cart)  ** 2   # (362,)
        cos_sq2   = jnp.dot(hemi_verts, mu_beta)  ** 2   # (362,)
        sf_unnorm = jnp.exp(kappa * cos_sq1 + beta * cos_sq2)
        dist_sh   = jnp.dot(inv_sh_mat_jax, sf_unnorm)
        dist_sh   = dist_sh / (dist_sh[0] * jnp.sqrt(4.0 * jnp.pi))

        # Steps 2–5: per-shell, per-inner-model convolution with T2
        E = jnp.ones(N_meas)
        TE_arr = scheme_jax.get('TE')

        for entry in shell_entries:
            N_sh = entry['N_sh']

            remaining_vf = jnp.array(1.0)
            E_shell = jnp.zeros(len(entry['indices']))
            for i, (inner_model, rh_fn, pm) in enumerate(
                    zip(inner_models, inner_rh_fns, inner_param_maps)):
                inner_p = {lp: params_dist[dp] for lp, dp in pm}
                if has_pv and i < len(inner_models) - 1:
                    pv           = params_dist[pv_names[i]]
                    vf           = remaining_vf * pv
                    remaining_vf = remaining_vf - vf
                else:
                    vf = remaining_vf

                rh_inner = rh_fn(entry, inner_p)

                # Per-inner-model SH convolution
                rh_per_coef  = rh_inner[order_rh_idx_jax[:N_sh]]
                convolved_sh = dist_sh[:N_sh] * rh_per_coef * conv_scales_jax[:N_sh]
                E_inner_shell = jnp.dot(entry['shell_sh_mat'], convolved_sh)

                # Apply T2 weighting: exp(-TE/T2) factored out of spherical integral
                T2_val = inner_p.get('T2')
                if T2_val is not None and TE_arr is not None:
                    TE_shell = TE_arr[entry['indices']]
                    t2_factor = jnp.where(
                        jnp.isfinite(T2_val), jrelaxation.transverse_decay(TE_shell, T2_val), 1.0)
                    E_inner_shell = E_inner_shell * t2_factor

                E_shell = E_shell + vf * E_inner_shell

            E = E.at[entry['indices']].set(E_shell)

        return E

    return bingham_sh_fn


# ---------------------------------------------------------------------------
# Numerical integration fallback
# ---------------------------------------------------------------------------

def _signal_along_direction(model_obj, inner_jax_fns_dict):
    """``signal_at(scheme_jax, n_meas, params_dist, n_k)``: the inner models' volume-fraction-weighted signal with
    the fibre axis along the unit vector ``n_k`` -- the integrand of the numerical orientation integral."""
    inner_models     = model_obj.models
    inner_jax_fns    = [inner_jax_fns_dict[m] for m in inner_models]
    inner_param_maps = []
    for inner_model in inner_models:
        pm = []
        for lp in inner_model.parameter_ranges:
            if inner_model.parameter_types[lp] != 'orientation':
                full = model_obj._inverted_parameter_map[(inner_model, lp)]
                pm.append((lp, full))
        inner_param_maps.append(pm)

    has_pv   = len(inner_models) > 1
    pv_names = list(model_obj.partial_volume_names) if has_pv else []

    def signal_at(scheme_jax, N_meas, params_dist, n_k):
        theta_k = jnp.arccos(jnp.clip(n_k[2], -1.0, 1.0))
        phi_k   = jnp.arctan2(n_k[1], n_k[0])
        mu_k    = jnp.stack([theta_k, phi_k])

        E = jnp.zeros(N_meas)
        remaining_vf = jnp.array(1.0)
        for i, (inner_model, inner_fn, pm) in enumerate(
                zip(inner_models, inner_jax_fns, inner_param_maps)):
            inner_p = {'mu': mu_k}
            for (local_name, dist_name) in pm:
                inner_p[local_name] = params_dist[dist_name]

            if has_pv and i < len(inner_models) - 1:
                pv           = params_dist[pv_names[i]]
                vf           = remaining_vf * pv
                remaining_vf = remaining_vf - vf
            else:
                vf = remaining_vf

            E = E + vf * inner_fn(scheme_jax, inner_p)
        return E

    return signal_at


def _orientation_rule(rule):
    """``(nodes, weights)`` of the numerical orientation integral: the stored 362-vertex hemisphere with equal weights
    (the default), or the ``rule`` given (see :func:`hemisphere_rule`)."""
    if rule is None:
        verts = _get_hemi_verts()
        return verts, jnp.ones(verts.shape[0])
    nodes, weights = rule
    return jnp.asarray(nodes), jnp.asarray(weights)


def build_watson_distributed_jax_fn(model_obj, inner_jax_fns_dict, rule=None):
    """Numerical-integration Watson forward function (fallback).

    Used when inner models lack JAX RH functions (e.g. C2/C3/C4 cylinders).
    """
    hemi_verts_jax, node_weights = _orientation_rule(rule)

    watson_mu_key  = model_obj._inverted_parameter_map[(model_obj.distribution, 'mu')]
    watson_odi_key = model_obj._inverted_parameter_map[(model_obj.distribution, 'odi')]

    signal_at = _signal_along_direction(model_obj, inner_jax_fns_dict)

    def watson_distributed_fn(scheme_jax, params_dist):
        params_dist = model_obj.add_linked_parameters_to_parameters(params_dist)

        mu      = params_dist[watson_mu_key]
        odi     = params_dist[watson_odi_key]
        mu_cart = unitsphere2cart_1d_jax(mu)
        kappa   = 1.0 / jnp.tan(odi * jnp.pi / 2.0)
        cos_sq  = jnp.dot(hemi_verts_jax, mu_cart) ** 2
        w_unnorm = jnp.exp(kappa * cos_sq)
        w_unnorm = w_unnorm * node_weights
        weights  = w_unnorm / jnp.sum(w_unnorm)

        N_meas = scheme_jax['bvalues'].shape[0]

        all_signals = jax.vmap(lambda n_k: signal_at(scheme_jax, N_meas, params_dist, n_k))(hemi_verts_jax)
        return jnp.dot(weights, all_signals)

    return watson_distributed_fn


def build_bingham_distributed_jax_fn(model_obj, inner_jax_fns_dict, rule=None):
    """Numerical-integration Bingham forward function (fallback)."""
    hemi_verts_jax, node_weights = _orientation_rule(rule)

    bingham_mu_key           = model_obj._inverted_parameter_map[
        (model_obj.distribution, 'mu')]
    bingham_psi_key          = model_obj._inverted_parameter_map[
        (model_obj.distribution, 'psi')]
    bingham_odi_key          = model_obj._inverted_parameter_map[
        (model_obj.distribution, 'odi')]
    bingham_beta_fraction_key = model_obj._inverted_parameter_map[
        (model_obj.distribution, 'beta_fraction')]

    signal_at = _signal_along_direction(model_obj, inner_jax_fns_dict)

    def bingham_distributed_fn(scheme_jax, params_dist):
        params_dist = model_obj.add_linked_parameters_to_parameters(params_dist)

        mu            = params_dist[bingham_mu_key]
        psi           = params_dist[bingham_psi_key]
        odi           = params_dist[bingham_odi_key]
        beta_fraction = params_dist[bingham_beta_fraction_key]

        mu_cart = unitsphere2cart_1d_jax(mu)
        kappa   = 1.0 / jnp.tan(odi * jnp.pi / 2.0)
        beta    = beta_fraction * kappa

        R        = _rotation_matrix_100_to_theta_phi_psi_jax(mu[0], mu[1], psi)
        mu_beta  = jnp.dot(R, jnp.array([0.0, 1.0, 0.0]))

        cos_sq1  = jnp.dot(hemi_verts_jax, mu_cart)  ** 2
        cos_sq2  = jnp.dot(hemi_verts_jax, mu_beta)  ** 2
        w_unnorm = jnp.exp(kappa * cos_sq1 + beta * cos_sq2)
        w_unnorm = w_unnorm * node_weights
        weights  = w_unnorm / jnp.sum(w_unnorm)

        N_meas = scheme_jax['bvalues'].shape[0]

        all_signals = jax.vmap(lambda n_k: signal_at(scheme_jax, N_meas, params_dist, n_k))(hemi_verts_jax)
        return jnp.dot(weights, all_signals)

    return bingham_distributed_fn
