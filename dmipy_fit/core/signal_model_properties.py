import math

import numpy as np

from ..utils.construct_observation_matrix import construct_model_based_A_matrix
from ..utils.sh_analytical import gauss_legendre, legendre_table

# The kernel of an axially symmetric compartment along a gradient at angle theta to its axis is a function of
# t = cos(theta) with a width of about 1 / sqrt(b lambda) in t (lambda the largest diffusivity along the axis).
# Its harmonics are Gauss-Legendre sums in t over ``2 (10 + ceil(5 sqrt(b lambda))) / 2`` nodes on t > 0 (the kernel is
# even): at least ten, as many as the ten samples they replace, and more as the kernel narrows. For the Gaussian kernels
# (entire functions of t) this rule holds the harmonics to a relative 1e-9 up to b lambda = 700, checked in the
# tests against 3000 nodes; beyond it the harmonics are refused by name instead of returned.
RH_DIFFUSIVITY_BOUND = 3e-9      # m^2/s, the upper end of every model's parameter range for lambda
RH_MAX_B_LAMBDA = 700.0


def quadrature_nodes(b_lambda):
    """``(t, w)``: the positive Gauss-Legendre nodes in ``t = cos(theta)`` and their weights doubled (even kernels), for a
    kernel of exponent ``b lambda`` (see above)."""
    n_half = max(10, (10 + int(math.ceil(5.0 * math.sqrt(max(float(b_lambda), 0.0)))) + 1) // 2)
    t, w = gauss_legendre(2 * n_half)
    return t[n_half:], 2.0 * w[n_half:]


def zonal_harmonics_by_quadrature(evaluate, acquisition_scheme, owner, sh_order=None, *, diffusivity=None):
    """The rotational harmonics, shape ``(n_dwi_shells, sh_order // 2 + 1)``, of a kernel ``evaluate(rh_scheme)``
    (the signal of a z-aligned compartment at the quadrature angles of every shell, ``n_shells x n_nodes`` values).

    ``sh_order`` defaults to the largest order of the shells. A kernel whose exponent ``b lambda`` exceeds
    :data:`RH_MAX_B_LAMBDA` for the largest shell is refused by name, with the b it holds up to.
    """
    shells = acquisition_scheme.unique_dwi_indices
    b_max = float(np.max(acquisition_scheme.shell_bvalues[shells]))
    lam = RH_DIFFUSIVITY_BOUND if diffusivity is None else float(diffusivity)
    if b_max * lam > RH_MAX_B_LAMBDA:
        raise ValueError(
            "{}: the rotational harmonics of the kernel are quadrature-resolved up to b * lambda = {:g}; b = {:g} "
            "s/m^2 with lambda = {:g} m^2/s is {:.0f}. They hold up to b = {:g} s/m^2 for this diffusivity.".format(
                owner, RH_MAX_B_LAMBDA, b_max, lam, b_max * lam, RH_MAX_B_LAMBDA / lam))
    t, w = quadrature_nodes(b_max * lam)
    key = len(t)
    cache = acquisition_scheme.__dict__.setdefault('_quadrature_rh_schemes', {})
    if key not in cache:
        from .acquisition_scheme import RotationalHarmonicsAcquisitionScheme
        cache[key] = RotationalHarmonicsAcquisitionScheme(acquisition_scheme, thetas=np.arccos(t))
    rh_scheme = cache[key]
    rh_scheme.rotational_harmonics_scheme = rh_scheme    # a distributed model evaluated on it asks for its own harmonics
    E = np.asarray(evaluate(rh_scheme), dtype=float).reshape(-1, rh_scheme.Nsamples)
    if sh_order is None:
        sh_order = max(rh_scheme.shell_sh_orders.values())
    degrees = tuple(range(0, int(sh_order) + 1, 2))
    # P_l at the positive nodes: the Gauss-Legendre table of the full rule, second half
    table = legendre_table(2 * len(t), degrees)[:, len(t):]
    scale = 2.0 * np.pi * np.sqrt((2.0 * np.array(degrees) + 1.0) / (4.0 * np.pi))
    weights = (scale[:, None] * table * w).T
    return E @ weights


def largest_diffusivity(kwargs):
    """The largest of the keyword values whose name contains ``lambda`` (m^2/s), or ``None`` where the model gives none."""
    values = [float(np.max(v)) for k, v in kwargs.items()
              if 'lambda' in k and v is not None and np.size(v) > 0]
    return max(values) if values else None


class AnisotropicSignalModelProperties:
    def __init__(self):
        pass

    def __call__(self):
        raise NotImplementedError()

    def rotational_harmonics_representation(
            self, acquisition_scheme, **kwargs):
        r""" The rotational harmonics of the model, such that Y_lm = Yl0.
        Axis aligned with z-axis to be used as kernel for spherical
        convolution. Returns an array with rotational harmonics for each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        rh_array : array, shape(Nshells, N_rh_coef),
            Rotational harmonics coefficients for each shell.
        """
        kwargs.update({getattr(self, 'mu_param', 'mu'): [0., 0.]})   # a distributed model names its own axis
        sh_order = kwargs.pop('sh_order', None)    # the highest order asked for; by default the shells' own
        return zonal_harmonics_by_quadrature(
            lambda rh_scheme: self(rh_scheme, **kwargs), acquisition_scheme, type(self).__name__, sh_order,
            diffusivity=largest_diffusivity({**{k: getattr(self, k, None) for k in ('lambda_par', 'lambda_perp')},
                                            **kwargs}))

    def spherical_mean(self, acquisition_scheme, **kwargs):
        """
        Estimates spherical mean for every shell in acquisition scheme.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        E_mean : float,
            spherical mean of the model for every acquisition shell.
        """
        E_mean = np.ones_like(acquisition_scheme.shell_bvalues)
        rh_array = self.rotational_harmonics_representation(
            acquisition_scheme, **kwargs)
        E_mean[acquisition_scheme.unique_dwi_indices] = (
            rh_array[:, 0] / (2 * np.sqrt(np.pi))
        )
        return E_mean

    def convolution_kernel_matrix(self, acquisition_scheme, lmax, **kwargs):
        """Constructs the multi-shell observation matrix from spherical_harmonics
        to DWIs. Follows the notation of Eq. (2) in [1]_.

        The dmipy acquisition_scheme object contains all the information on
        which DWIs belong to which acquisition shells, what are the maximum
        spherical harmonics order used for each shell, and the observation
        matrix that maps the DWIs of each shell to a spherical harmonics
        representation.

        The dmipy model must be have all parameters fixed to be able to
        generate the rotational harmonics of each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
                An acquisition scheme that has been instantiated using dmipy.
        lmax: even positive integer,
            even maximum spherical harmonics order of the to-be-estimated FOD.

        Returns
        -------
        Ams: array of size (N_DWIs, N_sh_coef),
            observation matrix to map spherical harmonics to DWIs.

        References
        ----------
        .. [1] Jeurissen, Ben, et al. "Multi-tissue constrained spherical
            deconvolution for improved analysis of multi-shell diffusion MRI
            data." NeuroImage 103 (2014): 411-426.
        """
        model_rh = self.rotational_harmonics_representation(
            acquisition_scheme, **kwargs)
        return construct_model_based_A_matrix(
            acquisition_scheme, model_rh, lmax)


class IsotropicSignalModelProperties:
    def __init__(self):
        pass

    def __call__(self):
        raise NotImplementedError()

    def rotational_harmonics_representation(
            self, acquisition_scheme, **kwargs):
        r""" The rotational harmonics of the model, such that Y_lm = Yl0.
        Axis aligned with z-axis to be used as kernel for spherical
        convolution. Returns an array with rotational harmonics for each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        rh_array : array, shape(Nshells, N_rh_coef),
            Rotational harmonics coefficients for each shell.
        """
        rh_scheme = acquisition_scheme.rotational_harmonics_scheme
        E_kernel_sf = self(rh_scheme, **kwargs)
        E_reshaped = E_kernel_sf.reshape([-1, rh_scheme.Nsamples])
        rh_array = np.zeros((len(E_reshaped), 1))

        for i, sh_order in enumerate(rh_scheme.shell_sh_orders):
            rh_array[i, :sh_order // 2 + 1] = (
                np.dot(
                    rh_scheme.inverse_rh_matrix[0],
                    E_reshaped[i])
            )
        return rh_array

    def spherical_mean(self, acquisition_scheme, **kwargs):
        """
        Estimates spherical mean for every shell in acquisition scheme.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        E_mean : float,
            spherical mean of the model for every acquisition shell.
        """
        return self(acquisition_scheme.spherical_mean_scheme, **kwargs)

    def convolution_kernel_matrix(self, acquisition_scheme, lmax, **kwargs):
        """Constructs the multi-shell observation matrix from spherical_harmonics
        to DWIs. Follows the notation of Eq. (2) in [1]_.

        The dmipy acquisition_scheme object contains all the information on
        which DWIs belong to which acquisition shells, what are the maximum
        spherical harmonics order used for each shell, and the observation
        matrix that maps the DWIs of each shell to a spherical harmonics
        representation.

        The dmipy model must be have all parameters fixed to be able to
        generate the rotational harmonics of each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
                An acquisition scheme that has been instantiated using dmipy.
        lmax: even positive integer,
            even maximum spherical harmonics order of the to-be-estimated FOD.

        Returns
        -------
        Ams: array of size (N_DWIs, N_sh_coef),
            observation matrix to map spherical harmonics to DWIs.

        References
        ----------
        .. [1] Jeurissen, Ben, et al. "Multi-tissue constrained spherical
            deconvolution for improved analysis of multi-shell diffusion MRI
            data." NeuroImage 103 (2014): 411-426.
        """

        model_rh = self.rotational_harmonics_representation(
            acquisition_scheme, **kwargs)

        Ncoef = int((lmax + 2) * (lmax + 1) // 2)
        Ams = np.zeros([acquisition_scheme.number_of_measurements, Ncoef])

        Ams[:, :1] = construct_model_based_A_matrix(
            acquisition_scheme, model_rh, 0)
        return Ams
