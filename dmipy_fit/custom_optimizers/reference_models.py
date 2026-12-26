"""Reference implementations of multicompartment diffusion MRI models.

Every factory function returns a **top-level** MultiCompartmentModel or
MultiCompartmentSphericalMeanModel — the only types that have a ``.fit()``
method and can be evaluated with ``model(acquisition_scheme, **params)``.

Sub-models (SD1WatsonDistributed, X0GeneralizedKarger, DD1GammaDistributed,
…) are used as building blocks *inside* the top-level model.

Lines-of-Code (LoC) counts the non-blank, non-comment, non-docstring lines
inside the function body needed to create a callable, configured model.

COMPLETE MODEL TABLE
====================
Model                               LoC  Category        Key reference
---------------------------------   ---  --------------  -----------------------------------------------
A1  ball()                            1  Isotropic       Stejskal & Tanner 1965, JCP 42
A2  zeppelin()                        1  Anisotropic     Basser et al. 1994, Biophys J 66
A3  temporal_zeppelin()               1  Time-dep        Novikov et al. 2019, NMR Biomed 32
B1  ball_and_stick()                  1  2-comp WM       Behrens et al. 2003, MRM 50
B2  ball_and_zeppelin()               1  2-comp WM       Panagiotaki et al. 2012, NeuroImage 59
B3  stick_tortuous_zeppelin()         5  SM special case Novikov et al. 2019, NMR Biomed 32
B4  free_water_elimination()          3  Free water      Pasternak et al. 2009, MRM 62
B5  ivim()                            3  Perfusion       Le Bihan et al. 1988, Radiology 168
C1  noddi()                           9  ODF dispersion  Zhang et al. 2012, NeuroImage 61
C2  bingham_noddi()                   9  ODF dispersion  Tariq et al. 2016, NeuroImage 133
C3  noddida()                         5  ODF dispersion  Jelescu et al. 2016, NMR Biomed 29
C4  mcsmt()                           5  Spherical mean  Kaden et al. 2016, NeuroImage 139
E1  charmed()                         7  Cylinder        Assaf & Basser 2005, NeuroImage 27
E2  axcaliber()                       4  Cylinder diam   Assaf et al. 2008, MRM 59
E3  active_ax()                       5  Cylinder diam   Alexander et al. 2010, NeuroImage 52
F1  verdict()                         3  Soma/sphere     Panagiotaki et al. 2014, Cancer Res 74
F2  sandi()                           4  Soma/neurite    Palombo et al. 2020, NeuroImage 215
F3  impulsed()                        3  Soma/tumour     Xu et al. 2019, Magn Reson Med
G1  nexi()                            1  Exchange/SM     Jelescu et al. 2022, NeuroImage 256
G2  karger_two_compartment()          3  Exchange        Kärger 1985, Adv Colloid Interface Sci 23
G3  fexi()                            4  Exchange        Lasič et al. 2011, MRM 66
G4  sandix()                          2  Exchange+soma   Olesen et al. 2022, NeuroImage 251
G5  exchange_impulsed()               3  Exchange+soma   Shi et al. 2025, Magn Reson Imaging
H1  temporal_zeppelin_model()         3  Time-dep WM     Novikov et al. 2019, NMR Biomed 32
I1  mte_ball_stick()                  3  Relaxometry     Gong et al. 2020, NeuroImage 217
I2  mte_noddi()                       9  Relaxometry     Gong et al. 2020, NeuroImage 217
I3  mte_sandi()                       5  Relaxometry     ISMRM 2023 abstract #0766
I4  wmti()                            5  Kurtosis-WM     Fieremans et al. 2011, NeuroImage 58
I6  mte_impulsed()                    3  Relaxometry     Jiang et al. 2025, MRM

Total: 29 models, 8 categories


IMPORTANT — WHAT IS NOT HERE
=============================
The following model families cannot be directly expressed with the
dmipy-fit building blocks (they require tensor distributions, spectral
bases, or non-Gaussian cumulant expansions) and are therefore omitted:

- DTI / DKI / WMTI*  : tensor/cumulant phenomenology, not biophysical MCM
  (*WMTI-derived biophysical parameters can be estimated post-hoc from DKI
  fits, but the WMTI model structure itself is a simple SM — see I4 wmti())
- QTI / DIVIDE / μFA : diffusion tensor distributions; encode with b-tensor,
  not fit with compartment models
- RSI / DBSI          : basis-spectrum (continuous linear dictionary)
- MT-CSD / MT-MCM    : requires tissue response functions + SH framework
- Myelin water MRI   : multi-exponential T2 spectrum, not diffusion model
- SMEX               : finite-pulse Kärger — handled analytically in
  dmipy_fit.signal_models.exchange_models._karger_propagator_se/ste


USAGE EXAMPLE
=============
>>> from dmipy_fit.custom_optimizers.reference_models import noddi, nexi, sandi
>>> from dmipy_fit.data.saved_acquisition_schemes import wu_minn_hcp_acquisition_scheme
>>> scheme = wu_minn_hcp_acquisition_scheme()
>>> model = noddi()
>>> print(model.parameter_names)
>>> fit = model.fit(scheme, data)
>>> print(fit.fitted_parameters)
"""

import numpy as np

from dmipy_fit.signal_models.gaussian_models import (
    G1Ball,
    G2Zeppelin,
    G3TemporalZeppelin,
)
from dmipy_fit.signal_models.cylinder_models import (
    C1Stick,
    C3CylinderCallaghanApproximation,
)
from dmipy_fit.signal_models.sphere_models import (
    S1Dot,
    S4SphereGaussianPhaseApproximation,
)
from dmipy_fit.signal_models.attenuation import (
    OccupancyGatedModel,
    TransverseRelaxation,
)
from dmipy_fit.signal_models.exchange_models import (
    X0GeneralizedKarger, X1NEXI,
)
from dmipy_fit.distributions.distribute_models import (
    SD1WatsonDistributed,
    SD2BinghamDistributed,
    DD1GammaDistributed,
)
from dmipy_fit.distributions.distributions import kappa2odi
from dmipy_fit.core.modeling_framework import (
    MultiCompartmentModel,
    MultiCompartmentSphericalMeanModel,
)

# ---------------------------------------------------------------------------
# Physical constants (published default values)
# ---------------------------------------------------------------------------
_Da   = 1.7e-9    # m²/s  intra-axonal/neurite diffusivity (NODDI, NEXI, …)
_Dcsf = 3.0e-9   # m²/s  cerebrospinal-fluid free diffusivity
_Din  = 1.58e-9   # m²/s  intra-cellular diffusivity (IMPULSED default)
_D_SOMA = 3.0e-9  # m²/s  soma diffusivity of SANDI (free water at 37 C, Palombo et al. 2020)
_KAPPA_MAX_BINGHAM = 64.   # Tariq et al. 2016: kappa, beta <= 64


# ===========================================================================
# A. Single-compartment Gaussian models
# ===========================================================================

def ball():
    """Isotropic Gaussian (single ADC).

    Stejskal & Tanner 1965, Journal of Chemical Physics 42
    doi:10.1063/1.1695690
    """
    return MultiCompartmentModel([G1Ball()])


def zeppelin():
    """Axially symmetric Gaussian (DTI-like, single fascicle).

    Basser, Mattiello & LeBihan 1994, Biophysical Journal 66
    doi:10.1016/S0006-3495(94)80775-1
    """
    return MultiCompartmentModel([G2Zeppelin()])


def temporal_zeppelin():
    """Anisotropic compartment with structural-disorder time dependence.

    D_par(t) = D_inf + A / sqrt(t).  Sensitive to axon packing disorder.

    Novikov, Fieremans, Jespersen & Kiselev 2019, NMR in Biomedicine 32
    doi:10.1002/nbm.3998
    """
    return MultiCompartmentModel([G3TemporalZeppelin()])


# ===========================================================================
# B. Two-compartment white matter models
# ===========================================================================

def ball_and_stick():
    """Isotropic Ball + zero-radius Stick (intra-axonal), one shared diffusivity.

    S/S0 = f exp(-b d (g.n)^2) + (1 - f) exp(-b d): the stick and the ball
    share the single diffusivity d (parameter ``C1Stick_1_lambda_par``), as in
    Eqs. 12-13 of the paper.

    Behrens et al. 2003, Magnetic Resonance in Medicine 50
    doi:10.1002/mrm.10609
    """
    mcm = MultiCompartmentModel([C1Stick(), G1Ball()])
    mcm.set_equal_parameter('C1Stick_1_lambda_par', 'G1Ball_1_lambda_iso')
    return mcm


def ball_and_zeppelin():
    """Isotropic Ball + anisotropic Zeppelin (tissue DTI tensor).

    Panagiotaki et al. 2012, NeuroImage 59
    doi:10.1016/j.neuroimage.2011.09.081
    """
    return MultiCompartmentModel([G2Zeppelin(), G1Ball()])


def stick_tortuous_zeppelin():
    """Intra-axonal Stick + tortuous extra-axonal Zeppelin.

    The dispersion-free, tortuosity-constrained special case of the Standard
    Model (Novikov et al. 2019, Eqs. 3.4-3.5), not the Standard Model itself.
    The Standard Model has an orientation distribution and at least four free
    scalars (f, D_a, D_e_par, D_e_perp); this model has a single orientation
    (a delta-function ODF) and one diffusivity: D_e_par = D_a (shared
    lambda_par) and the tortuosity link D_e_perp = D_a x (1 - f_intra).
    Orientation is shared between the compartments.

    Novikov, Fieremans, Jespersen & Kiselev 2019, NMR in Biomedicine 32
    doi:10.1002/nbm.3998
    Szafer, Zhong & Gore 1995, MRM 33 (tortuosity), doi:10.1002/mrm.1910330702
    """
    mcm = MultiCompartmentModel([C1Stick(), G2Zeppelin()])
    mcm.set_tortuous_parameter(          # must come before set_equal_parameter
        'G2Zeppelin_1_lambda_perp',
        'C1Stick_1_lambda_par',
        'partial_volume_0',
        'partial_volume_1',
    )
    mcm.set_equal_parameter('C1Stick_1_mu', 'G2Zeppelin_1_mu')
    mcm.set_equal_parameter('C1Stick_1_lambda_par', 'G2Zeppelin_1_lambda_par')
    return mcm


def free_water_elimination():
    """Tissue Zeppelin + fixed free-water Ball (D_iso = 3.0e-9 m²/s).

    Removes CSF partial-volume contamination from DTI maps.

    Differs from the published model: Pasternak et al. 2009 take the tissue
    compartment to be a full diffusion tensor (six parameters; free-water
    fraction, D_iso = 3.0e-9 m²/s), restated as S0[f exp(-b D_iso) + (1 - f)
    exp(-b g^T D g)] in Neto Henriques et al. 2017 (secondary source; the 2009
    equations were not read). The package has no full-tensor Gaussian
    compartment, so the tissue here is an axially symmetric Zeppelin, which
    cannot represent two distinct radial eigenvalues (an example in
    tests/test_catalog_audit_batch1.py leaves an rms residual of about 4e-2).

    Pasternak, Sochen, Gur, Intrator & Assaf 2009, MRM 62
    doi:10.1002/mrm.22055
    """
    mcm = MultiCompartmentModel([G2Zeppelin(), G1Ball()])
    mcm.set_fixed_parameter('G1Ball_1_lambda_iso', _Dcsf)
    return mcm


def ivim():
    """IVIM: tissue diffusion + vascular pseudo-diffusion.

    Blood pseudo-diffusion D* fixed at 7×10⁻⁹ m²/s;
    tissue ADC optimisation range [0.5, 6]×10⁻⁹ m²/s.

    Le Bihan et al. 1988, Radiology 168
    doi:10.1148/radiology.168.2.3393671
    """
    mcm = MultiCompartmentModel([G1Ball(), G1Ball()])
    mcm.set_fixed_parameter('G1Ball_2_lambda_iso', 7e-9)
    mcm.set_parameter_optimization_bounds('G1Ball_1_lambda_iso', [0.5e-9, 6e-9])
    return mcm


# ===========================================================================
# C. Orientation-dispersion models
# ===========================================================================

def noddi():
    """NODDI: Watson-dispersed Stick + tortuous Zeppelin + CSF Ball.

    Published defaults: D_a = 1.7×10⁻⁹ m²/s (fixed), D_csf = 3.0×10⁻⁹ m²/s
    (fixed), tortuosity D_e_perp = D_a × (1 − f_intra).

    Differs from Zhang et al. 2012 Eq. 4, which takes the extracellular signal
    as the exponential of the ODF-averaged tensor, exp(-b g^T <D> g). Here the
    extracellular signal is the ODF average of the per-orientation zeppelin
    signals, the Watson-bundle design of this package (it keeps the volume
    fractions nested for the optimizer). The two differ by 4.5e-3 to 7.3e-3 of
    S0 for ODI 0.1-0.7 (nu_ic 0.6, nu_iso 0.2, b = 1-3 ms/um^2).

    Zhang, Schneider, Wheeler-Kingshott & Alexander 2012, NeuroImage 61
    doi:10.1016/j.neuroimage.2012.03.072
    """
    bundle = SD1WatsonDistributed(models=[C1Stick(), G2Zeppelin()])
    bundle.set_tortuous_parameter(       # tortuosity before set_equal
        'G2Zeppelin_1_lambda_perp',
        'G2Zeppelin_1_lambda_par',
        'partial_volume_0',
    )
    bundle.set_equal_parameter('G2Zeppelin_1_lambda_par', 'C1Stick_1_lambda_par')
    bundle.set_fixed_parameter('G2Zeppelin_1_lambda_par', _Da)
    mcm = MultiCompartmentModel([bundle, G1Ball()])
    mcm.set_fixed_parameter('G1Ball_1_lambda_iso', _Dcsf)
    return mcm


def bingham_noddi():
    """Bingham-NODDI: Bingham-dispersed Stick + tortuous Zeppelin + CSF Ball.

    Extends NODDI with anisotropic orientation spread (ODI + beta_fraction)
    for fanning/bending fascicles. The concentration kappa is bounded by 64 as
    in the paper (odi >= (2/pi) arctan(1/64)).

    Differs from Tariq et al. 2016 Eqs. 4-5, which take the extra-neurite
    signal as the exponential of the ODF-averaged tensor. Here the
    extracellular signal is the ODF average of the per-orientation zeppelin
    signals, the Bingham-bundle design of this package (it keeps the volume
    fractions nested for the optimizer). For the cases tested (ODI 0.3,
    beta_fraction 0.5 and 0.9, nu_ic 0.6, nu_iso 0.2, b = 1-3 ms/um^2) the two
    differ by 7.3e-3 and 7.4e-3 of S0 (4.5e-3 to 7.3e-3 for NODDI).

    Tariq, Schneider, Alexander, Gandini Wheeler-Kingshott & Zhang 2016,
    NeuroImage 133, doi:10.1016/j.neuroimage.2016.01.046
    """
    bundle = SD2BinghamDistributed(models=[C1Stick(), G2Zeppelin()])
    bundle.set_tortuous_parameter(
        'G2Zeppelin_1_lambda_perp',
        'G2Zeppelin_1_lambda_par',
        'partial_volume_0',
    )
    bundle.set_equal_parameter('G2Zeppelin_1_lambda_par', 'C1Stick_1_lambda_par')
    bundle.set_fixed_parameter('G2Zeppelin_1_lambda_par', _Da)
    mcm = MultiCompartmentModel([bundle, G1Ball()])
    mcm.set_fixed_parameter('G1Ball_1_lambda_iso', _Dcsf)
    mcm.set_parameter_optimization_bounds(
        'SD2BinghamDistributed_1_SD2Bingham_1_odi',
        [kappa2odi(_KAPPA_MAX_BINGHAM), 0.99])
    return mcm


def noddida():
    """NODDIDA: Watson-dispersed Stick + Zeppelin, no CSF, three free diffusivities.

    S/S0 = f A_stick(D_a, kappa) + (1 - f) A_zeppelin(D_e_par, D_e_perp, kappa)
    with a Watson ODF (Jelescu et al. 2016, Eq. 2). D_a, D_e_par and D_e_perp
    are free in [0, 4] um^2/ms, with no tortuosity link and no equality of
    D_a and D_e_par (the constraints of NODDI that NODDIDA removes), and the
    model has no isotropic compartment. The concentration bound is this
    package's odi range (kappa <= 31.8); the paper's bound on kappa was not
    read.

    The bundle is built as in :func:`noddi`, so the extracellular signal is the
    ODF average of per-orientation zeppelin signals, not the exponential of the
    averaged tensor of Eq. 2 (the design difference documented at
    :func:`noddi`); for f = 0.5, D_a = 2.1, D_e_par = 1.4, D_e_perp = 0.6
    um^2/ms and ODI 0.1-0.7 it is 6.0e-3 to 9.8e-3 of S0 at b = 1-3 ms/um^2.

    Jelescu, Veraart, Fieremans & Novikov 2016, NMR in Biomedicine 29
    doi:10.1002/nbm.3450
    """
    bundle = SD1WatsonDistributed(models=[C1Stick(), G2Zeppelin()])
    mcm = MultiCompartmentModel([bundle])
    for name in ('C1Stick_1_lambda_par', 'G2Zeppelin_1_lambda_par',
                 'G2Zeppelin_1_lambda_perp'):
        mcm.set_parameter_optimization_bounds(
            'SD1WatsonDistributed_1_' + name, [0., 4e-9])
    return mcm


def mcsmt():
    """MC-SMT: Multi-Compartment Spherical Mean Technique.

    Orientation-invariant; operates on per-shell spherical mean signal.
    Stick (intra) + tortuous Zeppelin (extra), shared lambda_par.

    Kaden, Kelm, Carson, Does & Alexander 2016, NeuroImage 139
    doi:10.1016/j.neuroimage.2016.06.002
    """
    mcm = MultiCompartmentSphericalMeanModel([C1Stick(), G2Zeppelin()])
    mcm.set_tortuous_parameter(
        'G2Zeppelin_1_lambda_perp',
        'C1Stick_1_lambda_par',
        'partial_volume_0',
        'partial_volume_1',
    )
    mcm.set_equal_parameter('C1Stick_1_lambda_par', 'G2Zeppelin_1_lambda_par')
    return mcm


# ===========================================================================
# E. Cylinder / axon-diameter models
# ===========================================================================

def charmed(*, diffusion_perpendicular):
    """CHARMED: Callaghan cylinder (restricted) + tortuous Zeppelin (hindered).

    Orientation and lambda_par shared; uses C3 Callaghan solution
    (more accurate than Stejskal-Tanner approximation at high b).
    The composite E = f_h E_h + f_r E_r with Callaghan's cylinder for E_r is
    checked against Assaf et al. 2008, Eqs. 1-3. The original paper was not
    readable (abstract only), so the tortuosity link D_h_perp = D_par
    (1 - f_r) and the shared parallel diffusivity are unverified.

    diffusion_perpendicular is the required cylinder diffusivity across the axis in m^2/s.

    Assaf & Basser 2005, NeuroImage 27, doi:10.1016/j.neuroimage.2005.03.042
    """
    cyl  = C3CylinderCallaghanApproximation(diffusion_perpendicular=diffusion_perpendicular)
    zepp = G2Zeppelin()
    mcm  = MultiCompartmentModel([cyl, zepp])
    mcm.set_tortuous_parameter(
        'G2Zeppelin_1_lambda_perp',
        'C3CylinderCallaghanApproximation_1_lambda_par',
        'partial_volume_0',
        'partial_volume_1',
    )
    mcm.set_equal_parameter(
        'C3CylinderCallaghanApproximation_1_mu', 'G2Zeppelin_1_mu')
    mcm.set_equal_parameter(
        'C3CylinderCallaghanApproximation_1_lambda_par', 'G2Zeppelin_1_lambda_par')
    return mcm


def axcaliber(*, diffusion_perpendicular):
    """AxCaliber: Gamma-distributed Callaghan cylinders + Zeppelin.

    Estimates the axon size distribution (α, β of the Gamma distribution of
    the axon radius, Eq. 5; the mean diameter is 2αβ, cylinders are weighted by
    their area) alongside intra-axonal density.  Requires varying diffusion
    times. The hindered diffusivity D_h is free (Eq. 2, perpendicular to the
    axons) and the intra-axonal diffusivity is fixed.

    diffusion_perpendicular is the required cylinder diffusivity across the axis in m^2/s.

    Assaf, Blumenfeld-Katzir, Yovel & Basser 2008, MRM 59
    doi:10.1002/mrm.21577
    """
    cyl = C3CylinderCallaghanApproximation(diffusion_perpendicular=diffusion_perpendicular)
    gamma_cyl = DD1GammaDistributed([cyl])
    mcm = MultiCompartmentModel([gamma_cyl, G2Zeppelin()])
    mcm.set_equal_parameter(
        'DD1GammaDistributed_1_C3CylinderCallaghanApproximation_1_mu',
        'G2Zeppelin_1_mu',
    )
    return mcm


def active_ax(*, diffusion_perpendicular):
    """ActiveAx: single-diameter Callaghan cylinder + tortuous Zeppelin + CSF Ball.

    Orientationally invariant indices of axon diameter and density. The
    minimal model of white matter diffusion has coaxial intra-axonal cylinders
    (one radius) and an extra-axonal hindered compartment with tortuosity
    perpendicular to the axons, D_e_perp = D_a v_ec / (v_ic + v_ec), the same
    parallel diffusivity in both, and a CSF compartment with D = 3×10⁻⁹ m²/s
    fixed. The dot (isotropic restricted) compartment of the ex-vivo model is
    not included. Primary source read as abstract only; the model structure is
    from Dyrby et al. 2013 and Sepehrband et al. 2016.

    diffusion_perpendicular is the required cylinder diffusivity across the axis in m^2/s.

    Alexander et al. 2010, NeuroImage 52
    doi:10.1016/j.neuroimage.2010.05.043
    """
    cyl = C3CylinderCallaghanApproximation(diffusion_perpendicular=diffusion_perpendicular)
    mcm = MultiCompartmentModel([cyl, G2Zeppelin(), G1Ball()])
    mcm.set_tortuous_parameter(          # tortuosity before set_equal
        'G2Zeppelin_1_lambda_perp',
        'C3CylinderCallaghanApproximation_1_lambda_par',
        'partial_volume_0',
        'partial_volume_1',
    )
    mcm.set_equal_parameter(
        'C3CylinderCallaghanApproximation_1_mu', 'G2Zeppelin_1_mu')
    mcm.set_equal_parameter(
        'C3CylinderCallaghanApproximation_1_lambda_par',
        'G2Zeppelin_1_lambda_par')
    mcm.set_fixed_parameter('G1Ball_1_lambda_iso', _Dcsf)
    return mcm


# ===========================================================================
# F. Soma / sphere models (gray matter and cancer)
# ===========================================================================

def verdict(*, diffusion_constant):
    """VERDICT: Sphere (cell body) + Stick (membrane/vascular) + Ball (EES).

    Designed for tumour microstructure; sphere diameter and intra-cellular
    fraction are the key output parameters. The abstract (the paper itself was
    not readable) names intracellular, extracellular and vascular compartments;
    the fixed diffusivities and whether the vascular stick is orientation
    averaged (tumour tissue is isotropic) are unverified. Here the stick has
    an orientation and a free diffusivity.

    diffusion_constant is the required intra-cellular (soma sphere) diffusivity
    in m^2/s; the paper's value is unverified, so the caller states it.

    Panagiotaki et al. 2014, Cancer Research 74
    doi:10.1158/0008-5472.can-13-2511
    """
    return MultiCompartmentModel([
        S4SphereGaussianPhaseApproximation(diffusion_constant=diffusion_constant),
        C1Stick(), G1Ball()])


def sandi():
    """SANDI: Sphere (soma) + Stick (neurite) + Ball (extra-cellular), direction-averaged.

    Gray-matter analog of NODDI; targets soma radius and density. The model
    is the powder-averaged signal of Eq. 10: (1 - f_ec)(f_in A_in + (1 - f_in)
    A_is) + f_ec A_ec, with A_in the direction-averaged stick (Eq. 7), A_is
    the Gaussian-phase sphere (Eq. 8) with D_is fixed at the free-water value
    3×10⁻⁹ m²/s, and A_ec an isotropic Gaussian; f_in, f_ec, D_in, D_ec and
    the soma radius are free. It is a spherical-mean model: it has no
    orientation. The three signal fractions are f_is = (1 - f_ec)(1 - f_in),
    f_in' = (1 - f_ec) f_in and f_ec.
    Requires high b-values (b ≳ 6 ms/µm²).

    Identifiability: on a noise-free multi-shell scheme (ten shells,
    0.3-8 ms/µm², Δ = 20 ms, δ = 6 ms) the soma radius, soma fraction and
    D_ec are recovered to within 2 %, but D_in and f_in are only weakly
    determined: along that direction the signal moves by < 5e-4 over a 20 %
    change (the stick's b^-1/2 tail), so optimizers stop anywhere along it
    with a data residual of 1e-6. Resolving it needs shells beyond 8 ms/µm²
    or a measured D_in. The soma compartment declares
    ``required_precision='float64'``: ``solver='jax'`` fits SANDI in float64
    (float32 loses the soma radius) and refuses, naming the compartment, if
    the runtime cannot provide float64.

    Palombo et al. 2020, NeuroImage 215
    doi:10.1016/j.neuroimage.2020.116835
    """
    soma = S4SphereGaussianPhaseApproximation(diffusion_constant=_D_SOMA)
    return MultiCompartmentSphericalMeanModel([soma, C1Stick(), G1Ball()])


def impulsed():
    """IMPULSED: Sphere + isotropic Ball (two-compartment, fixed D_in).

    Designed for measuring mean cell diameter in tumours via varying-Δ OGSE.
    S = v_in S_in + (1 - v_in) exp(-b D_ex), cells as impermeable spheres with
    D_in = 1.58 µm²/ms fixed (Xu et al. 2019, Eq. 1 and its "IMPULSED
    outcomes" paragraph; the OGSE sphere equations are in the supplement,
    which was not read).

    Xu, Jiang, Li et al. 2019, Magnetic Resonance in Medicine
    doi:10.1002/mrm.28056
    """
    soma = S4SphereGaussianPhaseApproximation(diffusion_constant=_Din)
    return MultiCompartmentModel([soma, G1Ball()])


# ===========================================================================
# G. Exchange models (Kärger / NEXI / FEXI / SANDIX)
# ===========================================================================

def nexi():
    """Published NEXI, Jelescu et al. 2022, Eqs. (3)--(6).

    A fittable spherical-mean Stick + independent isotropic Ball with Karger
    exchange. Free parameters: X1NEXI_1_f, X1NEXI_1_D_i, X1NEXI_1_D_e and
    X1NEXI_1_t_ex. Diffusivities are in m²/s and exchange time in seconds,
    t_ex=1/(k_ie+k_ei), with k_ie=(1-f)/t_ex. No orientation or tortuosity.
    The fitting bounds for t_ex are 0.001--0.5 s. PGSE uses t=Delta-delta/3;
    finite-pulse exchange and the existing Karger signal floor are unchanged.

    doi:10.1016/j.neuroimage.2022.119277
    """
    return MultiCompartmentSphericalMeanModel([X1NEXI()])


def karger_two_compartment():
    """Generic Kärger two-compartment model: Ball + Ball with exchange.

    The simplest Kärger model — two isotropic pools. kappa (s^-1) is
    pool-1 efflux; the reverse rate is kappa*f/(1-f), not kappa.
    The PGSE implementation uses t=Delta-delta/3 in a constant-q kernel;
    finite-pulse exchange is approximate. The equations are those restated
    in Olesen et al. 2022, Eqs. 2 and 4-6.
    Covers FEXI slow/fast pool interpretation and basic intra/extracellular
    exchange without diffusion anisotropy.

    Kärger 1985, Advances in Colloid and Interface Science 23
    doi:10.1016/0001-8686(85)80018-X
    """
    return MultiCompartmentModel([X0GeneralizedKarger(G1Ball(), G1Ball())])


def fexi():
    """Two-pool forward model for a FEXI acquisition, with fixed fast D.

    The two-site Kärger model of a filter-exchange acquisition: a slow and a
    fast (``D = 2e-9`` m²/s) isotropic pool exchanging at ``kappa``. On a FEXI
    scheme (``AcquisitionScheme.from_fexi``) it is the generalised Kärger
    equation along each sequence's own filter, mixing time and detection
    (``dmipy_analytic.exchange.karger_waveform``). The apparent-exchange-rate
    analysis of the same scheme (``ADC_eq``, ``sigma``, ``AXR``) is
    :class:`dmipy_fit.signal_models.filter_exchange.FEXIApparentExchange`.

    This factory is not the published phenomenological AXR fit. Fixing
    the fast diffusivity at 2e-9 m²/s is an additional assumption that
    can bias recovered values. The fitted kappa is the slow-to-fast
    rate: AXR = kappa/(1-f) for ideal two-site exchange, not kappa.
    No ordering constraint forces the other fitted diffusivity to be
    slower. On a single PGSE scheme this is an ordinary two-pool Kärger
    signal, without a diffusion filter or a mixing-time experiment.

    Lasič, Nilsson, Lätt, Ståhlberg & Topgaard 2011, Magnetic Resonance in Medicine 66
    doi:10.1002/mrm.22782
    """
    slow = G1Ball()
    fast = G1Ball()
    mcm  = MultiCompartmentModel([X0GeneralizedKarger(slow, fast)])
    mcm.set_fixed_parameter('X0GeneralizedKarger_1_G1Ball_2_lambda_iso', 2.0e-9)  # fast pool D
    return mcm


def sandix():
    """SANDIX composition with a narrow-pulse exchange approximation.

    Olesen et al. 2022, Sec. 2.1: non-exchanging soma (GPA sphere,
    D0=2e-9 m^2/s), powder-averaged exchanging neurite/extra pair and
    immobile offset. Fractions 0/1/2 refer to soma/pair/offset; X1NEXI_f
    is the neurite fraction within the pair. D_i and D_e are free;
    t_ex=1/(r_n+r_e) in seconds, r_n=(1-f)/t_ex.

    The paper solves the finite-pulse rate equations. Here X1NEXI uses
    t=Delta-delta/3 in the constant-q kernel, which differs from the paper
    for finite pulses (G4-finite-pulse in docs/catalog_audit.md).

    doi:10.1016/j.neuroimage.2022.118976
    """
    soma = S4SphereGaussianPhaseApproximation(diffusion_constant=2e-9)
    return MultiCompartmentSphericalMeanModel([soma, X1NEXI(), S1Dot()])


def exchange_impulsed():
    """Effective-medium sphere/ball exchange, not the full EXCHANGE method.

    D_in is fixed at 1.56e-9 m^2/s (Shi Sec. 2.2). kappa is the model's intracellular
    magnetisation efflux rate, not Shi's corrected molecular exchange rate.
    The factory lacks Shi Eqs. 3-5 (two-mode intracellular diffusion and
    edge-enhancement correction), and uses Delta-delta/3 rather than
    T=Delta+delta. These remain finding G5-EXCHANGE in docs/catalog_audit.md.
    Clinical validation of the published method does not validate this factory.

    Shi et al. 2025, Magnetic Resonance Imaging (arXiv:2408.01918)
    doi:10.1016/j.mri.2025.110433
    """
    soma  = S4SphereGaussianPhaseApproximation(diffusion_constant=1.56e-9)
    extra = G1Ball()
    return MultiCompartmentModel([X0GeneralizedKarger(soma, extra)])


# ===========================================================================
# H. Time-dependent diffusion models
# ===========================================================================

def temporal_zeppelin_model():
    """Temporal Zeppelin plus CSF Ball fixed at 3e-9 m^2/s.

    G3 changes the perpendicular diffusivity, with constant D_par:
    D_perp = lambda_inf + A*(log(Delta/delta)+3/2)/(Delta-delta/3).
    A has units m^2. The log+3/2 expression is the large-Delta/delta
    approximation to Burcaw 2015 Eqs. 24-25, not its full F(Delta/delta).
    This is the transverse packing-disorder correction,
    not a longitudinal 1/sqrt(t) law. The review discusses its basis but
    does not define this Zeppelin+CSF composition as the Standard Model
    (which includes intra-neurite sticks); this is a catalogue composition.

    Novikov, Fieremans, Jespersen & Kiselev 2019, NMR in Biomedicine 32
    doi:10.1002/nbm.3998
    Finite-pulse basis: doi:10.1016/j.neuroimage.2015.03.061
    """
    mcm = MultiCompartmentModel([G3TemporalZeppelin(), G1Ball()])
    mcm.set_fixed_parameter('G1Ball_1_lambda_iso', _Dcsf)
    return mcm


# ===========================================================================
# I. Relaxometry-diffusion (multi-TE) models   [2019–2024]
# ===========================================================================

def mte_ball_stick():
    """Generic multi-TE Stick+Ball with per-compartment T2 relaxation.

    T2_intra and T2_extra are free parameters; requires multi-echo acquisition.
    Fractions are TE=0 signal fractions (not TE-normalised weights).
    Gong Eq. 8 supports the relaxation algebra, but defines MTE-NODDI,
    not this two-pool composition: it is a catalogue composition that no
    publication defines.

    Gong, Tong, He, Sun, Zhong & Zhang 2020, NeuroImage 217
    doi:10.1016/j.neuroimage.2020.116906
    """
    # Per-compartment T2 is an occupancy-gated factor on each compartment; bare
    # C1Stick/G1Ball carry NO T2 parameter.
    intra = OccupancyGatedModel(C1Stick(), [TransverseRelaxation()])
    extra = OccupancyGatedModel(G1Ball(), [TransverseRelaxation()])
    return MultiCompartmentModel([intra, extra])


def mte_noddi():
    """MTE-NODDI: NODDI extended with per-compartment T2 relaxation.

    Per-compartment T2 weighting (T2_intra, T2_extra) is included as free
    parameters; acquire at multiple TE to separate T2-driven volume fraction
    bias from true neurite density.

    Fractions are TE=0 signal fractions; the third T2 belongs to CSF.
    This is a joint forward model, not Gong's staged per-TE NODDI fitting
    procedure. As in noddi(), extracellular signals are averaged over the
    Watson distribution instead of exponentiating its averaged tensor;
    this documented C1 design choice is retained (finding I2-EA).

    Gong, Tong, He, Sun, Zhong & Zhang 2020, NeuroImage 217
    doi:10.1016/j.neuroimage.2020.116906
    """
    # Each compartment wrapped with a T2 factor so per-compartment T2 is fittable.
    bundle = SD1WatsonDistributed(models=[
        OccupancyGatedModel(C1Stick(), [TransverseRelaxation()]),
        OccupancyGatedModel(G2Zeppelin(), [TransverseRelaxation()])])
    bundle.set_tortuous_parameter(
        'OccupancyGatedModel_2_lambda_perp', 'OccupancyGatedModel_2_lambda_par',
        'partial_volume_0')
    bundle.set_equal_parameter(
        'OccupancyGatedModel_2_lambda_par', 'OccupancyGatedModel_1_lambda_par')
    bundle.set_fixed_parameter('OccupancyGatedModel_2_lambda_par', _Da)
    mcm = MultiCompartmentModel([bundle, OccupancyGatedModel(G1Ball(), [TransverseRelaxation()])])
    mcm.set_fixed_parameter('OccupancyGatedModel_1_lambda_iso', _Dcsf)  # CSF ball
    return mcm


def mte_sandi():
    """MTE-SANDI: SANDI with per-compartment T2 relaxation.

    Allows disentangling T2 from diffusion-based compartment fractions in grey
    matter.  All three T2 values (soma, neurite, extra) are free parameters.

    Direction-averaged SANDI base: soma D=3e-9 m^2/s, neurite D free.
    Fractions are TE=0 signal fractions. This joint forward model uses
    the abstract's compartmental relaxation law; it does not reproduce
    the abstract's staged per-TE SANDI fitting procedure.

    Gong, Tax, Mancini, Jones, Zhang & Palombo 2023, ISMRM abstract #0766
    doi:10.58530/2023/0766
    """
    soma    = OccupancyGatedModel(
        S4SphereGaussianPhaseApproximation(diffusion_constant=_D_SOMA), [TransverseRelaxation()])
    neurite = OccupancyGatedModel(C1Stick(), [TransverseRelaxation()])
    extra   = OccupancyGatedModel(G1Ball(), [TransverseRelaxation()])
    return MultiCompartmentSphericalMeanModel([soma, neurite, extra])


def wmti():
    """WMTI: White Matter Tract Integrity — biophysical Standard Model structure.

    Provides the same Stick + tortuous Zeppelin compartment structure used in
    the WMTI framework.  In practice, WMTI parameters (AWF, De_par, De_perp,
    Da) are estimated analytically from DKI metrics post-hoc, but the same
    model can also be fitted via NLS.

    Fieremans, Jensen & Helpern 2011, NeuroImage 58
    doi:10.1016/j.neuroimage.2011.06.006
    """
    mcm = MultiCompartmentModel([C1Stick(), G2Zeppelin()])
    mcm.set_tortuous_parameter(
        'G2Zeppelin_1_lambda_perp',
        'C1Stick_1_lambda_par',
        'partial_volume_0',
        'partial_volume_1',
    )
    mcm.set_equal_parameter('C1Stick_1_mu', 'G2Zeppelin_1_mu')
    mcm.set_equal_parameter('C1Stick_1_lambda_par', 'G2Zeppelin_1_lambda_par')
    return mcm


def mte_impulsed(*, diffusion_constant):
    """MTE-IMPULSED: IMPULSED with per-compartment T2 relaxation.

    Joint estimation of cell diameter, intra/extra-cellular T2, and volume
    fractions from multi-TE OGSE/PGSE data.  Validated in five tumour models
    (brain, breast, prostate, melanoma, colon).

    diffusion_constant is the required intra-cellular (soma sphere) diffusivity
    in m^2/s. Unlike single-TE IMPULSED it is not fixed at the paper's value
    here: the caller states it, and making it a fitted parameter instead is an
    open modelling decision (the sphere compartment carries no free diffusivity).

    Jiang, Xu, Li, Gore & Does 2025, Magnetic Resonance in Medicine
    doi:10.1002/mrm.30254
    """
    soma  = OccupancyGatedModel(
        S4SphereGaussianPhaseApproximation(diffusion_constant=diffusion_constant),
        [TransverseRelaxation()])
    extra = OccupancyGatedModel(G1Ball(), [TransverseRelaxation()])
    return MultiCompartmentModel([soma, extra])   # per-compartment T2 via the T2 factors
