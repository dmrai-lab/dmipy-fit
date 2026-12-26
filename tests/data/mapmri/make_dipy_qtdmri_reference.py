"""Writes ``dipy_qtdmri_reference.npz`` (and prints its sha256): what DIPY's ``qtdmri`` returns for one synthetic signal over
q and the diffusion time, so that the tests compare dmipy-fit with a second program without needing it installed. DIPY is
*called* here, never imported by the package. Run it from an empty directory, giving the output directory:

    python -I make_dipy_qtdmri_reference.py <output directory>

The signal: free anisotropic diffusion, ``E = exp(-4 pi^2 tau q' D q)`` with D = diag(0.6, 0.9, 1.6) 1e-9 m^2/s, at four
diffusion times (Delta = 20, 27, 35, 45 ms, delta = 4 ms), five shells of 24 directions up to q = 1e5 /m and two b = 0 per
time, built through dmipy-fit's own scheme so that the timings are the scheme's (seed 3). DIPY's units: b-values s/mm^2,
lengths mm. Stored: the scheme's quantities per measurement, the signal, DIPY's scales ``us`` (mm), ``ut`` with its ``tau_scaling`` (the rate per second is their product), frame ``R``,
its fitted signal, and its rtop, rtap, rtpp, msd at each distinct diffusion time (``qtdmri(radial_order=4, time_order=2)``,
no regularisation, no constraint on E(0, tau))."""
import hashlib
import os
import sys

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.qtdmri import QtdmriModel

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme


def main(out_dir):
    rng = np.random.default_rng(3)

    def dirs(n):
        d = rng.normal(size=(n, 3))
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    Dt = np.diag([0.6e-9, 0.9e-9, 1.6e-9])
    delta, Deltas, qs = 0.004, [0.02, 0.027, 0.035, 0.045], np.linspace(0.1, 1, 5) * 1.0e5
    parts = []
    for Dl in Deltas:
        tau = Dl - delta / 3
        b = np.r_[[0.0] * 2, np.repeat(4 * np.pi ** 2 * qs ** 2 * tau, 24)]
        d = np.r_[[[1.0, 0, 0]] * 2, np.concatenate([dirs(24) for _ in qs])]
        parts.append(AcquisitionScheme.from_pgse(b, d, delta, Dl))
    scheme = AcquisitionScheme.concatenate(parts)
    tau_m = np.asarray(scheme.Delta) - np.asarray(scheme.delta) / 3
    d = np.asarray(scheme.gradient_directions)
    q = (np.sqrt(scheme.bvalues / tau_m) / (2 * np.pi))[:, None] * d
    E = np.exp(-4 * np.pi ** 2 * tau_m * np.einsum('mi,ij,mj->m', q, Dt, q))
    gtab = gradient_table(scheme.bvalues / 1e6, bvecs=d, big_delta=np.asarray(scheme.Delta),
                          small_delta=np.asarray(scheme.delta), b0_threshold=0)
    fit = QtdmriModel(gtab, radial_order=4, time_order=2, laplacian_regularization=False, constrain_q0=False,
                      bval_threshold=1e10).fit(E)
    taus = np.unique(np.round(tau_m[scheme.bvalues > 0], 9))
    out = dict(bvalues=np.asarray(scheme.bvalues), directions=d, delta=np.asarray(scheme.delta), Delta=np.asarray(scheme.Delta),
               signal=E, D=np.diag(Dt), us_mm=np.asarray(fit.us), ut=float(fit.ut), tau_scaling=float(fit.tau_scaling), frame=np.asarray(fit.R),
               fitted_signal=fit.fitted_signal(), taus=taus)
    for name in ('rtop', 'rtap', 'rtpp', 'msd'):
        out[name] = np.array([getattr(fit, name)(t) for t in taus])
    path = os.path.join(out_dir, 'dipy_qtdmri_reference.npz')
    np.savez(path, **out)
    digest = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    with open(os.path.join(out_dir, 'dipy_qtdmri_reference.sha256'), 'w') as fh:
        fh.write(f"{digest}  dipy_qtdmri_reference.npz\n")
    print(digest)


if __name__ == '__main__':
    main(sys.argv[1])
