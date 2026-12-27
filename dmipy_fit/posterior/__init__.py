"""Samples of the posterior of a multi-compartment model (``MultiCompartmentModel.sample``).

See :mod:`dmipy_fit.posterior.sampling` for what is sampled, :mod:`~dmipy_fit.posterior.priors` for the priors,
:mod:`~dmipy_fit.posterior.likelihood`, :mod:`~dmipy_fit.posterior.sampler` and
:mod:`~dmipy_fit.posterior.diagnostics`.
"""
from .diagnostics import effective_sample_size, split_rhat
from .priors import Beta, Dirichlet, Gamma, LogNormal, Normal, Uniform, UniformSphere
from .sampling import PosteriorSamples, sample_posterior

__all__ = ["Beta", "Dirichlet", "Gamma", "LogNormal", "Normal", "Uniform", "UniformSphere", "PosteriorSamples",
           "sample_posterior", "split_rhat", "effective_sample_size"]
