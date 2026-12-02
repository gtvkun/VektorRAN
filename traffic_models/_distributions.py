"""Auxiliares para replicar makedist/truncate/random/randi/mod do MATLAB.

Usa o gerador global ``np.random`` (seed via ``np.random.seed``), como o
restante do port.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def matlab_mod(a: float, m: float) -> float:
    """``mod(a, m)`` do MATLAB (``mod(a, 0) == a``; sinal do divisor)."""
    if m == 0:
        return a
    return a - math.floor(a / m) * m


def randi(imax: float) -> int:
    """``randi(imax)`` do MATLAB: inteiro uniforme em [1, imax]."""
    return int(np.random.randint(1, int(round(imax)) + 1))


def truncated_random(distribution, lower: float, upper: float) -> float:
    """Equivale a ``random(truncate(distribution, lower, upper))``.

    Amostragem por transformada inversa entre ``F(lower)`` e ``F(upper)``.
    """
    f_low = distribution.cdf(lower)
    f_up = distribution.cdf(upper)
    u = f_low + np.random.rand() * (f_up - f_low)
    value = float(distribution.ppf(u))
    # garante o intervalo (erros numéricos do ppf)
    return min(max(value, lower), upper)


def lognormal(mu: float, sigma: float):
    """``makedist('Lognormal', 'mu', mu, 'sigma', sigma)``."""
    return stats.lognorm(s=sigma, scale=math.exp(mu))


def exponential(mu: float):
    """``makedist('Exponential', 'mu', mu)`` (mu = média)."""
    return stats.expon(scale=mu)


def generalized_pareto(k: float, sigma: float, theta: float):
    """``makedist('GeneralizedPareto', 'k', k, 'sigma', sigma, 'theta', theta)``."""
    return stats.genpareto(c=k, scale=sigma, loc=theta)


def uniform(lower: float, upper: float):
    """``makedist('Uniform', 'Lower', lower, 'Upper', upper)``."""
    return stats.uniform(loc=lower, scale=upper - lower)
