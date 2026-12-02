"""Equivalente a tools.todB (Vienna 5G SL Simulator)."""
import numpy as np


def to_db(x):
    """Converte potência (linear) para dB (10*log10(x))."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return 10.0 * np.log10(np.asarray(x, dtype=float))


# alias com o nome do Vienna
todB = to_db
