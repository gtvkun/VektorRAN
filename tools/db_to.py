"""Equivalente a tools.dBto (Vienna 5G SL Simulator)."""
import numpy as np


def db_to(dB):
    """Converte dB para linear.

    input:
        dB: [] array de valores em dB
    output:
        x:  [] array de mesma dimensão com valores lineares
    """
    return 10.0 ** (np.asarray(dB, dtype=float) / 10.0)


# alias com o nome do Vienna
dBto = db_to
