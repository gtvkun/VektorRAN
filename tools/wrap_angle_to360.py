"""Equivalente a tools.wrapAngleTo360 (Vienna 5G SL Simulator)."""
import numpy as np


def wrap_angle_to360(angle_degree):
    """Mapeia o ângulo (graus) para o intervalo [0, 360[."""
    return np.mod(np.asarray(angle_degree, dtype=float), 360.0)


wrapAngleTo360 = wrap_angle_to360
