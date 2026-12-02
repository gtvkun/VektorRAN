"""Equivalente a tools.wrapAngleTo180 (Vienna 5G SL Simulator)."""
import numpy as np


def wrap_angle_to180(angle_degree):
    """Mapeia o ângulo (graus) para o intervalo [-180, 180[.

    NOTE: diferente da wrapTo180 do toolbox MATLAB, que mapeia para [-180, 180].
    """
    # np.mod tem a mesma semântica de sinal do mod do MATLAB
    return np.mod(np.asarray(angle_degree, dtype=float) + 180.0, 360.0) - 180.0


wrapAngleTo180 = wrap_angle_to180
