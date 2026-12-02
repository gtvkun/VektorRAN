"""Equivalente a networkElements.bs.antennas.Sector (Vienna 5G SL Simulator).

Antenas setorizadas (3GPP 36.942 subclause 4.2.1).
NOTE: não há função de ganho min/max; o ganho mínimo está em theta = 180 deg,
equivalente a gaindBmax - maxAttenuation.
"""
from __future__ import annotations

import numpy as np

from ..antenna import Antenna
from ..._stubs import getAngle3D


class Sector(Antenna):
    """Antena setorizada."""

    def __init__(self):
        super().__init__()
        # [1x1]integer largura de feixe de 3 dB (graus)
        self.theta3dB = 65
        # [1x1]integer atenuação máxima em dB
        self.maxAttenuation = 20

    def set_generic_parameters(self, antennaParameters, positionList, params):
        super().set_generic_parameters(antennaParameters, positionList, params)
        self.theta3dB = antennaParameters.theta3dB
        self.maxAttenuation = antennaParameters.maxAttenuation

    def gain(self, User, iSlot, iSegment):
        """Ganho em dB na direção de cada usuário no slot iSlot (0-based).

        output:
            gaindB: [nUser]double
        """
        bsPosition, userPosition = self._bs_and_user_positions(User, iSlot, iSegment)
        # NOTE (Vienna): a primeira saída de getAngle3D (phi, ângulo azimutal)
        # é chamada de theta aqui; a elevação passada é 0.
        theta, _ = getAngle3D(bsPosition, userPosition, self.azimuth, 0)
        return self.gain_db(theta)

    def gain_db(self, theta):
        """Função de ganho (gaindB no Vienna)."""
        theta = np.asarray(theta, dtype=float)
        return -np.minimum(12 * (theta / self.theta3dB) ** 2, self.maxAttenuation) + self.gaindBmax

    def plot_antenna_pattern(self):
        """Plota o padrão (fatia phi=0) em coordenadas polares (no lugar de patternCustom)."""
        import matplotlib.pyplot as plt
        theta = np.arange(-180, 181)
        fig = plt.figure("Sector Antenna")
        ax = fig.add_subplot(projection="polar")
        ax.plot(np.deg2rad(theta), self.gain_db(theta))
        ax.set_title("Sector Antenna")
        return ax
