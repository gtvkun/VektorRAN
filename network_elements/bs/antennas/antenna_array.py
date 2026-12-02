"""Equivalente a networkElements.bs.antennas.AntennaArray (Vienna 5G SL Simulator).

Antenas MIMO segundo 3GPP TR 38.901: array retangular uniforme de nPV*nPH
painéis, cada um com nV*nH elementos (polarização simples).
"""
from __future__ import annotations

import numpy as np

from ..antenna import Antenna
from ..._stubs import getAngle3D


class AntennaArray(Antenna):
    """Array de antenas (3GPP TR 38.901)."""

    def __init__(self):
        super().__init__()
        self.nV = None              # elementos por painel (vertical)
        self.nH = None              # elementos por painel (horizontal)
        self.nPV = None             # painéis (vertical)
        self.nPH = None             # painéis (horizontal)
        self.dV = None              # espaçamento vertical de elementos / lambda
        self.dH = None              # espaçamento horizontal de elementos / lambda
        self.dPV = None             # espaçamento vertical de painéis / lambda
        self.dPH = None             # espaçamento horizontal de painéis / lambda
        self.theta3dB = None        # largura de feixe 3 dB (graus)
        self.phi3dB = None          # largura de feixe 3 dB (graus)
        self.maxAttenuation = None  # atenuação máxima em dB
        self.N1 = None              # cadeias TX horizontais (nTX = N1*N2)
        self.N2 = None              # cadeias TX verticais

    def set_generic_parameters(self, antennaParameters, positionList, params):
        super().set_generic_parameters(antennaParameters, positionList, params)
        self.N1 = antennaParameters.N1
        self.N2 = antennaParameters.N2
        self.nV = antennaParameters.nV
        self.nH = antennaParameters.nH
        self.nPV = antennaParameters.nPV
        self.nPH = antennaParameters.nPH
        self.dV = antennaParameters.dV
        self.dH = antennaParameters.dH
        self.dPV = antennaParameters.dPV
        self.dPH = antennaParameters.dPH
        self.nTXelements = self.nV * self.nH * self.nPV * self.nPH
        self.phi3dB = antennaParameters.phi3dB
        self.maxAttenuation = antennaParameters.maxAttenuation
        self.theta3dB = antennaParameters.theta3dB

    def gain(self, Users, iSlot, iSegment):
        """Ganho em dB na direção de cada usuário (3GPP 38.901 Tabela 7.3-1).

        NOTE: o ganho de um único elemento é usado como ganho de todo o array
        (usuário longe o suficiente para não distinguir elementos).
        """
        bsPosition, userPosition = self._bs_and_user_positions(Users, iSlot, iSegment)
        phi, theta = getAngle3D(bsPosition, userPosition, self.azimuth, self.elevation)
        return self.gain_db(theta, phi)

    def gain_db(self, theta, phi):
        """Função de ganho (gaindB no Vienna)."""
        theta = np.asarray(theta, dtype=float)
        phi = np.asarray(phi, dtype=float)
        Av = np.minimum(12 * ((theta - 90) / self.theta3dB) ** 2, self.maxAttenuation)
        Ah = np.minimum(12 * (phi / self.phi3dB) ** 2, self.maxAttenuation)
        return -np.minimum(-(Av + Ah), self.maxAttenuation) + self.gaindBmax

    def plot_antenna_pattern(self):
        """Plota o padrão de antena.

        NOTE: o Vienna tenta patternCustom (Antenna Toolbox) e, em caso de
        falha, usa o fallback abaixo (elevation = 180 e
        Antenna.plotAntennaGainPattern). Aqui usamos sempre o fallback.
        """
        self.elevation = 180
        Antenna.plot_antenna_gain_pattern(self)
