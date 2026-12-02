"""Equivalente a networkElements.NetworkElementWithPosition (Vienna 5G SL Simulator).

Superclasse de antenas e usuários (elementos de rede posicionados na ROI).
Reúne as funções de posição e o cálculo da potência de ruído térmico.

Convenções do porte:
    - ``id`` é 0-based (índice do elemento na lista de todos os usuários/antenas).
    - ``positionList``: usuários -> [3 x nTimes]; antenas -> [3 x nTimes x nWrap]
      (nWrap = 9 com wraparound, 1 caso contrário; no MATLAB a dimensão
      singleton final some, aqui é mantida para indexação uniforme).
"""
from __future__ import annotations

import numpy as np

from parameters.constants import Constants
from parameters.setting.network_element_technology import NetworkElementTechnology
from link_quality_model.zero_forcing_filter import ZeroForcingFilter

from ._stubs import HiddenHandle, todB, dBto


def _noise_floor() -> float:
    nf = Constants.NOISE_FLOOR
    return nf() if callable(nf) else nf


class NetworkElementWithPosition(HiddenHandle):
    """Superclasse para antenas e usuários."""

    def __init__(self):
        # [1x1]integer identificador (0-based) - índice na lista de todos os elementos
        self.id = None
        # [1 x nSlots]logical indica se o elemento está na ROI
        self.isInROI = None
        # posições ao longo do tempo (ver docstring do módulo)
        self.positionList = np.zeros((3, 1))
        # [1x1]double figura de ruído do receptor em dB
        self.rxNoiseFiguredB = 0.0
        # [1x1]double potência de ruído térmico por RB em dB
        self.thermalNoisedB = None
        # [1x1]double potência total de transmissão em W
        self.transmitPower = None
        # [1x1]enum parameters.setting.NetworkElementTechnology
        self.technology = NetworkElementTechnology.LTE
        # [1x1]integer numerologia
        self.numerology = 0
        # [1x1]integer número de antenas de transmissão
        self.nTX = None
        # [1x1]integer número total de elementos de antena
        self.nTXelements = None
        # [1x1]handleObject linkQualityModel.ZeroForcingFilter
        # NOTE: no MATLAB o valor default de propriedade handle é avaliado uma
        # única vez e compartilhado por todas as instâncias; aqui cada
        # instância recebe seu próprio filtro.
        self.receiveFilter = ZeroForcingFilter()
        # nRX é abstrato no Vienna: definido nas subclasses

    def check_region_of_interest(self, ROI):
        """Verifica se o elemento está na ROI e define isInROI.

        input:
            ROI: parameters.regionOfInterest.Region
        """
        pos = np.asarray(self.positionList)
        # MATLAB positionList(1,:) lineariza as dimensões restantes (column-major)
        x = pos[0].reshape(-1, order="F")
        y = pos[1].reshape(-1, order="F")
        z = pos[2].reshape(-1, order="F")
        self.isInROI = ((ROI.xMin <= x) & (x <= ROI.xMax)
                        & (ROI.yMin <= y) & (y <= ROI.yMax)
                        & (0 <= z) & (z <= ROI.zSpan))

    def set_thermal_noise_power(self, sizeRbFreqHz):
        """Calcula a potência de ruído térmico por RB em dB.

        input:
            sizeRbFreqHz: [1x1]double largura de banda de um RB em Hz
        """
        self.thermalNoisedB = _noise_floor() + todB(sizeRbFreqHz) + self.rxNoiseFiguredB

    @staticmethod
    def get_noise_power_w(networkElementList, resourceGrid):
        """Potências de ruído em toda a banda para todos os elementos em W.

        output:
            noisePowers: [nElement]double
        """
        thermal = np.array([ne.thermalNoisedB for ne in networkElementList], dtype=float)
        return dBto(thermal) * resourceGrid.nRBFreq
