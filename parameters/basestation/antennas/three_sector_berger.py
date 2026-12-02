"""Equivalente a parameters.basestation.antennas.ThreeSectorBerger (Vienna 5G SL Simulator).

Antena de três setores de Berger, conforme Kumar et al., VTC 2008-Fall.
    14 dBi de ganho, 20 dB de atenuação máxima, 70 graus de largura de 3 dB.
"""
from .parameters import Parameters
from .._stubs import SectorElement


class ThreeSectorBerger(Parameters):
    """Antena de três setores de Berger."""

    def __init__(self):
        super().__init__()
        # largura de feixe de 3 dB em graus
        self.theta3dB = 70
        # atenuação máxima em dB
        self.maxAttenuation = 20
        # ganho máximo em dBi
        self.gaindBmax = 14

    @staticmethod
    def create_antenna(antennaParameters, positionList, BS, params):
        """Cria uma única antena ThreeSectorBerger e anexa à BS.

        input:
            antennaParameters: parameters.basestation.antennas.Parameters
            positionList:      [3 x nSlot] posição da antena em cada slot
            BS:                networkElements.bs.BaseStation
            params:            parameters.Parameters
        """
        # preparar objeto de antena
        antenna = SectorElement()

        # define parâmetros da antena
        antenna.set_generic_parameters(antennaParameters, positionList, params)

        # estende antennaList da BS
        BS.antennaList.append(antenna)
