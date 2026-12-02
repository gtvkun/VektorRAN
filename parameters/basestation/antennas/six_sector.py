"""Equivalente a parameters.basestation.antennas.SixSector (Vienna 5G SL Simulator).

Antena de seis setores conforme Kumar et al., "Performance Evaluation of
6-Sector-Site Deployment for Downlink UTRAN Long Term Evolution", VTC 2008-Fall.
    17 dBi de ganho, 23 dB de atenuação máxima, 35 graus de largura de 3 dB.
"""
from .parameters import Parameters
from .._stubs import SectorElement


class SixSector(Parameters):
    """Antena de seis setores."""

    def __init__(self):
        super().__init__()
        # largura de feixe de 3 dB em graus
        self.theta3dB = 35
        # atenuação máxima em dB
        self.maxAttenuation = 23
        # ganho máximo em dBi
        self.gaindBmax = 17

    @staticmethod
    def create_antenna(antennaParameters, positionList, BS, params):
        """Cria uma única antena de seis setores e anexa à BS.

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
