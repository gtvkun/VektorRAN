"""Equivalente a parameters.basestation.antennas.Omnidirectional (Vienna 5G SL Simulator).

Antena omnidirecional com ganho de 0 dBi em todas as direções.
"""
from .parameters import Parameters
from .._stubs import OmnidirectionalElement


class Omnidirectional(Parameters):
    """Antena omnidirecional (0 dBi)."""

    def __init__(self):
        super().__init__()
        # ganho máximo em dBi
        self.gaindBmax = 0

    @staticmethod
    def create_antenna(antennaParameters, positionList, BS, params):
        """Cria antenas omnidirecionais com antennaParameters e anexa à BS.

        input:
            antennaParameters: parameters.basestation.antennas.Parameters
            positionList:      [3 x nSlot] posição da antena em cada slot
            BS:                networkElements.bs.BaseStation
            params:            parameters.Parameters
        """
        # cria objeto de antena
        antenna = OmnidirectionalElement()

        # define parâmetros da antena
        antenna.set_generic_parameters(antennaParameters, positionList, params)

        # estende a lista de antenas da BS
        BS.antennaList.append(antenna)
