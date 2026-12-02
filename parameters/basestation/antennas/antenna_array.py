"""Equivalente a parameters.basestation.antennas.AntennaArray (Vienna 5G SL Simulator).

Arranjo de antenas conforme 3GPP TR 38.901.
"""
import warnings

from parameters.setting.precoder_analog_type import PrecoderAnalogType

from .parameters import Parameters
from .._stubs import AntennaArrayElement


class AntennaArray(Parameters):
    """Arranjo de antenas (3GPP TR 38.901)."""

    def __init__(self):
        super().__init__()
        # número de elementos por painel (vertical)
        self.nV = 2
        # número de elementos por painel (horizontal)
        self.nH = 1
        # número de painéis (vertical)
        self.nPV = 2
        # número de painéis (horizontal)
        self.nPH = 1
        # espaçamento vertical entre elementos (/lambda)
        self.dV = 0.5
        # espaçamento horizontal entre elementos (/lambda)
        self.dH = 0.5
        # espaçamento vertical entre painéis (/lambda)
        self.dPV = 2
        # espaçamento horizontal entre painéis (/lambda)
        self.dPH = 2
        # cadeias TX horizontais (nTX = N1 * N2)
        self.N1 = 1
        # cadeias TX verticais (nTX = N1 * N2)
        self.N2 = 1
        # largura de feixe de 3 dB
        self.theta3dB = 65
        # atenuação máxima em dB
        self.maxAttenuation = 30
        # ganho máximo em dBi (3GPP 38.901 Tabela 7.3-1)
        self.gaindBmax = 8
        # largura de feixe de 3 dB em graus
        self.phi3dB = 65

        # construtor do Vienna
        self.precoderAnalogType = PrecoderAnalogType.MIMO

    def check_parameters(self, params):
        """Verifica parâmetros da antena.

        input:
            params: parameters.Parameters
        """
        # verifica parâmetros da superclasse
        super().check_parameters(params)

        if self.N1 * self.N2 != self.nTX:
            warnings.warn("The product of N1 and N2 must equal nTX! N2 was changed to satisfy this condition.")
            # divisão MATLAB (double)
            self.N2 = self.nTX / self.N1

    @staticmethod
    def create_antenna(antennaParameters, positionList, BS, params):
        """Cria arranjos de antenas com antennaParameters e anexa à BS.

        input:
            antennaParameters: parameters.basestation.antennas.Parameters
            positionList:      [3 x nSlot] posição da antena em cada slot
            BS:                networkElements.bs.BaseStation
            params:            parameters.Parameters
        """
        # cria objeto de antena
        antenna = AntennaArrayElement()

        # define parâmetros da antena
        antenna.set_generic_parameters(antennaParameters, positionList, params)

        # estende antennaList da BS
        BS.antennaList.append(antenna)
