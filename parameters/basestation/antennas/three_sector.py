"""Equivalente a parameters.basestation.antennas.ThreeSector (Vienna 5G SL Simulator).

Antena de três setores conforme 3GPP TS 36.942 seção 4.2.1.
    15 ou 12 dBi de ganho (depende do cenário e da frequência portadora),
    20 dB de atenuação máxima, 65 graus de largura de 3 dB.
Se a configuração não seguir o padrão, um aviso é emitido.
"""
import warnings

from .parameters import Parameters
from .._stubs import SectorElement


class ThreeSector(Parameters):
    """Antena de três setores (3GPP TS 36.942)."""

    def __init__(self):
        super().__init__()
        # largura de feixe de 3 dB
        self.theta3dB = 65
        # atenuação máxima em dB
        self.maxAttenuation = 20
        # ganho máximo em dBi. Valores do padrão:
        #   0.9 GHz: 15 para 45 m de altura, 12 para 30 m
        #   2 GHz:   15 para 30 m de altura
        self.gaindBmax = 15

    def check_parameters(self, params):
        """Verifica parâmetros da antena.

        input:
            params: parameters.Parameters
        """
        # verifica parâmetros da superclasse
        super().check_parameters(params)

        frequencyGHz = params.carrierDL.centerFrequencyGHz
        if not ((self.height == 45 and frequencyGHz == 0.9 and self.gaindBmax == 15)
                or (self.height == 30 and frequencyGHz == 0.9 and self.gaindBmax == 12)
                or (self.height == 30 and frequencyGHz == 2 and self.gaindBmax == 15)):
            warnings.warn("WARN:ANTpattern - The settings of this antenna do not match the standard. "
                          "The standard assumes a frequency of 0.9 or 2 GHz and an antenna height of 30 or 45 m.")

    @staticmethod
    def create_antenna(antennaParameters, positionList, BS, params):
        """Cria uma única antena ThreeSector e anexa à BS.

        input:
            antennaParameters: parameters.basestation.antennas.Parameters
            positionList:      [3 x nSlot] posição da antena em cada slot
            BS:                networkElements.bs.BaseStation
            params:            parameters.Parameters
        """
        # preparar objeto de antena
        newAntenna = SectorElement()

        # define parâmetros da antena
        newAntenna.set_generic_parameters(antennaParameters, positionList, params)

        # estende antennaList da BS
        BS.antennaList.append(newAntenna)
