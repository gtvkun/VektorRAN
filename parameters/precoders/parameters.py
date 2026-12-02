"""Equivalente a parameters.precoders.Parameters (Vienna 5G SL Simulator)."""
from abc import ABC, abstractmethod


class Parameters(ABC):
    """Superclasse dos parâmetros de precoder.

    O precoder baseband mapeia as camadas (ou streams de usuário) para as
    cadeias de RF, para cada resource block individualmente.

    initial author: Alexander Bokor

    see also parameters.basestation.Parameters, precoders.Precoder
    """

    @abstractmethod
    def generate_precoder(self, transmissionParameters, baseStations):
        """Gera o objeto precoder para os parâmetros de transmissão dados.

        input:
            transmissionParameters: [1x1]parameters.transmissionParameters.TransmissionParameters
            baseStations:           [1xnBs]networkElements.bs.BaseStation
        output:
            precoder: [1x1]precoders.Precoder
        """

    @abstractmethod
    def check_config(self, transmissionParameters, schedulerParameters, baseStations):
        """Verifica se os parâmetros são válidos para este tipo de precoder.

        input:
            transmissionParameters: [1x1]parameters.transmissionParameters.TransmissionParameters
            schedulerParameters:    [1x1]parameters.SchedulerParameters
            baseStations:           [1xnBs]networkElements.bs.BaseStation
        output:
            isValid: [1x1]logical
        """

    # --- utilitários (equivalentes a [x.prop] do MATLAB) ---
    @staticmethod
    def _as_list(x):
        """Converte objeto ou lista de objetos em lista (arrays de objetos do MATLAB)."""
        if x is None:
            return []
        if isinstance(x, (list, tuple)):
            return list(x)
        return [x]

    @classmethod
    def _antenna_list(cls, elements):
        """[elements.antennaList]: concatena as antennaList dos elementos."""
        antennaList = []
        for el in cls._as_list(elements):
            antennaList.extend(cls._as_list(el.antennaList))
        return antennaList
