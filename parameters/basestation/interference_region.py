"""Equivalente a parameters.basestation.InterferenceRegion (Vienna 5G SL Simulator).

Posiciona estações base na região de interferência segundo um processo de
Poisson homogêneo com número fixo de elementos, determinado pela densidade.
Usado quando as BSs da ROI têm posições predefinidas e são necessárias BSs
adicionais fora da ROI para gerar interferência.
"""
import math
import warnings
from types import SimpleNamespace

from .parameters import Parameters
from ._stubs import InterferenceRegionUniform


class InterferenceRegion(Parameters):
    """Posiciona BSs na região de interferência."""

    def __init__(self):
        super().__init__()
        # densidade de BSs na região de interferência em BS/km^2
        self.density = 2

        # número de BSs a posicionar na região de interferência
        self.nElements = 0

    def _caculate_number_of_bs(self, params):
        """Calcula o número de BSs a partir da densidade (caculateNumberOfBS).

        input:
            params: parameters.Parameters
        output:
            nBs: número de estações base
        """
        roi = params.regionOfInterest
        roni = params.regionOfInterest.interferenceRegion
        # área da região de interferência em m^2
        area = roni.xSpan * roni.ySpan - roi.xSpan * roi.ySpan
        return math.ceil(area * 1e-6 * self.density)

    def create_base_stations(self, params, _buildingList=None):
        """Cria estações base na região de interferência.

        input:
            params: parameters.Parameters
        output:
            [1 x nBasestations] networkElements.bs.BaseStation
        """
        # define o número de BSs a criar
        if self.density != 0 and self.nElements == 0:
            self.nElements = self._caculate_number_of_bs(params)

        # cria posições das BSs
        GridParameters = SimpleNamespace(nElements=self.nElements)
        interferenceRegionUniform = InterferenceRegionUniform(params.regionOfInterest, GridParameters)
        locations = interferenceRegionUniform.get_locations()
        positions = locations.locationMatrix

        # cria objetos BS
        return self.create_base_stations_common(positions, params)

    def get_estimated_base_station_count(self, params):
        """Estima a quantidade de estações base."""
        return self._caculate_number_of_bs(params)

    def check_parameters(self, params):
        """Verifica parâmetros das estações base.

        input:
            params: parameters.Parameters
        """
        # verifica parâmetros da superclasse
        self.check_parameters_superclass(params)

        # verifica densidade
        if self.density <= 0:
            warnings.warn("warning:invalidSetting - The density of interfering BS has to be greater than zero. "
                          "The default value of two BS per square kilometer will be used instead.")
            self.density = 2
