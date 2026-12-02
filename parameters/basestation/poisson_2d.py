"""Equivalente a parameters.basestation.Poisson2D (Vienna 5G SL Simulator).

Cenário com estações base distribuídas por um PPP (Poisson point process).
"""
import math

from .parameters import Parameters
from ._stubs import UniformDistribution


class Poisson2D(Parameters):
    """BSs distribuídas por PPP."""

    def __init__(self):
        super().__init__()
        # densidade das BSs em BS/m^2
        self.density = 0

        # número de estações base a posicionar
        self.nElements = 0

    def create_base_stations(self, params, _buildingList=None):
        """Cria elementos de rede BS a partir destes parâmetros.

        input:
            params: parameters.Parameters
        output:
            [1 x nBasestations] networkElements.bs.BaseStation
        """
        # cria posições
        positionCreator = UniformDistribution(params.regionOfInterest.interferenceRegion, self)
        locationStruct = positionCreator.get_locations()
        positions = locationStruct.locationMatrix

        return self.create_base_stations_common(positions, params)

    def get_estimated_base_station_count(self, params):
        """Estima a quantidade de estações base."""
        if self.density == 0:
            nBs = self.nElements
        else:
            proi = params.regionOfInterest.placementRegion
            area = proi.xSpan * proi.ySpan
            nBs = math.ceil(area * self.density)
        return nBs

    def check_parameters(self, params):
        """Verifica parâmetros das estações base.

        input:
            params: parameters.Parameters
        """
        # verifica parâmetros da superclasse
        self.check_parameters_superclass(params)

        # apenas densidade OU nElements pode estar definido
        if self.density != 0 and self.nElements != 0:
            raise ValueError("poissonSetting:double - The density and number of elements is set for poisson "
                             "distributed base station. Please only set one parameter.")
