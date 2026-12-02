"""Equivalente a parameters.basestation.HexGrid (Vienna 5G SL Simulator).

Estações base posicionadas numa grade hexagonal (flat topped) que cobre toda
a região de simulação. Para anéis de BSs use HexRing.
"""
import math
import warnings

from .parameters import Parameters
from ._stubs import HexagonalGrid


class HexGrid(Parameters):
    """Cenário de BSs posicionadas numa grade hexagonal."""

    def __init__(self):
        super().__init__()
        # distância entre duas BSs vizinhas em metros
        self.interBSdistance = None

    def create_base_stations(self, params, _buildingList=None):
        """Cria elementos de rede BS a partir destes parâmetros.

        input:
            params: parameters.Parameters
        output:
            [1 x nBasestations] networkElements.bs.BaseStation
        """
        # obtém posições
        positionCreator = HexagonalGrid(params.regionOfInterest.interferenceRegion, self)
        locationStruct = positionCreator.get_locations()
        positions = locationStruct.locationMatrix

        # cria estações base
        return self.create_base_stations_common(positions, params)

    def get_estimated_base_station_count(self, params):
        """Estima a quantidade de estações base."""
        roi = params.regionOfInterest
        proi = roi.placementRegion

        nElementsX = proi.xSpan * roi.interferenceRegionFactor / (self.interBSdistance * math.sqrt(3) / 2)
        nElementsY = proi.ySpan * roi.interferenceRegionFactor / self.interBSdistance
        return nElementsX * nElementsY

    def check_parameters(self, params):
        """Verifica parâmetros.

        input:
            params: parameters.Parameters
        """
        # verifica parâmetros da superclasse
        self.check_parameters_superclass(params)

        # verifica se a distância entre BSs é razoável
        if self.interBSdistance <= 0:
            warnings.warn("interBSdist:small - The inter base station distance is too small to generate a realistic network.")
