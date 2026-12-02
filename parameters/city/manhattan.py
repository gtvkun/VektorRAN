"""Equivalente a parameters.city.Manhattan (Vienna 5G SL Simulator).

Cidade Manhattan: prédios de tamanho fixo em grade retangular separados por ruas.
"""
import math

from .parameters import Parameters
from ._stubs import ManhattanCity


class Manhattan(Parameters):
    """Parâmetros da cidade Manhattan."""

    def __init__(self):
        super().__init__()

        # tamanho do prédio em x (m)
        self.xSize = None

        # tamanho do prédio em y (m)
        self.ySize = None

        # largura da rua (m)
        self.streetWidth = None

        # altura mínima dos prédios (m)
        self.minBuildingHeight = None

        # altura máxima dos prédios (m)
        self.maxBuildingHeight = None

        # (SetAccess = protected) função que cria a cidade
        self.createCityFunction = ManhattanCity.get_city

    def get_estimated_building_count(self, params):
        """Estima o número de prédios da cidade."""
        horizontalDistance = self.streetWidth + self.ySize
        verticalDistance = self.streetWidth + self.xSize

        proi = params.regionOfInterest.placementRegion
        nX = math.floor(proi.xSpan / horizontalDistance)
        nY = math.floor(proi.ySpan / verticalDistance)

        return nX * nY
