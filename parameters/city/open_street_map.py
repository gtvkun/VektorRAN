"""Equivalente a parameters.city.OpenStreetMap (Vienna 5G SL Simulator).

Cidade gerada a partir de dados do OpenStreetMap.
"""
import math

from .parameters import Parameters
from ._stubs import OpenStreetMapCity


class OpenStreetMap(Parameters):
    """Parâmetros de cidade do OpenStreetMap."""

    def __init__(self):
        super().__init__()

        # largura da rua (m)
        self.streetWidth = None

        # altura mínima dos prédios (m)
        self.minBuildingHeight = None

        # altura máxima dos prédios (m)
        self.maxBuildingHeight = None

        # longitude [mín, máx] da área
        self.longitude = None

        # latitude [mín, máx] da área
        self.latitude = None

        # (SetAccess = protected) função que cria a cidade
        self.createCityFunction = OpenStreetMapCity.get_city

    def get_estimated_building_count(self, params):
        """Estima o número de prédios da cidade."""
        proi = params.regionOfInterest.placementRegion
        nX = math.floor(proi.xSpan / (100 - self.streetWidth))
        nY = math.floor(proi.ySpan / (100 - self.streetWidth))

        return nX * nY
