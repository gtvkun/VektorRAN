"""Equivalente a parameters.basestation.MacroOnBuildings (Vienna 5G SL Simulator).

Gera estações base no topo de prédios. Um prédio recebe uma BS com uma
probabilidade de ocupação. A antena é colocada numa aresta aleatória do
prédio, com uma margem opcional. Pelo menos uma BS é sempre gerada.
"""
import math
import warnings
from types import SimpleNamespace

from .parameters import Parameters
from ._stubs import OnBuildings


class MacroOnBuildings(Parameters):
    """BSs macro sobre prédios."""

    def __init__(self):
        super().__init__()
        # probabilidade de um prédio ter uma BS (0...1)
        self.occupationProbability = None

        # margem entre a aresta e a antena em metros
        # aplicada aleatoriamente em x ou y; ignorada se maior que o prédio
        self.margin = None

    def create_base_stations(self, params, buildingList):
        """Cria elementos de rede BS a partir destes parâmetros.

        input:
            params:       parameters.Parameters
            buildingList: [1 x nBuilding] blockages.Building
        output:
            [1 x nBasestations] networkElements.bs.BaseStation
        """
        # cria struct de geometria
        geometryParams = SimpleNamespace()
        geometryParams.occupationProbability = self.occupationProbability
        geometryParams.margin = self.margin
        geometryParams.buildingList = buildingList

        positionCreator = OnBuildings(params.regionOfInterest, geometryParams)
        locationStruct = positionCreator.get_locations()
        positions = locationStruct.locationMatrix

        # define parâmetros das BSs e cria antenas
        return self.create_base_stations_common(positions, params)

    def get_estimated_base_station_count(self, params):
        """Estima a quantidade de estações base."""
        # procura prédios nos parâmetros de prédios E nos parâmetros de cidade
        nBuildings = 0
        for upa in params.buildingParameters.values():
            nBuildings = nBuildings + upa.get_estimated_building_count(params)
        for upa in params.cityParameters.values():
            nBuildings = nBuildings + upa.get_estimated_building_count(params)

        return math.ceil(nBuildings * self.occupationProbability)

    def check_parameters(self, params):
        """Verifica parâmetros das estações base.

        input:
            params: parameters.Parameters
        """
        # verifica parâmetros da superclasse
        self.check_parameters_superclass(params)

        # corrige probabilidade dada em porcentagem
        if self.occupationProbability > 1:
            self.occupationProbability = self.occupationProbability / 100
            warnings.warn("probability:notAProbability - The occupation probabilty for MacroOnBuilding base stations "
                          "has been divided by 100 to get a value between 0 and 1.")

        # verifica se a probabilidade é uma probabilidade
        if self.occupationProbability < 0 or self.occupationProbability > 1:
            raise ValueError("probability:notAProbability - Please set the occupation probabilty for MacroOnBuilding "
                             "base stations to a value between 0 and 1.")
