"""Equivalente a parameters.user.PoissonStreets (Vienna 5G SL Simulator).

Usuários distribuídos por PPP sobre as ruas de uma cidade.
"""
import math
import warnings

import numpy as np

from .parameters import Parameters
from ._stubs import User


class PoissonStreets(Parameters):
    """Usuários distribuídos sobre ruas."""

    def __init__(self):
        super().__init__()

        # densidade de usuários em usuários/m^2 de rua
        self.density = 0

        # número de usuários
        self.nElements = 0

        # altura dos usuários em m
        self.height = 1.5

        # nome do sistema de ruas (chave em params.cityParameters)
        self.streetSystemName = ""

        # (SetAccess = protected) função de geração de usuários
        self.createUsersFunction = PoissonStreets.generate_static_streets

    def get_estimated_user_count(self, params):
        """Estima a quantidade de usuários (assume ruas = 10% da área)."""
        proi = params.regionOfInterest.placementRegion
        area = proi.xSpan * proi.ySpan * 0.1
        return math.ceil(area * self.density)

    def check_parameters(self, params):
        """Verifica parâmetros dos usuários.

        input:
            params: parameters.Parameters
        """
        super().check_parameters(params)

        if len(params.cityParameters) == 0:
            warn = ("Users are placed on streets, but no city with street is built. "
                    "See parameters.Parameters.cityParameters for information on how to generate a street.")
            warnings.warn("warn:noStreet - " + warn)
        else:
            giveWarning = True
            for cityKey in params.cityParameters.keys():
                giveWarning = True
                if params.cityParameters[cityKey].makeStreets:
                    giveWarning = False
                    break
            if giveWarning:
                warn = ("No streets are generated, but users are placed on streets. "
                        "See parameters.city.Parameters.makeStreets to generate streets.")
                warnings.warn("warn:noStreet - " + warn)

    @staticmethod
    def generate_static_streets(userParameters, params, simulationSetup):
        """Gera usuários sobre as ruas (generateStaticStreets).

        input:
            userParameters:  parameters.user.PoissonStreets
            params:          parameters.Parameters
            simulationSetup: simulation.SimulationSetup
        output:
            newUsers: [1 x nUser] networkElements.ue.User
        """
        # streetNameToIndexMapping guarda o índice (0-based) do sistema de ruas
        streetIndex = simulationSetup.params.streetNameToIndexMapping[userParameters.streetSystemName]
        streetSystem = simulationSetup.streetSystemList[streetIndex]

        if userParameters.density != 0 and userParameters.nElements == 0:
            nUser = np.random.poisson(userParameters.density * streetSystem.totalArea)
        else:
            nUser = userParameters.nElements
        nUser, randomPositions = streetSystem.get_random_positions_2d(nUser, params.regionOfInterest)
        randomPositions = np.asarray(randomPositions)

        newUsers = [User() for _ in range(nUser)]

        for uu in range(nUser):
            newUsers[uu].positionList = np.zeros((3, params.time.nSlotsTotal))
            newUsers[uu].positionList[:, 0] = [randomPositions[0, uu], randomPositions[1, uu], userParameters.height]

        return newUsers
