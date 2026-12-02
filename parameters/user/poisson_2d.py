"""Equivalente a parameters.user.Poisson2D (Vienna 5G SL Simulator).

Usuários distribuídos por um PPP (Poisson point process) na região de posicionamento.
"""
import math

import numpy as np

from .parameters import Parameters
from ._stubs import UniformDistribution, User


class Poisson2D(Parameters):
    """Usuários distribuídos por PPP."""

    def __init__(self):
        super().__init__()

        # densidade de usuários em usuários/m^2
        self.density = 0

        # número de usuários
        self.nElements = 0

        # altura dos usuários em m
        self.height = 1.5

        # (SetAccess = protected) função de geração de usuários
        self.createUsersFunction = Poisson2D.generate_static_2d

    def get_estimated_user_count(self, params):
        """Estima a quantidade de usuários."""
        if self.density == 0:
            nUsers = self.nElements
        else:
            proi = params.regionOfInterest.placementRegion
            area = proi.xSpan * proi.ySpan
            nUsers = math.ceil(area * self.density)
        return nUsers

    @staticmethod
    def generate_static_2d(userParameters, params, _simulationSetup=None):
        """Gera usuários distribuídos por PPP (generateStatic2D).

        input:
            userParameters: parameters.user.Poisson2D
            params:         parameters.Parameters
        output:
            newUsers: [1 x nUser] networkElements.ue.User
        """
        placementRegion = params.regionOfInterest.placementRegion
        positionCreator = UniformDistribution(placementRegion, userParameters)
        locationStruct = positionCreator.get_locations()
        positions = np.asarray(locationStruct.locationMatrix)

        nUser = positions.shape[1]

        newUsers = [User() for _ in range(nUser)]

        for uu in range(nUser):
            newUsers[uu].positionList = np.zeros((3, params.time.nSlotsTotal))
            newUsers[uu].positionList[:, 0] = [positions[0, uu], positions[1, uu], userParameters.height]

        return newUsers
