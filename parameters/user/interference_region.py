"""Equivalente a parameters.user.InterferenceRegion (Vienna 5G SL Simulator).

Usuários posicionados uniformemente na região de interferência.
"""
import warnings

import numpy as np

from parameters.indoor_decision.random import Random as IndoorRandom
from parameters.setting.interference import Interference

from .parameters import Parameters
from ._stubs import InterferenceRegionUniform, User


class InterferenceRegion(Parameters):
    """Usuários na região de interferência."""

    def __init__(self):
        super().__init__()

        # número de usuários
        self.nElements = 50

        # altura dos usuários em m
        self.height = 1.5

        # (SetAccess = protected) handle da função de geração de usuários
        self.createUsersFunction = InterferenceRegion.generate_interference_region

        self.indoorDecision = IndoorRandom(0.5)

    def get_estimated_user_count(self, _params=None):
        """Estima a quantidade de usuários."""
        return self.nElements

    @staticmethod
    def generate_interference_region(userParameters, params, _simulationSetup=None):
        """Gera usuários na região de interferência.

        input:
            userParameters: parameters.user.InterferenceRegion
            params:         parameters.Parameters
        output:
            newUsers: [1 x nUser] networkElements.ue.User
        """
        if params.regionOfInterest.interference != Interference.regionIndependentUser:
            warnings.warn("warn:intReg - Interference users are placed in the interference region, "
                          "even though they should not be.")

        nUser = userParameters.nElements

        userDistribution = InterferenceRegionUniform(params.regionOfInterest, userParameters)
        locations = userDistribution.get_locations()
        positions = np.asarray(locations.locationMatrix)

        newUsers = [User() for _ in range(nUser)]

        for uu in range(nUser):
            newUsers[uu].positionList = np.zeros((3, params.time.nSlotsTotal))
            newUsers[uu].positionList[:, 0] = [positions[0, uu], positions[1, uu], userParameters.height]

        return newUsers
