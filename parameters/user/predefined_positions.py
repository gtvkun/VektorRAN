"""Equivalente a parameters.user.PredefinedPositions (Vienna 5G SL Simulator).

Usuários com posições predefinidas.
"""
import numpy as np

from .parameters import Parameters
from ._stubs import PredefinedPositionsGeometry, User


class PredefinedPositions(Parameters):
    """Usuários com posições predefinidas."""

    def __init__(self):
        super().__init__()

        # posições predefinidas [3 x nUsers] (x;y;z) em metros
        self.positions = None

        # (SetAccess = protected) função de geração de usuários
        self.createUsersFunction = PredefinedPositions.generate_predefined_positions

    def get_estimated_user_count(self, _params=None):
        """Estima a quantidade de usuários: size(positions, 2)."""
        if self.positions is None:
            return 0
        positions = np.asarray(self.positions)
        if positions.ndim < 2:
            return 1 if positions.size > 0 else 0
        return positions.shape[1]

    @staticmethod
    def generate_predefined_positions(userParameters, params, _simulationSetup=None):
        """Gera usuários nas posições predefinidas.

        input:
            userParameters: parameters.user.PredefinedPositions
            params:         parameters.Parameters
        output:
            newUsers: [1 x nUser] networkElements.ue.User
        """
        userDistribution = PredefinedPositionsGeometry(params.regionOfInterest, userParameters)
        locations = userDistribution.get_locations()
        positions = np.asarray(locations.locationMatrix)

        nUser = positions.shape[1]

        newUsers = [User() for _ in range(nUser)]

        for uu in range(nUser):
            newUsers[uu].positionList = np.zeros((3, params.time.nSlotsTotal))
            newUsers[uu].positionList[:, 0] = [positions[0, uu], positions[1, uu], positions[2, uu]]

        return newUsers
