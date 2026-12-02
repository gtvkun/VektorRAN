"""Equivalente a parameters.user.UniformCluster (Vienna 5G SL Simulator).

Usuários distribuídos uniformemente em clusters.
"""
import numpy as np

from .cluster_superclass import ClusterSuperclass
from ._stubs import UniformClusterGeometry, User


class UniformCluster(ClusterSuperclass):
    """Usuários em clusters uniformes."""

    def __init__(self):
        super().__init__()

        # (SetAccess = protected) função de geração de usuários
        self.createUsersFunction = UniformCluster.generate_uniform_cluster

    @staticmethod
    def generate_uniform_cluster(userParameters, params, _simulationSetup=None):
        """Gera usuários em clusters uniformes.

        input:
            userParameters: parameters.user.UniformCluster
            params:         parameters.Parameters
        output:
            newUsers: [1 x nUser] networkElements.ue.User
        """
        placementRegion = params.regionOfInterest.placementRegion
        positionCreator = UniformClusterGeometry(placementRegion, userParameters)
        locations = positionCreator.get_locations()
        positions = np.asarray(locations.locationMatrix)

        nUser = positions.shape[1]

        newUsers = [User() for _ in range(nUser)]

        for uu in range(nUser):
            newUsers[uu].positionList = np.zeros((3, params.time.nSlotsTotal))
            newUsers[uu].positionList[:, 0] = [positions[0, uu], positions[1, uu], userParameters.height]

        # femto BSs nos centros dos clusters
        if userParameters.withFemto:
            userParameters.femtoParameters.positions = locations.clusterCentres
            params.baseStationParameters["femtoInClusterCenter"] = userParameters.femtoParameters

        return newUsers
