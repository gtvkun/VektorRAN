"""Equivalente a parameters.user.GaussCluster (Vienna 5G SL Simulator).

Usuários distribuídos em clusters gaussianos.
"""
import numpy as np

from .cluster_superclass import ClusterSuperclass
from ._stubs import GaussClusterGeometry, User


class GaussCluster(ClusterSuperclass):
    """Usuários em clusters gaussianos."""

    def __init__(self):
        super().__init__()

        # média da distribuição gaussiana
        self.mu = 0

        # desvio padrão da distribuição gaussiana
        self.sigma = 1

        # (SetAccess = protected) função de geração de usuários
        self.createUsersFunction = GaussCluster.generate_gauss_cluster

    @staticmethod
    def generate_gauss_cluster(userParameters, params, _simulationSetup=None):
        """Gera usuários em clusters gaussianos.

        input:
            userParameters: parameters.user.GaussCluster
            params:         parameters.Parameters
        output:
            newUsers: [1 x nUser] networkElements.ue.User
        """
        placementRegion = params.regionOfInterest.placementRegion

        positionCreator = GaussClusterGeometry(placementRegion, userParameters)
        locations = positionCreator.get_locations()
        userPositions = np.asarray(locations.locationMatrix)

        nUser = userPositions.shape[1]

        newUsers = [User() for _ in range(nUser)]

        for uu in range(nUser):
            newUsers[uu].positionList = np.zeros((3, params.time.nSlotsTotal))
            newUsers[uu].positionList[:, 0] = [userPositions[0, uu], userPositions[1, uu], userParameters.height]

        # femto BSs nos centros dos clusters
        if userParameters.withFemto:
            userParameters.femtoParameters.positions = locations.clusterCentres
            params.baseStationParameters["femtoInGaussClusterCenter"] = userParameters.femtoParameters

        return newUsers
