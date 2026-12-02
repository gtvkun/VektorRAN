"""Equivalente a parameters.user.ClusterSuperclass (Vienna 5G SL Simulator).

Superclasse dos parâmetros de usuários distribuídos em clusters (GaussCluster,
UniformCluster). Opcionalmente cria uma femto BS no centro de cada cluster.
"""
import math

import numpy as np

from parameters.basestation.antennas.omnidirectional import Omnidirectional
from parameters.basestation.predefined_positions import PredefinedPositions
from parameters.setting.base_station_type import BaseStationType

from .parameters import Parameters


class ClusterSuperclass(Parameters):
    """Superclasse de clusters de usuários."""

    def __init__(self):
        super().__init__()

        # densidade de clusters em clusters/m^2
        self.density = 0

        # número de clusters
        self.nElements = 0

        # centros predefinidos dos clusters
        self.clusterCenters = np.zeros((0, 0))

        # raio do cluster circular em m
        self.clusterRadius = 0

        # tamanho do cluster retangular [x, y] em m
        self.clusterSize = 0

        # densidade de usuários no cluster em usuários/m^2
        self.clusterDensity = 0

        # número de usuários por cluster
        self.nClusterElements = 0

        # altura dos usuários em m
        self.height = 1.5

        # cria femto BS no centro dos clusters
        self.withFemto = True

        # parâmetros das femto BSs nos centros dos clusters
        self.femtoParameters = PredefinedPositions()
        self.femtoParameters.antenna = Omnidirectional()
        self.femtoParameters.antenna.baseStationType = BaseStationType.femto

    def get_estimated_user_count(self, params):
        """Estima a quantidade de usuários.

        NOTA: fiel ao Vienna, incluindo a multiplicação por nClusters duas
        vezes quando clusterDensity == 0.
        """
        if self.density == 0:
            nClusters = self.nElements
        else:
            proi = params.regionOfInterest.placementRegion
            area = proi.xSpan * proi.ySpan
            nClusters = area * self.density

        if self.clusterDensity == 0:
            nUsers = self.nClusterElements * nClusters
        else:
            nUsers = self._get_cluster_area() * self.clusterDensity

        return math.ceil(nUsers * nClusters)

    def _get_cluster_area(self):
        """Área de um cluster (getClusterArea, privado)."""
        if self.clusterRadius == 0:
            clusterSize = np.ravel(self.clusterSize)
            area = clusterSize[0] * clusterSize[1]
        else:
            area = self.clusterRadius ** 2 * math.pi
        return area
