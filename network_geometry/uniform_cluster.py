"""Equivalente a networkGeometry.UniformCluster (Vienna 5G SL Simulator).

Processo de cluster de Matérn: elementos uniformemente distribuídos em cada
cluster (redondo ou retangular).
"""
import numpy as np

from .clustered_distribution import ClusteredDistribution


class UniformCluster(ClusteredDistribution):
    """Distribuição em clusters com processo de Matérn."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion, GridParameters)

    def get_cluster_locations(self):
        """Retorna [2 x totalClusterElements] coordenadas cartesianas."""
        clusterLocations = np.zeros((2, int(np.sum(self.nClusterElements))))
        iElement = 0

        for iCluster in range(self.clusterCentres.shape[1]):
            n = int(self.nClusterElements[iCluster])
            firstCoordinateArray = self.clusterSize1 * np.random.rand(n)
            secondCoordinateArray = self.clusterSize2 * np.random.rand(n)

            if self.clusterShape == 'round':
                # pol2cart(theta=second, rho=first)
                firstCoordinateArray, secondCoordinateArray = (
                    firstCoordinateArray * np.cos(secondCoordinateArray),
                    firstCoordinateArray * np.sin(secondCoordinateArray),
                )

            firstCoordinateArray = firstCoordinateArray + self.clusterCentres[0, iCluster] - self.cluster2zero[0]
            secondCoordinateArray = secondCoordinateArray + self.clusterCentres[1, iCluster] - self.cluster2zero[1]

            clusterLocations[:, iElement:iElement + n] = np.vstack((firstCoordinateArray, secondCoordinateArray))
            iElement += n

        return clusterLocations
