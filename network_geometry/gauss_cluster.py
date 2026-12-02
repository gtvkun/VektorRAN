"""Equivalente a networkGeometry.GaussCluster (Vienna 5G SL Simulator).

Processo de cluster de Thomas: elementos distribuídos com Gauss em cada
cluster (redondo ou retangular).
"""
import numpy as np

from .clustered_distribution import ClusteredDistribution
from .node_distribution import _param


class GaussCluster(ClusteredDistribution):
    """Distribuição em clusters com processo de Thomas."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion, GridParameters)
        self.mu = _param(GridParameters, 'mu')
        self.sigma = _param(GridParameters, 'sigma')

    def get_cluster_locations(self):
        """Retorna [2 x totalClusterElements] coordenadas cartesianas."""
        clusterLocations = np.zeros((2, int(np.sum(self.nClusterElements))))
        iElement = 0

        for iCluster in range(self.clusterCentres.shape[1]):
            n = int(self.nClusterElements[iCluster])
            # primeira coordenada: raio (redondo) ou x (retangular)
            firstCoordinateArray = self.clusterSize1 * self.sigma * np.random.randn(n) + self.mu

            if self.clusterShape == 'round':
                secondCoordinateArray = self.clusterSize2 * np.random.rand(n)
                # pol2cart(theta, rho)
                xCoordinateArray = firstCoordinateArray * np.cos(secondCoordinateArray)
                yCoordinateArray = firstCoordinateArray * np.sin(secondCoordinateArray)
            else:
                xCoordinateArray = firstCoordinateArray
                yCoordinateArray = self.clusterSize2 * self.sigma * np.random.randn(n) + self.mu

            # centraliza no centro do cluster
            xCoordinateArray = xCoordinateArray + self.clusterCentres[0, iCluster] - self.cluster2zero[0]
            yCoordinateArray = yCoordinateArray + self.clusterCentres[1, iCluster] - self.cluster2zero[1]

            clusterLocations[:, iElement:iElement + n] = np.vstack((xCoordinateArray, yCoordinateArray))
            iElement += n

        return clusterLocations
