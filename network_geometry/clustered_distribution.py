"""Equivalente a networkGeometry.ClusteredDistribution (Vienna 5G SL Simulator).

Superclasse para distribuições em clusters: os centros dos clusters seguem
um PPP homogêneo (via UniformDistribution) ou são predefinidos.
"""
from abc import abstractmethod
from types import SimpleNamespace
import math

import numpy as np

from .node_distribution import NodeDistribution, _param, _is_empty
from .uniform_distribution import UniformDistribution


class ClusteredDistribution(NodeDistribution):
    """Superclasse para distribuição em clusters."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion)

        density = _param(GridParameters, 'density', 0)
        nElements = _param(GridParameters, 'nElements', 0)
        clusterCenters = _param(GridParameters, 'clusterCenters', None)

        # densidade dos centros
        self.centreDensity = density

        # posições dos centros
        if _is_empty(clusterCenters):
            CentreDistribution = UniformDistribution(placementRegion, GridParameters)
            Locations = CentreDistribution.get_locations()
            self.clusterCentres = Locations.locationMatrix
        elif density == 0 and nElements != 0:
            self.clusterCentres = np.asarray(clusterCenters, dtype=float)
            # NOTA: MATLAB compara size(clusterCentres) (vetor) com nElements
            if self.clusterCentres.shape[1] != nElements:
                raise ValueError('error:missingSettings - Please set similiar number of cluster center coordinates and network elements.')
        else:
            raise ValueError('error:missingSettings - Please set only fixed number of elements for fixed cluster centers.')

        # propriedades dos clusters
        clusterRadius = _param(GridParameters, 'clusterRadius', 0)
        clusterSize = _param(GridParameters, 'clusterSize', [])
        clusterSize = np.atleast_1d(np.asarray(clusterSize if clusterSize is not None else [], dtype=float))
        if clusterRadius == 0 and clusterSize.size == 2:
            self.clusterShape = 'rectangular'
            self.clusterSize1 = clusterSize[0]
            self.clusterSize2 = clusterSize[1]
            self._clusterArea = self.clusterSize1 * self.clusterSize2
            self._cluster2zero = 0.5 * np.array([self.clusterSize1, self.clusterSize2])
        elif clusterRadius != 0:
            self.clusterShape = 'round'
            self.clusterSize1 = clusterRadius
            self.clusterSize2 = 2 * math.pi
            self._clusterArea = math.pi * self.clusterSize1 ** 2
            self._cluster2zero = np.array([0.0, 0.0])
        else:
            raise ValueError('error:missingSettings - Please specify a cluster size for clustered distribution.')

        nCluster = self.clusterCentres.shape[1]
        clusterDensity = _param(GridParameters, 'clusterDensity', 0)
        if clusterDensity != 0:
            self.clusterDensity = clusterDensity
            self.nClusterElements = np.random.poisson(self.clusterDensity * self._clusterArea, size=nCluster)
        else:
            self.clusterDensity = None
            self.nClusterElements = int(_param(GridParameters, 'nClusterElements')) * np.ones(nCluster, dtype=int)

    # propriedades protected do MATLAB
    @property
    def clusterArea(self):
        return self._clusterArea

    @property
    def cluster2zero(self):
        return self._cluster2zero

    @abstractmethod
    def get_cluster_locations(self):
        """Retorna as posições dos elementos em todos os clusters [2 x total]."""

    def get_locations(self):
        """Cria posições dos elementos e retorna Locations (locationMatrix, clusterCentres)."""
        clusterLocations = self.get_cluster_locations()

        # descarta posições fora da ROI
        mask = (clusterLocations[0, :] > self.xMax) | (clusterLocations[0, :] < self.xMin)
        clusterLocations = clusterLocations[:, ~mask]
        mask = (clusterLocations[1, :] > self.yMax) | (clusterLocations[1, :] < self.yMin)
        clusterLocations = clusterLocations[:, ~mask]

        return SimpleNamespace(clusterCentres=self.clusterCentres, locationMatrix=clusterLocations)
