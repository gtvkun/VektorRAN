"""Equivalente a networkGeometry.UniformDistribution (Vienna 5G SL Simulator).

Processo pontual de Poisson homogêneo na ROI (ou número fixo de elementos).
"""
from types import SimpleNamespace

import numpy as np

from .node_distribution import NodeDistribution, _param


class UniformDistribution(NodeDistribution):
    """Distribuição PPP homogênea de elementos de rede."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion)

        self.set_area()

        density = _param(GridParameters, 'density', 0)
        nElements = _param(GridParameters, 'nElements', 0)
        if density != 0 and nElements == 0:
            self.nElements = self.get_number_of_elements(density)
        elif nElements != 0 and density == 0:
            self.nElements = int(nElements)
        else:
            raise ValueError('error:missingSettings - Please set a density or fixed number of elements.')

    def get_locations(self):
        """Retorna Locations.locationMatrix [2 x nElements] uniformemente distribuídas."""
        xCoordinateArray = self.xSpan * np.random.rand(self.nElements) + self.coord2zeroCenter[0]
        yCoordinateArray = self.ySpan * np.random.rand(self.nElements) + self.coord2zeroCenter[1]
        return SimpleNamespace(locationMatrix=np.vstack((xCoordinateArray, yCoordinateArray)))
