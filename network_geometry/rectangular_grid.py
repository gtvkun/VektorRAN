"""Equivalente a networkGeometry.RectangularGrid (Vienna 5G SL Simulator).

Grade retangular com um elemento em (0,0).
"""
from types import SimpleNamespace
import math

import numpy as np

from .node_distribution import NodeDistribution, _param


class RectangularGrid(NodeDistribution):
    """Posições numa grade retangular."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion)
        self.xDistance = _param(GridParameters, 'xDistance')
        self.yDistance = _param(GridParameters, 'yDistance')

    def get_locations(self):
        """Retorna Locations.locationMatrix [2 x nPositions]."""
        nHorzMin = math.ceil(self.xMin / self.xDistance)
        nVertMin = math.ceil(self.yMin / self.yDistance)
        nHorzMax = math.floor(self.xMax / self.xDistance)
        nVertMax = math.floor(self.yMax / self.yDistance)

        # equivalente a minHorz:xDistance:maxHorz
        X, Y = np.meshgrid(np.arange(nHorzMin, nHorzMax + 1) * self.xDistance,
                           np.arange(nVertMin, nVertMax + 1) * self.yDistance)

        return SimpleNamespace(locationMatrix=np.vstack((X.flatten(order='F'), Y.flatten(order='F'))))
