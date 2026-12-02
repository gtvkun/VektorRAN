"""Equivalente a networkGeometry.HexagonalGrid (Vienna 5G SL Simulator).

Centros de uma grade hexagonal "flat topped" com centro em (0,0).
"""
from types import SimpleNamespace
import math

import numpy as np

from .node_distribution import NodeDistribution, _param


class HexagonalGrid(NodeDistribution):
    """Retorna coordenadas dos centros de uma grade hexagonal flat topped."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion)

        # parâmetros da grade
        self._verticalDistance = _param(GridParameters, 'interBSdistance')
        self.height = self._verticalDistance / 2
        self.sideLength = self._verticalDistance / math.sqrt(3)
        self._horizontalDistance = math.sqrt(3) * self._verticalDistance

    def get_locations(self):
        """Retorna Locations.locationMatrix [2 x nPositions]."""
        hd = self._horizontalDistance
        vd = self._verticalDistance

        # coordenadas horizontais
        nHexagonsRowEvenMax = math.floor(self.xMax / hd)
        nHexagonsRowEvenMin = math.ceil(self.xMin / hd)
        nHexagonsRowOddMax = math.floor((self.xMax + 0.5 * hd) / hd)
        nHexagonsRowOddMin = math.ceil((self.xMin + 0.5 * hd) / hd)

        # equivalente a xMinEven:hd:xMaxEven
        xLocationEven = np.arange(nHexagonsRowEvenMin, nHexagonsRowEvenMax + 1) * hd
        xLocationOdd = (np.arange(nHexagonsRowOddMin, nHexagonsRowOddMax + 1) - 0.5) * hd

        # coordenadas verticais
        nHexagonsColumnEvenMax = math.floor(self.yMax / vd)
        nHexagonsColumnEvenMin = math.ceil(self.yMin / vd)
        nHexagonsColumnOddMax = math.floor((self.yMax + 0.5 * vd) / vd)
        nHexagonsColumnOddMin = math.ceil((self.yMin + 0.5 * vd) / vd)

        yLocationEven = np.arange(nHexagonsColumnEvenMin, nHexagonsColumnEvenMax + 1) * vd
        yLocationOdd = (np.arange(nHexagonsColumnOddMin, nHexagonsColumnOddMax + 1) - 0.5) * vd

        # cria grade (X(:) do MATLAB -> flatten em ordem 'F')
        X1, Y1 = np.meshgrid(xLocationEven, yLocationEven)
        X2, Y2 = np.meshgrid(xLocationOdd, yLocationOdd)
        locationMatrix = np.vstack((
            np.concatenate((X1.flatten(order='F'), X2.flatten(order='F'))),
            np.concatenate((Y1.flatten(order='F'), Y2.flatten(order='F'))),
        ))
        return SimpleNamespace(locationMatrix=locationMatrix)
