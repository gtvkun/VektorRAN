"""Equivalente a networkGeometry.ManhattanGrid (Vienna 5G SL Simulator).

Centros dos prédios numa grade Manhattan, mais o sistema de ruas
(nós, matriz de conexão e labels).

NOTA 0-based: ``labels`` e os índices de ``connectionMatrix`` são 0-based
(no MATLAB eram 1-based). ``labels[k]`` indexa colunas de
``streetLocationMatrix``.
"""
from types import SimpleNamespace
import math

import numpy as np

from .node_distribution import NodeDistribution, _param


class ManhattanGrid(NodeDistribution):
    """Posições dos centros dos prédios numa grade Manhattan."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion)

        self.ySize = _param(GridParameters, 'ySize')
        self.xSize = _param(GridParameters, 'xSize')
        self.streetWidth = _param(GridParameters, 'streetWidth')

        self._horizontalDistance = self.streetWidth + self.xSize
        self._verticalDistance = self.streetWidth + self.ySize

    def get_locations(self):
        """Retorna Locations com locationMatrix, streetLocationMatrix, connectionMatrix, labels."""
        hd = self._horizontalDistance
        vd = self._verticalDistance

        nX = math.floor(self.xSpan / hd)
        nY = math.floor(self.ySpan / vd)

        minX = self.origin2D[0] - nX * hd / 2 + hd / 2
        minY = self.origin2D[1] - nY * vd / 2 + vd / 2
        X, Y = np.meshgrid(minX + np.arange(nX) * hd, minY + np.arange(nY) * vd)

        streetMinX = minX - self.streetWidth / 2 - self.xSize / 2
        streetMinY = minY - self.streetWidth / 2 - self.ySize / 2

        nxStreet = nX + 1
        nyStreet = nY + 1

        # streetMatX: [nyStreet x nxStreet]; streetMatY: vetor linha (0:nY) repetido nxStreet vezes
        streetMatX = np.tile(np.arange(nX + 1) * hd, (nyStreet, 1)) + streetMinX
        streetMatY = np.tile(np.arange(nY + 1) * vd, nxStreet) + streetMinY

        nStreetNodes = nxStreet * nyStreet

        # labelMatrix = reshape(1:n, ny, nx) -> 0-based, ordem coluna-major
        L = np.arange(nStreetNodes).reshape((nyStreet, nxStreet), order='F')
        C = np.zeros((nStreetNodes, nStreetNodes))  # linha "from", coluna "to"

        # primeira linha (MATLAB ii = 2:nxStreet-1 -> 1..nxStreet-2)
        for ii in range(1, nxStreet - 1):
            C[L[0, ii - 1], L[0, ii]] = 1
            C[L[0, ii + 1], L[0, ii]] = 1
            C[L[1, ii], L[0, ii]] = 1

        # última linha
        for ii in range(1, nxStreet - 1):
            C[L[nyStreet - 1, ii - 1], L[nyStreet - 1, ii]] = 1
            C[L[nyStreet - 1, ii + 1], L[nyStreet - 1, ii]] = 1
            C[L[nyStreet - 2, ii], L[nyStreet - 1, ii]] = 1

        # primeira coluna
        for ii in range(1, nyStreet - 1):
            C[L[ii + 1, 0], L[ii, 0]] = 1  # up
            C[L[ii - 1, 0], L[ii, 0]] = 1  # down
            C[L[ii, 1], L[ii, 0]] = 1      # right

        # última coluna
        for ii in range(1, nyStreet - 1):
            C[L[ii + 1, nxStreet - 1], L[ii, nxStreet - 1]] = 1  # up
            C[L[ii - 1, nxStreet - 1], L[ii, nxStreet - 1]] = 1  # down
            C[L[ii, nxStreet - 2], L[ii, nxStreet - 1]] = 1      # left

        # região interna
        for ii in range(1, nyStreet - 1):
            for jj in range(1, nxStreet - 1):
                C[L[ii, jj + 1], L[ii, jj]] = 1  # right
                C[L[ii + 1, jj], L[ii, jj]] = 1  # up
                C[L[ii, jj - 1], L[ii, jj]] = 1  # left
                C[L[ii - 1, jj], L[ii, jj]] = 1  # down

        # cantos
        # inferior esquerdo
        C[L[0, 1], L[0, 0]] = 1
        C[L[1, 0], L[0, 0]] = 1
        # inferior direito
        C[L[0, nxStreet - 2], L[0, nxStreet - 1]] = 1
        C[L[1, nxStreet - 1], L[0, nxStreet - 1]] = 1
        # superior esquerdo
        C[L[nyStreet - 1, 1], L[nyStreet - 1, 0]] = 1
        C[L[nyStreet - 2, 0], L[nyStreet - 1, 0]] = 1
        # superior direito
        C[L[nyStreet - 1, nxStreet - 2], L[nyStreet - 1, nxStreet - 1]] = 1
        C[L[nyStreet - 2, nxStreet - 1], L[nyStreet - 1, nxStreet - 1]] = 1

        return SimpleNamespace(
            locationMatrix=np.vstack((X.flatten(order='F'), Y.flatten(order='F'))),
            streetLocationMatrix=np.vstack((streetMatX.flatten(order='F'), streetMatY.ravel())),
            connectionMatrix=C,
            labels=L.flatten(order='F'),  # 0-based
        )
