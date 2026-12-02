"""Equivalente a networkGeometry.HexGridRing (Vienna 5G SL Simulator).

Centros de nRing anéis de uma grade hexagonal flat topped com centro em
origin2D.
"""
from types import SimpleNamespace
import math

import numpy as np

from .node_distribution import NodeDistribution, _param


def inpolygon(xq, yq, xv, yv, tol=1e-12):
    """Equivalente a ``inpolygon`` do MATLAB (pontos na borda contam como dentro).

    Retorna array booleano com o formato de ``xq``.
    """
    xq = np.asarray(xq, dtype=float)
    yq = np.asarray(yq, dtype=float)
    shape = xq.shape
    px = xq.ravel()
    py = yq.ravel()
    xv = np.asarray(xv, dtype=float).ravel()
    yv = np.asarray(yv, dtype=float).ravel()
    # fecha o polígono se necessário
    if xv[0] != xv[-1] or yv[0] != yv[-1]:
        xv = np.append(xv, xv[0])
        yv = np.append(yv, yv[0])

    inside = np.zeros(px.shape, dtype=bool)
    onEdge = np.zeros(px.shape, dtype=bool)
    for k in range(len(xv) - 1):
        x1, y1, x2, y2 = xv[k], yv[k], xv[k + 1], yv[k + 1]
        # ray casting (crossing number)
        cond = (y1 > py) != (y2 > py)
        with np.errstate(divide='ignore', invalid='ignore'):
            xCross = (x2 - x1) * (py - y1) / (y2 - y1) + x1
        inside ^= cond & (px < xCross)
        # teste de borda: distância ponto-segmento <= tol (relativa ao tamanho)
        dx, dy = x2 - x1, y2 - y1
        segLen2 = dx * dx + dy * dy
        if segLen2 == 0:
            dist = np.hypot(px - x1, py - y1)
        else:
            t = np.clip(((px - x1) * dx + (py - y1) * dy) / segLen2, 0.0, 1.0)
            dist = np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
        scale = max(np.max(np.abs(xv)), np.max(np.abs(yv)), 1.0)
        onEdge |= dist <= tol * scale
    return (inside | onEdge).reshape(shape)


class HexGridRing(NodeDistribution):
    """Retorna coordenadas das estações base em anéis hexagonais."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion)

        self._verticalDistance = _param(GridParameters, 'interBSdistance')
        self.height = self._verticalDistance / 2
        self.sideLength = self._verticalDistance / math.sqrt(3)
        self._horizontalDistance = math.sqrt(3) * self._verticalDistance
        self.nRing = int(_param(GridParameters, 'nRing'))

    def get_locations(self):
        """Retorna Locations.locationMatrix [2 x nPositions]."""
        nRing = self.nRing
        nPositions = sum(range(1, nRing + 1)) * 6 + 1
        locationMatrix = np.zeros((2, nPositions))

        # grade regular
        r = np.arange(-nRing, nRing + 1)
        xGrid, yGrid = np.meshgrid(r.astype(float), r * math.sin(math.pi / 3))

        if nRing % 2 == 0:
            # desloca linhas pares (MATLAB 2:2:2n+1 -> 0-based 1::2)
            shiftIndices = np.arange(1, 2 * nRing + 1, 2)
        else:
            # desloca linhas ímpares (MATLAB 1:2:2n+1 -> 0-based 0::2)
            shiftIndices = np.arange(0, 2 * nRing + 1, 2)

        xGrid[shiftIndices, :] = xGrid[shiftIndices, :] + 0.5

        def rotate(w_):
            return np.array([[math.cos(w_), -math.sin(w_)], [math.sin(w_), math.cos(w_)]])

        tmp_hex = np.zeros((7, 2))
        for i_ in range(7):
            # borda da rede
            tmp_hex[i_, :] = (nRing + 0.5) * (np.linalg.matrix_power(rotate(math.pi / 3), i_) @ np.array([1.0, 0.0]))

        # remove posições fora dos anéis (ordem coluna-major como no MATLAB)
        valid = inpolygon(xGrid, yGrid, tmp_hex[:, 0], tmp_hex[:, 1])
        validF = valid.flatten(order='F')
        # NOTA: troca x/y como no original (grade "flat topped")
        locationMatrix[1, :] = xGrid.flatten(order='F')[validF] * self._verticalDistance + self.origin2D[1]
        locationMatrix[0, :] = yGrid.flatten(order='F')[validF] * self._verticalDistance + self.origin2D[0]

        self.check_location_range(locationMatrix)
        return SimpleNamespace(locationMatrix=locationMatrix)
